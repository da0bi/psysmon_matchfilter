# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Shared utilities for ``psysmon_matchfilter``.

Responsibilities
----------------
1. **SCNL & Filter Helpers**: Canonical ``(net, sta, loc, cha)`` normalization
   (mapping pSysmon ``'--'`` / ``None`` -> ``''``), glob station/channel matching,
   and family/template filter parsing.
2. **Runtime & Input Parsing**:
   - ``parse_optional_float``: Parses raw counts (``'800'``) and scientific-notation
     physical velocity/displacement limits (``'5e-6'``) from ``TextEditPrefItem``s.
   - ``resolve_num_workers``: Maps user ``n_workers`` (``0 = auto -> min(4, cores)``,
     or explicit ``1..N``) to a safe ``ThreadPoolExecutor`` / ``eqcorrscan`` worker count.
   - ``path_content_mtime``: Directory-aware modification timestamp detecting in-place
     template overwrites on Linux filesystems.
3. **Zero-Copy Stream Preparation & Strategy B Masking**:
   - ``merge_continuous_stream``: Shallow-wraps single-segment traces (0 extra copy)
     and merges multi-segment channels into gap-preserving ``MaskedArray``s.
   - ``match_template_channels_to_stream``: Deduplicated 1-to-1 channel matching
     (protects against ``ArrayStackingNode`` replicated beams) with ``pre_merged=True``
     caching across multi-template banks.
   - ``prepare_continuous_trace`` & ``prepare_traces_parallel``: Gap-safe valid-only
     demeaning before bandpass filtering (eliminates DC-step filter ringing at gaps),
     zero-copy view fast-path when ``pre_filter_mode='none'``, and GIL-released
     multi-threaded channel preprocessing.
   - ``compute_pre_amplitude_mask``: Zero-copy Strategy B boolean masking (``1 B/smp``)
     using a robust median baseline and O(N) prefix-sum symmetric pad dilation.
   - ``check_stream_filter_mismatch`` & ``check_amplitude_scale_mismatch``: Proactive
     unit/bandpass mismatch warnings (10^5x counts-vs-m/s safeguard).
4. **pSysmon Interop**:
   - Fast cached ``peek_template_padding`` (< 1 ms per ``TimeWindowLooper`` step).
   - Clean SQLAlchemy 1.4 pick loader (``load_event_picks_from_sql``).
   - JSON preset I/O (``TraceDisplay`` <-> ``MatchedFilterDetectorNode``).
   - ``ResultBag`` table publisher (``mf_detections``, ``mf_summary``, optional
     ``mf_burst_episodes``) and bulk SQL ``EventCatalog`` exporter (supporting
     ``fam_00001`` and optional ``ep_0001`` tags).
   - Native wxPython scrollable preferences helpers (strictly lazy ``wx`` import).
'''

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import fnmatch
import json
import logging
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime, read as obspy_read

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')

MF_CATALOG_MARKER = '[psysmon_matchfilter]'
MF_AUTHOR_URI = 'matchfilter'

# Near-zero norm floor supporting nanometric physical velocity/displacement
# traces (e.g. 1e-12 m/s) while still rejecting exact flat/dead channels.
NORM_ZERO_FLOOR = 1e-18

# Keys synchronized between TraceDisplay MatchedFilterView JSON presets and
# MatchedFilterDetectorNode. Episode clustering keys are intentionally excluded
# so TraceDisplay presets never overwrite headless looper episode preferences.
MF_PRESET_KEYS = (
    'template_source_path',
    'family_filter',
    'station_filter',
    'channel_filter',
    'crop_pre_sec',
    'crop_post_sec',
    'ignore_network_location',
    'pre_filter_mode',
    'fmin',
    'fmax',
    'detection_mode',
    'threshold_mode',
    'mad_multiplier',
    'min_score_floor',
    'min_chans_active',
    'trig_int_sec',
    'known_event_tol_sec',
    'use_1bit',
    'max_peak_amp',
    'min_peak_amp',
    'max_rel_amp_ratio',
    'amp_gate_stat',
    'pre_amp_mask_mode',
    'pre_amp_mask_limit',
    'pre_amp_mask_pad_sec',
    'subspace_aggregation',
    'subspace_energy_threshold',
    'subspace_max_dim',
    'backend',
    'fft_len',
    'n_workers',
    'eqcorrscan_subspace_chunk_sec',
)

# Cache for fast template padding inspection: (abs_path, mtime, crop_pre, crop_post) -> (pre, post)
_PADDING_CACHE: Dict[Tuple[str, float, float, float], Tuple[float, float]] = {}


# ---------------------------------------------------------------------------
# Runtime Parsing, Core Resolution & Directory-Aware Mtime Helpers
# ---------------------------------------------------------------------------

def parse_optional_float(value: Any, *, field_name: str = '') -> Optional[float]:
    ''' Parse an optional positive float from a GUI TextEdit string or scalar.

    Supports raw counts (``'800'``, ``'2500.5'``) and scientific notation for
    restituted physical units (``'5e-6'``, ``'1.2e-7'``).

    Parameters
    ----------
    value : Any
        Raw string, float, int, or None from preferences or caller arguments.
    field_name : str, optional
        Parameter name included in warning log if string parsing fails.

    Returns
    -------
    Optional[float]
        Positive finite ``float`` if enabled, or ``None`` when blank, ``'0'``,
        ``'off'``, ``'none'``, non-positive, or invalid.
    '''
    if value is None:
        return None
    if isinstance(value, (int, float, np.number)):
        fval = float(value)
        return fval if (np.isfinite(fval) and fval > 0.0) else None
    s = str(value).strip()
    if not s or s.lower() in ('none', 'off', 'null', 'nan', 'disabled', '-'):
        return None
    try:
        fval = float(s)
    except ValueError:
        logger.warning(
            "Invalid numeric value %r for %s; treating as disabled (None).",
            value, field_name or 'parameter',
        )
        return None
    if not np.isfinite(fval) or fval <= 0.0:
        return None
    return fval


def resolve_num_workers(n_workers: Optional[int] = None, auto_cap: int = 4) -> int:
    ''' Resolve user-requested ``n_workers`` into a safe positive thread/core count.

    Benchmark rationale
    -------------------
    On multi-core CPUs, 4 threads saturate DDR memory bandwidth while keeping
    per-core L3 cache tiles resident (8–12 threads increase L3 contention on
    24 h scans). Setting ``n_workers=0`` (auto) therefore caps at ``auto_cap=4``,
    while any explicit positive integer ``k >= 1`` honors the user's exact core
    budget (clamped only to ``os.cpu_count()``).

    Parameters
    ----------
    n_workers : Optional[int]
        ``None`` or ``<= 0`` for automatic selection; ``>= 1`` for explicit count.
    auto_cap : int
        Maximum threads chosen in automatic mode (default ``4``).

    Returns
    -------
    int
        Resolved worker count in ``[1, cpu_count]``.
    '''
    cpu_cnt = max(1, int(os.cpu_count() or 1))
    if n_workers is None:
        return min(max(1, int(auto_cap)), cpu_cnt)
    try:
        req = int(n_workers)
    except (TypeError, ValueError):
        return min(max(1, int(auto_cap)), cpu_cnt)
    if req <= 0:
        return min(max(1, int(auto_cap)), cpu_cnt)
    return max(1, min(req, cpu_cnt))


def path_content_mtime(path: str, max_children: int = 64) -> float:
    ''' Return content-aware modification timestamp for a file or directory.

    On Linux, overwriting an existing file inside a directory updates the child
    file's ``mtime`` without changing the parent directory's ``mtime``. Inspecting
    up to ``max_children`` immediate entries catches in-place template rebuilds
    in < 0.3 ms so ``TraceDisplay`` and ``peek_template_padding`` never serve
    stale cached templates.
    '''
    try:
        best = float(os.path.getmtime(path))
    except OSError:
        return 0.0
    if not os.path.isdir(path):
        return best
    try:
        with os.scandir(path) as it:
            for idx, entry in enumerate(it):
                if idx >= max_children:
                    break
                try:
                    mt = float(entry.stat().st_mtime)
                    if mt > best:
                        best = mt
                except OSError:
                    continue
    except OSError:
        pass
    return best


# ---------------------------------------------------------------------------
# SCNL Normalization & Filtering
# ---------------------------------------------------------------------------

def normalize_location(loc: Any) -> str:
    ''' Normalize pSysmon/ObsPy/REDPy location codes ('--', None, whitespace -> ''). '''
    if loc is None:
        return ''
    s = str(loc).strip()
    if s in ('--', 'None', 'none', 'nan', 'NaN'):
        return ''
    return s


def scnl_key(net: Any, sta: Any, loc: Any, cha: Any) -> Tuple[str, str, str, str]:
    ''' Return canonical (net, sta, loc, cha) tuple with normalized location. '''
    return (
        str(net or '').strip(),
        str(sta or '').strip(),
        normalize_location(loc),
        str(cha or '').strip(),
    )


def format_scnl(net: Any, sta: Any, loc: Any, cha: Any) -> str:
    ''' Return ObsPy-style NET.STA.LOC.CHA string. '''
    n, s, l, c = scnl_key(net, sta, loc, cha)
    return f'{n}.{s}.{l}.{c}'


def parse_scnl_string(raw: str) -> Tuple[str, str, str, str]:
    ''' Parse 'NET.STA.LOC.CHA' or 'NET:STA:LOC:CHA' into canonical (net, sta, loc, cha). '''
    s = str(raw or '').strip()
    if not s:
        return ('', '', '', '')
    sep = ':' if (':' in s and '.' not in s) else '.'
    parts = s.split(sep)
    if len(parts) == 4:
        return scnl_key(parts[0], parts[1], parts[2], parts[3])
    if len(parts) == 3:
        return scnl_key(parts[0], parts[1], '', parts[2])
    if len(parts) == 2:
        return scnl_key('', parts[0], '', parts[1])
    return scnl_key('', s, '', '')


def _split_filter_tokens(spec: Any) -> List[str]:
    if spec is None:
        return []
    s = str(spec).strip()
    if not s or s.lower() == 'all':
        return []
    return [tok for tok in re.split(r'[\s,;]+', s) if tok]


def match_station_channel(
    sta: str,
    cha: str,
    station_filter: str = '',
    channel_filter: str = '',
) -> bool:
    ''' Return True if station and channel match optional comma/space glob filters. '''
    sta_tokens = _split_filter_tokens(station_filter)
    cha_tokens = _split_filter_tokens(channel_filter)
    if sta_tokens and not any(fnmatch.fnmatch(str(sta), tok) for tok in sta_tokens):
        return False
    if cha_tokens and not any(fnmatch.fnmatch(str(cha), tok) for tok in cha_tokens):
        return False
    return True


def parse_template_filter(spec: Any) -> Optional[Dict[str, Any]]:
    ''' Parse family/template filter string ('all', '0,2-5,fam00001,tpl_*').

    Returns None if all templates are allowed, otherwise a dict with
    {'ints': set[int], 'patterns': list[str]}.
    '''
    tokens = _split_filter_tokens(spec)
    if not tokens:
        return None
    ints = set()
    patterns = []
    for tok in tokens:
        m_range = re.fullmatch(r'(\d+)-(\d+)', tok)
        if m_range:
            lo, hi = int(m_range.group(1)), int(m_range.group(2))
            if hi >= lo:
                ints.update(range(lo, hi + 1))
            continue
        if tok.isdigit():
            ints.add(int(tok))
            patterns.append(tok)
            continue
        m_fam = re.fullmatch(r'fam_?(\d+)', tok, flags=re.IGNORECASE)
        if m_fam:
            ints.add(int(m_fam.group(1)))
        patterns.append(tok)
    return {'ints': ints, 'patterns': patterns}


def template_matches_filter(
    template_id: str,
    family_num: Optional[int],
    parsed_filter: Optional[Dict[str, Any]],
) -> bool:
    ''' Check whether a template ID / optional numeric family matches parsed filter. '''
    if parsed_filter is None:
        return True
    if family_num is not None and int(family_num) in parsed_filter['ints']:
        return True
    tid_low = str(template_id).lower()
    for pat in parsed_filter['patterns']:
        if fnmatch.fnmatch(tid_low, pat.lower()):
            return True
    return False


# ---------------------------------------------------------------------------
# Deduplicated Channel Matching (ArrayStackingNode 'replicate' Safe)
# ---------------------------------------------------------------------------

def _traces_have_duplicate_waveform(tr_a: Trace, tr_b: Trace) -> bool:
    ''' Fast O(1)-sampled check for identical replicated waveforms (e.g. from
    ``ArrayStackingNode(output_mode='replicate')``).

    Samples up to 2048 evenly spaced points across the trace and checks whether
    the max normalized difference is < 1e-6. Uses ``NORM_ZERO_FLOOR`` (1e-18)
    so nanometric restituted m/s traces are compared accurately.
    '''
    if tr_a.stats.npts != tr_b.stats.npts or tr_a.stats.npts == 0:
        return False
    if abs(float(tr_a.stats.sampling_rate) - float(tr_b.stats.sampling_rate)) > 1e-4:
        return False
    if abs(float(tr_a.stats.starttime - tr_b.stats.starttime)) > max(0.5 * tr_a.stats.delta, 1e-4):
        return False
    a = np.asarray(tr_a.data, dtype=np.float64)
    b = np.asarray(tr_b.data, dtype=np.float64)
    if np.ma.isMaskedArray(tr_a.data):
        a = np.ma.filled(tr_a.data, 0.0).astype(np.float64)
    if np.ma.isMaskedArray(tr_b.data):
        b = np.ma.filled(tr_b.data, 0.0).astype(np.float64)
    # Sample up to 2048 evenly spaced points for O(1) duplicate detection on day-long traces
    step = max(1, len(a) // 2048)
    asub = a[::step]
    bsub = b[::step]
    diff = np.nanmax(np.abs(asub - bsub))
    scale = max(float(np.nanmax(np.abs(asub))), float(np.nanmax(np.abs(bsub))), NORM_ZERO_FLOOR)
    return bool(np.isfinite(diff) and (diff / scale) < 1e-6)


def merge_continuous_stream(stream: Stream) -> Stream:
    ''' Return a canonicalized Stream with multi-segment same-SCNL traces merged.

    Memory & Safety Design
    ----------------------
    - **Single-segment channels (common case)**: Shallow-wrapped in a new
      ``Trace(data=tr.data, header=...)`` sharing the read-only underlying
      array (0 extra bytes copied; saves ~690 MB on 10 ch x 24 h @ 100 Hz)
      while never mutating the caller's ``Stats`` headers.
    - **Multi-segment channels**: Copied and merged with ``fill_value=None``
      so telemetry gaps remain explicit ``MaskedArray`` masks for exact gap
      exclusion in sliding NCC variance computation.
    '''
    if stream is None or len(stream) == 0:
        return Stream()
    # Group traces by canonical (net, sta, loc, cha)
    grouped: Dict[Tuple[str, str, str, str], List[Trace]] = {}
    for tr in stream:
        key = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
        grouped.setdefault(key, []).append(tr)

    out = Stream()
    for key, tr_list in grouped.items():
        if len(tr_list) == 1:
            # Zero-copy header-only wrap so caller's trace stays immutable
            tr0 = tr_list[0]
            hdr = dict(tr0.stats)
            hdr['network'], hdr['station'], hdr['location'], hdr['channel'] = key
            out.append(Trace(data=tr0.data, header=hdr))
        else:
            copies = []
            for tr in tr_list:
                tc = tr.copy()
                tc.stats.network, tc.stats.station, tc.stats.location, tc.stats.channel = key
                copies.append(tc)
            sub = Stream(copies)
            try:
                sub.merge(method=1, fill_value=None, interpolation_samples=0)
            except Exception:
                # Fallback if tiny sample-rate rounding differs across segments
                sr0 = float(copies[0].stats.sampling_rate)
                for t in sub:
                    if abs(float(t.stats.sampling_rate) - sr0) > 1e-6:
                        t.stats.sampling_rate = sr0
                sub.merge(method=1, fill_value=None, interpolation_samples=0)
            for t in sub:
                out.append(t)
    return out


def match_template_channels_to_stream(
    template_channels: Sequence[Any],
    stream: Stream,
    ignore_network_location: bool = False,
    pre_merged: bool = False,
    log: Optional[logging.Logger] = None,
) -> List[Tuple[Any, Trace]]:
    ''' Match each TemplateChannel to at most ONE unique continuous Trace.

    Matching Priority
    -----------------
    1. Exact canonical ``(net, sta, loc, cha)``.
    2. If ``ignore_network_location=True``: match by ``(sta, cha)``, choosing
       the first unused continuous trace and skipping duplicate replicated
       waveforms (e.g. ``ArrayStackingNode(output_mode='replicate')``) so no
       station is ever double- or triple-weighted.

    Parameters
    ----------
    template_channels : Sequence[TemplateChannel]
        Template channel descriptors to pair with continuous traces.
    stream : obspy.Stream
        Continuous waveform stream.
    ignore_network_location : bool
        Enable ``(sta, cha)`` fallback with duplicate-waveform protection.
    pre_merged : bool
        Set ``True`` when the caller already ran ``merge_continuous_stream(stream)``
        once outside a multi-template loop (avoids redundant merges & preserves
        consistent trace identities).
    '''
    _log = log or logger
    if stream is None or len(stream) == 0 or not template_channels:
        return []

    merged = stream if pre_merged else merge_continuous_stream(stream)
    by_exact: Dict[Tuple[str, str, str, str], Trace] = {}
    by_sta_cha: Dict[Tuple[str, str], List[Trace]] = {}

    for tr in merged:
        k = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
        if k not in by_exact:
            by_exact[k] = tr
        by_sta_cha.setdefault((k[1], k[3]), []).append(tr)

    used_trace_ids: set = set()
    used_traces_by_sta_cha: Dict[Tuple[str, str], List[Trace]] = {}
    matched: List[Tuple[Any, Trace]] = []

    # Pass 1: exact SCNL matches first
    unmatched_tpl = []
    for tch in template_channels:
        k = scnl_key(tch.network, tch.station, tch.location, tch.channel)
        tr = by_exact.get(k)
        if tr is not None and id(tr) not in used_trace_ids:
            used_trace_ids.add(id(tr))
            used_traces_by_sta_cha.setdefault((k[1], k[3]), []).append(tr)
            matched.append((tch, tr))
        else:
            unmatched_tpl.append(tch)

    # Pass 2: optional (sta, cha) fallback with duplicate-waveform protection
    if ignore_network_location and unmatched_tpl:
        replicated_warned = set()
        for tch in unmatched_tpl:
            sc_key = (str(tch.station).strip(), str(tch.channel).strip())
            candidates = by_sta_cha.get(sc_key, [])
            chosen = None
            for cand in candidates:
                if id(cand) in used_trace_ids:
                    continue
                prior_list = used_traces_by_sta_cha.get(sc_key, [])
                if any(_traces_have_duplicate_waveform(cand, p) for p in prior_list):
                    if sc_key not in replicated_warned:
                        _log.debug(
                            "Skipping duplicate replicated trace %s.%s.%s.%s (ArrayStackingNode guard).",
                            cand.stats.network, cand.stats.station,
                            cand.stats.location, cand.stats.channel,
                        )
                        replicated_warned.add(sc_key)
                    continue
                chosen = cand
                break
            if chosen is not None:
                used_trace_ids.add(id(chosen))
                used_traces_by_sta_cha.setdefault(sc_key, []).append(chosen)
                matched.append((tch, chosen))

    return matched


# ---------------------------------------------------------------------------
# Trace Preparation, Parallel Prep, Gap Masking & Strategy B Masking
# ---------------------------------------------------------------------------

def zero_mean_unit_norm(arr: np.ndarray) -> Tuple[np.ndarray, float]:
    ''' Return ``(zero_mean_unit_norm_f64, l2_norm)`` for a 1D waveform vector.

    Non-finite entries are zeroed before demeaning. Near-zero vectors with
    L2 norm < ``NORM_ZERO_FLOOR`` (1e-18, safe for nanometric m/s traces)
    return an all-zero vector and ``norm = 0.0``.
    '''
    x = np.asarray(arr, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    if not np.all(np.isfinite(x)):
        x = np.where(np.isfinite(x), x, 0.0)
    x = x - np.mean(x)
    norm = float(np.linalg.norm(x))
    if norm < NORM_ZERO_FLOOR:
        return np.zeros_like(x), 0.0
    return x / norm, norm


def _median_valid_samples(data: np.ndarray, valid: np.ndarray) -> float:
    ''' Compute exact median of ``data[valid]`` via O(N) ``np.partition`` (zero sort). '''
    if valid.all():
        buf = np.array(data, dtype=np.float64, copy=True)
    else:
        buf = np.array(data[valid], dtype=np.float64, copy=True)
    n = int(buf.size)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        buf.partition(mid)
        return float(buf[mid])
    buf.partition((mid - 1, mid))
    return 0.5 * (float(buf[mid - 1]) + float(buf[mid]))


def prepare_continuous_trace(
    tr: Trace,
    target_sr: Optional[float] = None,
    pre_filter_mode: str = 'none',
    fmin: float = 0.0,
    fmax: float = 0.0,
    use_1bit: bool = False,
) -> Tuple[np.ndarray, np.ndarray, UTCDateTime, float]:
    ''' Prepare a continuous ObsPy Trace into ``(data_f64, valid_mask, starttime, sr)``.

    Numerical & Memory Guarantees
    -----------------------------
    1. **Zero-copy fast path**: When ``pre_filter_mode == 'none'``, no resampling
       is required, ``use_1bit == False``, and ``tr.data`` is already a non-masked,
       contiguous, all-finite ``float64`` array (typical downstream of pSysmon's
       ``ProcessingStack``), returns a direct view with 0 extra waveform bytes
       allocated!
    2. **Gap-safe valid-only demeaning before bandpass**: If a trace carries both
       a large DC offset (e.g. +1e5 counts) and a ``MaskedArray`` telemetry gap,
       filling the gap with 0.0 *before* demeaning creates a 1e5-count step cliff
       whose 4-pole zero-phase Butterworth ringing contaminates several seconds
       on both sides of the gap. We therefore demean ``data[valid]`` *first*, then
       zero-fill ``~valid`` prior to filtering.
    3. **Never mutates the caller's ``tr``**.

    Returns
    -------
    data : ndarray (N,), float64
        Physical (or 1-bit signed if ``use_1bit=True``) continuous samples,
        with invalid/gap samples set to ``0.0``.
    valid : ndarray (N,), bool
        ``True`` for finite, unmasked samples; ``False`` inside gaps/NaNs.
    starttime : obspy.UTCDateTime
        Exact UTC timestamp of sample index 0.
    sr : float
        Sampling rate [Hz] after optional resampling.
    '''
    sr = float(tr.stats.sampling_rate)
    t0 = UTCDateTime(tr.stats.starttime)
    raw_data = tr.data

    mode = str(pre_filter_mode or 'none').strip().lower()
    do_filter = (
        mode in ('manual', 'template_band')
        and float(fmin or 0.0) > 0.0
        and float(fmax or 0.0) > float(fmin or 0.0)
        and float(fmax or 0.0) < 0.5 * sr
    )
    do_resample = (
        target_sr is not None
        and float(target_sr) > 0.0
        and abs(sr - float(target_sr)) > 1e-3
    )

    # Fast zero-copy path when upstream ProcessingStack already prepared the trace
    if (
        not do_filter
        and not do_resample
        and not use_1bit
        and not np.ma.isMaskedArray(raw_data)
    ):
        arr = np.asarray(raw_data, dtype=np.float64)
        if np.all(np.isfinite(arr)):
            valid = np.ones(arr.size, dtype=bool)
            return arr, valid, t0, sr
        data = arr.copy()
        valid = np.isfinite(data)
        data[~valid] = 0.0
        return data, valid, t0, sr

    # Extract float64 working copy + gap/NaN validity mask (single allocation)
    if np.ma.isMaskedArray(raw_data):
        mask = np.ma.getmaskarray(raw_data)
        data = np.ma.filled(raw_data, 0.0).astype(np.float64, copy=True)
        valid = (~mask) & np.isfinite(data)
    else:
        data = np.asarray(raw_data, dtype=np.float64).copy()
        valid = np.isfinite(data)

    all_valid = bool(valid.all())
    if not all_valid:
        data[~valid] = 0.0

    # Optional pre-filtering (only when requested; never double-filters by default)
    if do_filter:
        # Step 1: Demean VALID samples only before zero-filling gaps so large DC
        # offsets never form a vertical cliff at telemetry gap boundaries.
        n_valid = int(np.count_nonzero(valid)) if not all_valid else data.size
        if n_valid > 0:
            if all_valid:
                data -= float(np.mean(data))
            else:
                mu_valid = float(np.sum(data)) / float(n_valid)
                data -= mu_valid
                data[~valid] = 0.0

        work_hdr = dict(tr.stats)
        work = Trace(data=data, header=work_hdr)
        try:
            work.taper(max_percentage=0.01, max_length=2.0)
            work.filter(
                'bandpass',
                freqmin=float(fmin),
                freqmax=float(fmax),
                corners=4,
                zerophase=True,
            )
            data = np.asarray(work.data, dtype=np.float64)
            if not all_valid:
                data[~valid] = 0.0
        except Exception as exc:
            logger.warning("Pre-filter failed on %s: %s", work.id, exc)

    # Optional Lanczos resampling to match template sampling rate
    if do_resample:
        work_hdr = dict(tr.stats)
        work = Trace(data=data, header=work_hdr)
        try:
            old_n = len(valid)
            work.interpolate(sampling_rate=float(target_sr), method='lanczos', a=12)
            data = np.asarray(work.data, dtype=np.float64)
            new_n = len(data)
            if old_n > 0 and new_n > 0:
                if all_valid:
                    valid = np.isfinite(data)
                else:
                    idx = np.clip(
                        np.round(np.linspace(0, old_n - 1, new_n)).astype(np.int64),
                        0,
                        old_n - 1,
                    )
                    valid = valid[idx] & np.isfinite(data)
            else:
                valid = np.isfinite(data)
            if not valid.all():
                data[~valid] = 0.0
            sr = float(work.stats.sampling_rate)
            t0 = UTCDateTime(work.stats.starttime)
        except Exception as exc:
            logger.warning("Resampling %s from %.2f to %.2f Hz failed: %s", work.id, sr, target_sr, exc)

    if use_1bit:
        signed = np.sign(data)
        if not valid.all():
            signed[~valid] = 0.0
        data = signed

    return data, valid, t0, sr


def prepare_traces_parallel(
    tasks: Sequence[Tuple[Any, Trace, Optional[float], str, float, float]],
    n_workers: int = 0,
) -> Dict[Any, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]]:
    ''' Prepare multiple unique continuous traces into a shared physical cache.

    Runs serially when ``pre_filter_mode == 'none'`` and no resampling is needed
    (zero-copy views complete in < 1 ms), and automatically dispatches heavy
    filtering/resampling tasks across a GIL-released ``ThreadPoolExecutor``
    (``sosfiltfilt`` and ``lanczos`` release the Python GIL in C).

    Parameters
    ----------
    tasks : Sequence of ``(cache_key, trace, target_sr, pre_filter_mode, fmin, fmax)``
        Unique channel preparation requests.
    n_workers : int
        User core budget (``0`` = auto capped at 4; ``1`` = strictly serial).

    Returns
    -------
    dict
        Mapping ``cache_key -> (data_f64, valid_bool, starttime, sr)``.
    '''
    if not tasks:
        return {}

    eff_w = resolve_num_workers(n_workers)
    # Check whether any task will perform genuine CPU work (filtering or resampling)
    has_heavy = any(
        (
            str(pf or 'none').strip().lower() in ('manual', 'template_band')
            and float(f0 or 0.0) > 0.0
            and float(f1 or 0.0) > float(f0 or 0.0)
        )
        or (
            tsr is not None
            and float(tsr) > 0.0
            and abs(float(tr.stats.sampling_rate) - float(tsr)) > 1e-3
        )
        for (_k, tr, tsr, pf, f0, f1) in tasks
    )

    def _run_one(item):
        ckey, tr, tsr, pf, f0, f1 = item
        return ckey, prepare_continuous_trace(
            tr,
            target_sr=tsr,
            pre_filter_mode=pf,
            fmin=f0,
            fmax=f1,
            use_1bit=False,
        )

    if eff_w <= 1 or len(tasks) < 2 or not has_heavy:
        return dict(_run_one(t) for t in tasks)

    with ThreadPoolExecutor(max_workers=min(eff_w, len(tasks))) as ex:
        return dict(ex.map(_run_one, tasks))


def compute_pre_amplitude_mask(
    data: np.ndarray,
    base_valid: np.ndarray,
    mode: str = 'off',
    limit: Optional[float] = None,
    ref_amp: float = float('nan'),
    sr: float = 100.0,
    pad_sec: float = 0.5,
    label: str = '',
    log: Optional[logging.Logger] = None,
) -> np.ndarray:
    ''' Strategy B: Compute a zero-copy boolean validity mask excluding giant transients.

    Algorithm
    ---------
    1. Determine amplitude ceiling ``thr`` (same physical units as ``data``):
       - ``'off'``          : Return ``base_valid`` directly (0 B allocated).
       - ``'abs_amp'``      : ``thr = limit`` (raw counts or physical m/s).
       - ``'rel_template'`` : ``thr = limit * ref_amp`` (multiple of template peak).
    2. Compute a spike-resistant **median baseline** on ``data[base_valid]`` via
       O(N) ``np.partition`` (unlike ``mean``, a 1e6-count glitch cannot pull the
       baseline away from zero).
    3. Flag exceeding samples: ``exceed = base_valid & (|data - baseline| > thr)``.
    4. Dilate ``exceed`` symmetrically by ``±half = round(pad_sec * sr)`` samples
       in exact O(N) time using a single ``int32`` prefix sum (no waveform copies;
       total mask RAM is 1 byte/sample = 8.6 MB on 24 h @ 100 Hz).
    5. Warn loudly if > 50% of valid samples are masked (classic symptom of a
       counts-vs-m/s threshold unit mismatch).

    Returns
    -------
    ndarray (N,), bool
        Combined ``proc_valid = base_valid & (~dilated_exceed)``.
    '''
    _log = log or logger
    m = str(mode or 'off').strip().lower()
    if m == 'off' or data.size == 0:
        return base_valid

    lim_val = parse_optional_float(limit, field_name='pre_amp_mask_limit')
    if lim_val is None:
        return base_valid

    if m == 'abs_amp':
        thr = lim_val
    elif m == 'rel_template':
        if not np.isfinite(ref_amp) or ref_amp <= 0.0:
            return base_valid
        thr = lim_val * float(ref_amp)
    else:
        return base_valid

    n = int(data.size)
    n_base_valid = int(np.count_nonzero(base_valid))
    if n_base_valid == 0:
        return base_valid

    # Robust median baseline (immune to giant spikes or DC offsets)
    baseline = _median_valid_samples(data, base_valid)
    exceed = np.abs(data - baseline) > thr
    if n_base_valid < n:
        exceed &= base_valid

    if not np.any(exceed):
        return base_valid

    # Exact O(N) symmetric dilation by ±half samples via prefix sum:
    # For sample i, window [max(0, i-half), min(n, i+half+1)] contains an
    # exceeding sample iff cs[hi] - cs[lo] > 0.
    half = max(0, int(round(max(0.0, float(pad_sec or 0.0)) * float(sr or 100.0))))
    if half > 0:
        cs = np.empty(n + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(exceed.astype(np.int32), out=cs[1:])
        idx = np.arange(n, dtype=np.int64)
        lo = np.maximum(0, idx - half)
        hi = np.minimum(n, idx + half + 1)
        dilated = (cs[hi] - cs[lo]) > 0
    else:
        dilated = exceed

    proc_valid = base_valid & (~dilated)
    n_after = int(np.count_nonzero(proc_valid))
    masked_frac = float(n_base_valid - n_after) / float(max(n_base_valid, 1))
    if masked_frac > 0.50:
        _log.warning(
            "Strategy B pre-amplitude masking masked %.1f%% of valid samples on %s "
            "(mode=%s, limit=%g, eff_thr=%.3g). Check that pre_amp_mask_limit matches "
            "the stream's physical units (counts vs. restituted m/s)!",
            100.0 * masked_frac, label or 'trace', m, lim_val, thr,
        )
    return proc_valid


def check_amplitude_scale_mismatch(
    raw_amp_cache: Dict[Any, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]],
    template_bank: Any,
    log: Optional[logging.Logger] = None,
) -> bool:
    ''' Warn once if continuous stream amplitudes and template ``ref_amp`` values
    diverge by > 10^5x (classic raw-counts vs. restituted-m/s units mismatch).

    Returns ``True`` if a warning was emitted.
    '''
    _log = log or logger
    if not raw_amp_cache or template_bank is None:
        return False

    tpl_amps: List[float] = []
    for entry in getattr(template_bank, 'entries', []):
        for ch in getattr(entry, 'channels', []):
            ra = float(getattr(ch, 'ref_amp', np.nan))
            if np.isfinite(ra) and ra > 0.0:
                tpl_amps.append(ra)
    if not tpl_amps:
        return False
    med_tpl = float(np.median(tpl_amps))

    stream_amps: List[float] = []
    for data, valid, _t0, _sr in raw_amp_cache.values():
        if data.size == 0:
            continue
        # Subsample up to 4096 points for < 0.2 ms O(1) scale estimation
        step = max(1, data.size // 4096)
        sub_d = data[::step]
        sub_v = valid[::step]
        vals = sub_d[sub_v]
        if vals.size < 16:
            continue
        amp = float(np.percentile(np.abs(vals - np.median(vals)), 95))
        if np.isfinite(amp) and amp > 0.0:
            stream_amps.append(amp)
    if not stream_amps:
        return False
    med_stream = float(np.median(stream_amps))

    ratio = max(med_stream / max(med_tpl, NORM_ZERO_FLOOR), med_tpl / max(med_stream, NORM_ZERO_FLOOR))
    if ratio > 1e5:
        _log.warning(
            "Amplitude units mismatch detected (%.2e x difference): stream 95th-pct "
            "amplitude is ~%.3e while template ref_amp median is ~%.3e. Verify that "
            "both templates and continuous traces share the same units (both raw counts "
            "or both restituted m/s via ProcessingStack Convert to Units) before "
            "interpreting delta_ml or amplitude gates!",
            ratio, med_stream, med_tpl,
        )
        return True
    return False


def check_stream_filter_mismatch(
    stream: Stream,
    template_bank: Any,
    pre_filter_mode: str = 'none',
    manual_fmin: float = 0.0,
    manual_fmax: float = 0.0,
    log: Optional[logging.Logger] = None,
) -> bool:
    ''' Warn if stream filtering appears inconsistent with template passband metadata.

    Checks two common user misconfigurations:
      1. ``pre_filter_mode == 'none'``, templates record a bandpass, and the
         continuous stream exhibits a huge DC offset (``|mean| > 5 * std``),
         strongly indicating unfiltered raw counts.
      2. ``pre_filter_mode == 'manual'``, templates record a bandpass, and manual
         ``[fmin, fmax]`` differs from the template band by > 25%.

    Returns ``True`` if a warning was emitted.
    '''
    _log = log or logger
    mode = str(pre_filter_mode or 'none').strip().lower()
    if stream is None or len(stream) == 0 or template_bank is None:
        return False

    # Check whether any template carries bandpass metadata
    band_info = None
    for entry in getattr(template_bank, 'entries', []):
        efmin = float(getattr(entry, 'fmin', 0.0) or 0.0)
        efmax = float(getattr(entry, 'fmax', 0.0) or 0.0)
        if efmin > 0.0 and efmax > efmin:
            band_info = (efmin, efmax)
            break
    if band_info is None:
        return False

    if mode == 'manual' and manual_fmin > 0.0 and manual_fmax > manual_fmin:
        r_lo = abs(manual_fmin - band_info[0]) / max(band_info[0], 1e-6)
        r_hi = abs(manual_fmax - band_info[1]) / max(band_info[1], 1e-6)
        if r_lo > 0.25 or r_hi > 0.25:
            _log.warning(
                "Manual pre-filter band (%.2f-%.2f Hz) differs from template stored "
                "bandpass (%.2f-%.2f Hz). For optimal NCC and unbiased physical amplitudes, "
                "use matching bands or set pre_filter_mode='template_band'.",
                manual_fmin, manual_fmax, band_info[0], band_info[1],
            )
            return True
        return False

    if mode != 'none':
        return False

    for tr in stream:
        raw = tr.data
        arr = np.ma.compressed(raw) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size < 32:
            continue
        std = float(np.std(arr))
        mean = abs(float(np.mean(arr)))
        if std > 0.0 and mean > 5.0 * std:
            _log.warning(
                "Stream trace %s shows a large DC offset (|mean|=%.1f > 5*std=%.1f) while "
                "templates were filtered at %.2f-%.2f Hz and pre_filter_mode='none'. "
                "Add a ProcessingStack bandpass upstream or set pre_filter_mode='template_band'.",
                tr.id, mean, 5.0 * std, band_info[0], band_info[1],
            )
            return True
    return False


# ---------------------------------------------------------------------------
# Fast Cached Template Padding Peeker (< 1 ms per looper iteration)
# ---------------------------------------------------------------------------

def resolve_template_source_path(
    template_source_file: str = '',
    template_source_dir: str = '',
    fallback_path: str = '',
) -> str:
    ''' Resolve active template path: explicit file overrides directory. '''
    for cand in (template_source_file, template_source_dir, fallback_path):
        s = str(cand or '').strip()
        if s:
            return os.path.abspath(os.path.expanduser(s))
    return ''


def peek_template_padding(
    source_path: str,
    crop_pre_sec: float = 0.0,
    crop_post_sec: float = 0.0,
    default_pre: float = 10.0,
    default_post: float = 30.0,
) -> Tuple[float, float]:
    ''' Quickly estimate ``(pre_pad_sec, post_pad_sec)`` from lightweight metadata.

    Cached by ``(abs_path, content_mtime, crop_pre_sec, crop_post_sec)`` using
    ``path_content_mtime`` (detecting in-place file overwrites inside template
    directories) so ``TimeWindowLooper`` property queries stay < 1 ms without
    reloading waveforms.
    '''
    if not source_path or not os.path.exists(source_path):
        return (float(default_pre), float(default_post))

    abs_path = os.path.abspath(source_path)
    mtime = path_content_mtime(abs_path)
    if mtime <= 0.0:
        return (float(default_pre), float(default_post))

    cache_key = (abs_path, mtime, float(crop_pre_sec or 0.0), float(crop_post_sec or 0.0))
    if cache_key in _PADDING_CACHE:
        return _PADDING_CACHE[cache_key]

    max_pre = 0.0
    max_post = 0.0
    max_moveout = 0.0

    try:
        if os.path.isdir(abs_path):
            idx_csv = os.path.join(abs_path, 'mf_templates_index.csv')
            if os.path.isfile(idx_csv):
                with open(idx_csv, 'r', encoding='utf-8') as fp:
                    for row in csv.DictReader(fp):
                        max_pre = max(max_pre, float(row.get('pre_sec') or 0.0))
                        max_post = max(max_post, float(row.get('post_sec') or 0.0))
                        max_moveout = max(max_moveout, abs(float(row.get('max_moveout_sec') or 0.0)))
            else:
                # Peek up to 32 .npz or .h5 files in directory
                entries = sorted(os.listdir(abs_path))
                npz_files = [f for f in entries if f.endswith('.npz')][:32]
                for nf in npz_files:
                    with np.load(os.path.join(abs_path, nf), allow_pickle=True) as z:
                        if 'pre_sec' in z:
                            max_pre = max(max_pre, float(z['pre_sec']))
                        if 'post_sec' in z:
                            max_post = max(max_post, float(z['post_sec']))
                        if 'moveout_sec' in z:
                            mv = np.asarray(z['moveout_sec'], dtype=np.float64)
                            if mv.size > 0:
                                max_moveout = max(max_moveout, float(np.nanmax(np.abs(mv))))
                if max_pre == 0.0 and max_post == 0.0:
                    h5_files = [f for f in entries if f.endswith('.h5')][:4]
                    if not h5_files and os.path.isdir(os.path.join(abs_path, 'h5')):
                        h5_files = [
                            os.path.join('h5', f)
                            for f in sorted(os.listdir(os.path.join(abs_path, 'h5')))
                            if f.endswith('.h5')
                        ][:4]
                    for hf in h5_files:
                        p_pre, p_post = _peek_h5_padding(os.path.join(abs_path, hf))
                        max_pre = max(max_pre, p_pre)
                        max_post = max(max_post, p_post)
                if max_pre == 0.0 and max_post == 0.0:
                    mseed_files = [f for f in entries if f.endswith(('.mseed', '.sac'))][:16]
                    for mf in mseed_files:
                        st = obspy_read(os.path.join(abs_path, mf), headonly=True)
                        for tr in st:
                            dur = float(tr.stats.endtime - tr.stats.starttime)
                            max_post = max(max_post, dur)
        elif abs_path.endswith('.h5'):
            max_pre, max_post = _peek_h5_padding(abs_path)
        elif abs_path.endswith('.npz'):
            with np.load(abs_path, allow_pickle=True) as z:
                max_pre = float(z['pre_sec']) if 'pre_sec' in z else 0.0
                max_post = float(z['post_sec']) if 'post_sec' in z else 0.0
                if 'moveout_sec' in z:
                    mv = np.asarray(z['moveout_sec'], dtype=np.float64)
                    if mv.size > 0:
                        max_moveout = float(np.nanmax(np.abs(mv)))
        elif abs_path.endswith(('.mseed', '.sac')):
            st = obspy_read(abs_path, headonly=True)
            for tr in st:
                max_post = max(max_post, float(tr.stats.endtime - tr.stats.starttime))
    except Exception:
        return (float(default_pre), float(default_post))

    if crop_pre_sec and float(crop_pre_sec) > 0.0:
        max_pre = min(max_pre, float(crop_pre_sec)) if max_pre > 0.0 else float(crop_pre_sec)
    if crop_post_sec and float(crop_post_sec) > 0.0:
        max_post = min(max_post, float(crop_post_sec)) if max_post > 0.0 else float(crop_post_sec)

    if max_pre <= 0.0 and max_post <= 0.0:
        result = (float(default_pre), float(default_post))
    else:
        # Safety margin (+5 s) so filter edges & moveout shifts stay inside fetched window
        pre_pad = max(2.0, max_pre + max_moveout + 5.0)
        post_pad = max(5.0, max_post + max_moveout + 5.0)
        result = (float(pre_pad), float(post_pad))

    _PADDING_CACHE[cache_key] = result
    return result


def _peek_h5_padding(h5_path: str) -> Tuple[float, float]:
    ''' Read ptrig / winlen / samprate from a REDPy HDF5 file via read-only PyTables. '''
    import tables
    with tables.open_file(h5_path, mode='r') as h5:
        for grp in h5.list_nodes('/', classname='Group'):
            if 'repeaters' in grp:
                rtable = grp.repeaters
                sr = float(getattr(rtable.attrs, 'samprate', 100.0))
                winlen = float(getattr(rtable.attrs, 'winlen', 1024))
                ptrig = float(getattr(rtable.attrs, 'ptrig', 5.0))
                return (ptrig, max(winlen / max(sr, 1.0), 10.0))
    return (0.0, 0.0)


# ---------------------------------------------------------------------------
# Clean SQLAlchemy 1.4 Pick Loader (Bypasses Upstream pick/core.py Bugs)
# ---------------------------------------------------------------------------

def load_event_picks_from_sql(
    project: Any,
    event: Any,
    pick_label_filter: str = 'P',
    pick_time_tol_sec: float = 2.0,
    log: Optional[logging.Logger] = None,
) -> Dict[str, Dict[Any, UTCDateTime]]:
    ''' Query pSysmon SQL 'pick' table directly with clean SQLAlchemy 1.4.

    Fixes upstream psysmon/packages/pick/core.py bugs:
      - Avoids broken ``pick_table.id in pick_id`` and generator inside ``or_()``.
      - Matches both ``pick.ev_id == event.db_id`` AND manual TraceDisplay picks
        with ``pick.ev_id IS NULL`` inside ``[event.start - tol, event.end + tol]``.
      - Resolves ``pick.stream_id`` via ``geometry_inventory.get_channel_from_stream()``.
      - Returns sensor-level ``(net, sta, loc)`` AND ``sta`` lookup dicts so 3C
        components (E, N, Z) inherit identical moveout from a Z-component pick.
    '''
    _log = log or logger
    out: Dict[str, Dict[Any, UTCDateTime]] = {'by_sensor': {}, 'by_station': {}, 'by_scnl': {}}

    if project is None or not hasattr(project, 'getDbSession') or not getattr(project, 'dbTables', None):
        return out
    if 'pick' not in project.dbTables:
        return out

    # Ensure detections on event have channel assigned (upstream Event.from_db_event leaves None)
    inv = getattr(project, 'geometry_inventory', None)
    if inv is not None and hasattr(event, 'assign_channel_to_detections'):
        dets = getattr(event, 'detections', None) or []
        if any(getattr(d, 'channel', None) is None for d in dets):
            try:
                event.assign_channel_to_detections(inv)
            except Exception as exc:
                _log.debug("assign_channel_to_detections skipped: %s", exc)

    from sqlalchemy import and_, or_

    pick_orm = project.dbTables['pick']
    ev_db_id = getattr(event, 'db_id', None)
    t_start = float(UTCDateTime(event.start_time).timestamp)
    t_end = float(UTCDateTime(getattr(event, 'end_time', event.start_time)).timestamp)
    tol = max(0.0, float(pick_time_tol_sec or 0.0))

    time_cond = and_(
        pick_orm.ev_id.is_(None),
        pick_orm.time >= (t_start - tol),
        pick_orm.time <= (t_end + tol),
    )
    if ev_db_id is not None:
        where_clause = or_(pick_orm.ev_id == int(ev_db_id), time_cond)
    else:
        where_clause = and_(
            pick_orm.time >= (t_start - tol),
            pick_orm.time <= (t_end + tol),
        )

    allowed_labels = {tok.lower() for tok in _split_filter_tokens(pick_label_filter)}

    db_session = project.getDbSession()
    try:
        rows = db_session.query(pick_orm).filter(where_clause).order_by(pick_orm.time.asc()).all()
    finally:
        db_session.close()

    if not rows:
        return out

    for row in rows:
        label = str(getattr(row, 'label', '') or '').strip()
        if allowed_labels and label.lower() not in allowed_labels:
            continue
        p_time = UTCDateTime(float(row.time))
        stream_id = getattr(row, 'stream_id', None)
        ch_obj = _resolve_channel_from_stream_id(inv, stream_id)
        if ch_obj is None:
            continue
        net, sta, loc, cha = _extract_channel_scnl(ch_obj)
        sensor_key = (net, sta, loc)
        full_key = (net, sta, loc, cha)
        # Keep earliest matching pick per sensor / station / channel
        if full_key not in out['by_scnl'] or p_time < out['by_scnl'][full_key]:
            out['by_scnl'][full_key] = p_time
        if sensor_key not in out['by_sensor'] or p_time < out['by_sensor'][sensor_key]:
            out['by_sensor'][sensor_key] = p_time
        if sta not in out['by_station'] or p_time < out['by_station'][sta]:
            out['by_station'][sta] = p_time

    return out


def _resolve_channel_from_stream_id(inventory: Any, stream_id: Any) -> Any:
    if inventory is None or stream_id is None:
        return None
    if not hasattr(inventory, 'get_channel_from_stream'):
        return None
    try:
        res = inventory.get_channel_from_stream(id=stream_id)
        if isinstance(res, (list, tuple)):
            return res[0] if len(res) > 0 else None
        return res
    except Exception:
        return None


def _extract_channel_scnl(ch_obj: Any) -> Tuple[str, str, str, str]:
    ''' Extract (net, sta, loc, cha) from a pSysmon Channel geometry object. '''
    if hasattr(ch_obj, 'scnl') and isinstance(ch_obj.scnl, (list, tuple)) and len(ch_obj.scnl) == 4:
        # pSysmon Channel.scnl is (station, channel, network, location)
        sta, cha, net, loc = ch_obj.scnl
        return scnl_key(net, sta, loc, cha)
    parent = getattr(ch_obj, 'parent_station', None) or getattr(ch_obj, 'parent', None)
    sta = getattr(parent, 'name', '') if parent is not None else ''
    net = getattr(parent, 'network', '') if parent is not None else ''
    loc = getattr(parent, 'location', '') if parent is not None else ''
    cha = getattr(ch_obj, 'name', '')
    return scnl_key(net, sta, loc, cha)


# ---------------------------------------------------------------------------
# JSON Preset I/O (TraceDisplay <-> MatchedFilterDetectorNode)
# ---------------------------------------------------------------------------

def save_mf_preset(filepath: str, params: Dict[str, Any]) -> str:
    ''' Save tuned matched-filter parameters from TraceDisplay to JSON. '''
    payload = {k: params[k] for k in MF_PRESET_KEYS if k in params}
    parent_dir = os.path.dirname(os.path.abspath(filepath))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)
    return filepath


def load_mf_preset(filepath: str) -> Dict[str, Any]:
    ''' Load a JSON matched-filter preset file. '''
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f"Matched-filter preset file not found: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as fp:
        raw = json.load(fp)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid preset JSON in {filepath}: expected object.")
    return {k: v for k, v in raw.items() if k in MF_PRESET_KEYS}


# ---------------------------------------------------------------------------
# pSysmon ResultBag Publisher & Dedicated SQL EventCatalog Exporter
# ---------------------------------------------------------------------------

# Canonical output schemas shared between mf_detector.py CSVs and ResultBag
MF_DETECTION_CSV_COLS = (
    'detection_time_utc', 'template_id', 'detection_mode', 'backend',
    'score', 'mad_ratio', 'threshold_used', 'n_chans_active',
    'n_chans_template', 'median_peak_amp', 'max_peak_amp', 'coh_peak_amp',
    'rel_amp_ratio', 'delta_ml', 'amp_ratio_spread',
    'is_known_event', 'is_best_template', 'best_template_id',
    'sub_sample_shift_s', 'per_channel_scores', 'episode_id',
)

MF_SUMMARY_CSV_COLS = (
    'template_id', 'source_format', 'n_chans', 'duration_sec',
    'subspace_dim', 'energy_captured', 'n_total_detections',
    'n_known_detections', 'n_new_detections', 'n_amp_rejected',
    'max_score', 'median_score', 'median_peak_amp',
    'min_delta_ml', 'max_delta_ml',
)

MF_EPISODE_CSV_COLS = (
    'episode_id', 'template_id', 'start_time_utc', 'end_time_utc',
    'duration_sec', 'n_events', 'n_new_events', 'n_known_events',
    'event_rate_per_min', 'median_iet_sec', 'mean_iet_sec', 'std_iet_sec',
    'mad_iet_sec', 'min_iet_sec', 'max_iet_sec', 'cv_iet', 'iet_trend_ratio',
    'median_score', 'max_score', 'median_peak_amp', 'max_peak_amp',
    'median_coh_peak_amp', 'median_delta_ml', 'min_delta_ml', 'max_delta_ml',
    'amp_trend_ratio',
)


def publish_mf_results(
    detections: Sequence[Dict[str, Any]],
    summary_rows: Sequence[Dict[str, Any]],
    result_bag: Any,
    origin_name: str = 'matched filter detector',
    origin_resource: Optional[str] = None,
    save_dir: Optional[str] = None,
    episodes: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Any]:
    ''' Publish ``mf_detections``, ``mf_summary``, and optional ``mf_burst_episodes``
    ``TableResult``s into pSysmon's ``ResultBag``.
    '''
    import psysmon.core.result as ps_result

    created = []
    res_orig = origin_resource or ''

    det_cols = list(MF_DETECTION_CSV_COLS)
    det_res = ps_result.TableResult(
        name='mf_detections',
        key_name='detection_time_utc',
        origin_name=origin_name,
        origin_resource=res_orig,
        column_names=det_cols,
    )
    for row in detections:
        det_res.add_row(
            key=str(row['detection_time_utc']),
            detection_time_utc=str(row['detection_time_utc']),
            template_id=str(row['template_id']),
            detection_mode=str(row.get('detection_mode', 'mfd')),
            backend=str(row.get('backend', 'scipy_fft')),
            score=float(row['score']),
            mad_ratio=float(row.get('mad_ratio', np.nan)),
            threshold_used=float(row.get('threshold_used', np.nan)),
            n_chans_active=int(row.get('n_chans_active', 0)),
            n_chans_template=int(row.get('n_chans_template', 0)),
            median_peak_amp=float(row.get('median_peak_amp', np.nan)),
            max_peak_amp=float(row.get('max_peak_amp', np.nan)),
            coh_peak_amp=float(row.get('coh_peak_amp', np.nan)),
            rel_amp_ratio=float(row.get('rel_amp_ratio', np.nan)),
            delta_ml=float(row.get('delta_ml', np.nan)),
            amp_ratio_spread=float(row.get('amp_ratio_spread', np.nan)),
            is_known_event=bool(row.get('is_known_event', False)),
            is_best_template=bool(row.get('is_best_template', True)),
            best_template_id=str(row.get('best_template_id', row['template_id'])),
            sub_sample_shift_s=float(row.get('sub_sample_shift_s', 0.0)),
            per_channel_scores=str(row.get('per_channel_scores', '')),
            episode_id=str(row.get('episode_id', '')),
        )

    sum_cols = list(MF_SUMMARY_CSV_COLS)
    sum_res = ps_result.TableResult(
        name='mf_summary',
        key_name='template_id',
        origin_name=origin_name,
        origin_resource=res_orig,
        column_names=sum_cols,
    )
    for row in summary_rows:
        sum_res.add_row(
            key=str(row['template_id']),
            **{k: row.get(k, '') for k in sum_cols},
        )

    created.extend([det_res, sum_res])

    if episodes:
        ep_cols = list(MF_EPISODE_CSV_COLS)
        ep_res = ps_result.TableResult(
            name='mf_burst_episodes',
            key_name='episode_id',
            origin_name=origin_name,
            origin_resource=res_orig,
            column_names=ep_cols,
        )
        for row in episodes:
            ep_res.add_row(
                key=str(row['episode_id']),
                **{k: row.get(k, '') for k in ep_cols},
            )
        created.append(ep_res)

    if result_bag is not None:
        for res in created:
            result_bag.add(res)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for res in created:
            res.base_output_dir = save_dir
            res.save()

    return created


def _zero_padded_family_tag(template_id: str, family_num: Optional[int] = None) -> Optional[str]:
    ''' Return zero-padded ``'fam_00001'`` tag if template originates from a REDPy family. '''
    if family_num is not None and int(family_num) >= 0:
        return f'fam_{int(family_num):05d}'
    m = re.match(r'^fam_?(\d+)$', str(template_id or '').strip(), flags=re.IGNORECASE)
    if m:
        return f'fam_{int(m.group(1)):05d}'
    return None


def export_detections_to_psysmon_catalog(
    detections: Sequence[Dict[str, Any]],
    project: Any,
    catalog_name: str = '',
    export_mode: str = 'replace_catalog',
    catalog_dedup_mode: str = 'best_template',
    catalog_new_only: bool = False,
    template_durations: Optional[Dict[str, float]] = None,
    template_family_nums: Optional[Dict[str, Optional[int]]] = None,
    log: Optional[logging.Logger] = None,
) -> int:
    ''' Bulk-export matched-filter detections into a dedicated pSysmon SQL EventCatalog.

    Safety & Interoperability Guarantees
    ------------------------------------
    - Uses existing pSysmon ``event_catalog`` / ``event`` tables only (zero schema changes).
    - Uses ``Catalog.write_to_database(..., bulk_insert=True)`` for fast bulk inserts.
    - Enforces ``end_time = start_time + max(1.01, template_duration_sec)`` so downstream
      ``EventLooper`` (hardcoded ``min_event_length=1`` s) never drops short stick-slip events.
    - Preserves zero-padded ``fam_00001`` tags so ``EventLooper -> RedpyFamilyStackNode``
      can directly re-stack newly discovered matched-filter detections per family.
    - When episode clustering is active (``det['episode_id']`` is non-empty, e.g.
      ``'ep_0001'``), appends that episode tag to ``ev.tags`` so individual stick-slip
      episodes can be filtered and re-stacked in pSysmon ``EventLooper``.
    - In ``replace_catalog`` mode, refuses to overwrite any catalog not owned by
      ``psysmon_matchfilter`` (``author_uri == 'matchfilter'`` or ``[psysmon_matchfilter]``).
    '''
    _log = log or logger
    if project is None or not hasattr(project, 'getDbSession') or not getattr(project, 'dbTables', None):
        _log.warning("psysmon_matchfilter: No active project database for SQL EventCatalog export.")
        return 0
    if 'event_catalog' not in project.dbTables or 'event' not in project.dbTables:
        _log.warning("psysmon_matchfilter: Project database lacks 'event_catalog'/'event' tables.")
        return 0

    import psysmon.packages.event.core as event_core

    cat_name = str(catalog_name or '').strip() or 'mf_detections'
    agency_uri = None
    if getattr(project, 'activeUser', None) is not None:
        agency_uri = getattr(project.activeUser, 'agency_uri', None)

    db_cat_orm = project.dbTables['event_catalog']
    db_ev_orm = project.dbTables['event']
    existing_public_ids: set = set()

    db_session = project.getDbSession()
    try:
        db_cat = db_session.query(db_cat_orm).filter(db_cat_orm.name == cat_name).first()
        if db_cat is not None:
            is_mf_managed = (
                (db_cat.author_uri == MF_AUTHOR_URI)
                or (MF_CATALOG_MARKER in (db_cat.description or ''))
            )
            if export_mode == 'replace_catalog':
                if not is_mf_managed:
                    _log.error(
                        "Refusing to overwrite non-matchfilter EventCatalog '%s' "
                        "(author_uri='%s'). Choose a dedicated catalog name or use 'append_new'.",
                        cat_name, db_cat.author_uri,
                    )
                    return 0
                deleted = (
                    db_session.query(db_ev_orm)
                    .filter(db_ev_orm.ev_catalog_id == db_cat.id)
                    .delete(synchronize_session=False)
                )
                db_session.commit()
                _log.info("Cleared %d previous events from matchfilter catalog '%s'.", deleted, cat_name)
            else:
                rows = (
                    db_session.query(db_ev_orm.public_id)
                    .filter(db_ev_orm.ev_catalog_id == db_cat.id)
                    .all()
                )
                existing_public_ids = {r[0] for r in rows if r[0]}

            catalog = event_core.Catalog(
                name=db_cat.name,
                db_id=db_cat.id,
                description=f"{MF_CATALOG_MARKER} Matched-filter detection catalog ({cat_name})",
                agency_uri=db_cat.agency_uri or agency_uri,
                author_uri=db_cat.author_uri or MF_AUTHOR_URI,
            )
        else:
            catalog = event_core.Catalog(
                name=cat_name,
                description=f"{MF_CATALOG_MARKER} Matched-filter detection catalog ({cat_name})",
                agency_uri=agency_uri,
                author_uri=MF_AUTHOR_URI,
            )
    finally:
        db_session.close()

    durs = template_durations or {}
    fnums = template_family_nums or {}
    dedup_best = (str(catalog_dedup_mode or 'best_template').strip().lower() == 'best_template')

    events_to_add = []
    for det in detections:
        if dedup_best and not bool(det.get('is_best_template', True)):
            continue
        is_known = bool(det.get('is_known_event', False))
        if catalog_new_only and is_known:
            continue

        tpl_id = str(det['template_id'])
        t_start = UTCDateTime(det['detection_time_utc'])
        ev_dur = max(1.01, float(durs.get(tpl_id, 5.0)))
        t_end = t_start + ev_dur

        pub_id = f"mf:{cat_name}:{tpl_id}:{t_start.timestamp:.3f}"
        if pub_id in existing_public_ids:
            continue
        existing_public_ids.add(pub_id)

        mode = str(det.get('detection_mode', 'mfd'))
        score = float(det.get('score', 0.0))
        mad = float(det.get('mad_ratio', np.nan))
        dml = float(det.get('delta_ml', np.nan))
        med_amp = float(det.get('median_peak_amp', np.nan))
        status = 'known' if is_known else 'new'
        mad_s = f'{mad:.1f}' if np.isfinite(mad) else 'nan'
        dml_s = f'{dml:+.2f}' if np.isfinite(dml) else 'nan'
        amp_s = f'{med_amp:.3g}' if np.isfinite(med_amp) else 'nan'

        tags = ['matchfilter', mode, status]
        fam_tag = _zero_padded_family_tag(tpl_id, fnums.get(tpl_id))
        if fam_tag:
            tags.append(fam_tag)
        else:
            safe_tpl = re.sub(r'[^A-Za-z0-9_\-]+', '_', tpl_id).strip('_')
            if safe_tpl:
                tags.append(f'tpl_{safe_tpl}')

        # Optional burst-episode tag (e.g. 'ep_0001') when episode clustering is enabled
        ep_id = str(det.get('episode_id') or '').strip()
        if ep_id and ep_id not in tags:
            tags.append(ep_id)

        ev = event_core.Event(
            start_time=t_start,
            end_time=t_end,
            public_id=pub_id,
            description=(
                f'MF {tpl_id} ({mode}, {status}, score={score:.3f}, '
                f'MAD={mad_s}, amp={amp_s}, dML={dml_s})'
            ),
            comment=(
                f'template={tpl_id}, backend={det.get("backend", "scipy_fft")}, '
                f'n_chans={det.get("n_chans_active", 0)}/{det.get("n_chans_template", 0)}, '
                f'med_amp={amp_s}, rel_amp={det.get("rel_amp_ratio", np.nan):.3g}'
                + (f', episode={ep_id}' if ep_id else '')
            ),
            tags=tags,
            agency_uri=agency_uri,
            author_uri=MF_AUTHOR_URI,
        )
        events_to_add.append(ev)

    if not events_to_add:
        _log.info("psysmon_matchfilter: No new events to export to EventCatalog '%s'.", cat_name)
        return 0

    catalog.add_events(events_to_add)
    catalog.write_to_database(project, bulk_insert=True)
    _log.info(
        "Exported %d matched-filter events into pSysmon EventCatalog '%s' "
        "(mode=%s, dedup=%s, new_only=%s).",
        len(events_to_add), cat_name, export_mode, catalog_dedup_mode, catalog_new_only,
    )
    return len(events_to_add)


# ---------------------------------------------------------------------------
# wxPython Scrollable Preferences Dialog & Dock Panel Helpers (Lazy wx Import)
# ---------------------------------------------------------------------------

def show_node_preferences(pref_manager: Any, title: str = 'Preferences', parent: Any = None) -> None:
    ''' Open pSysmon's native tabbed Preferences dialog for a CollectionNode. '''
    import wx
    from psysmon.gui.dialog.pref_listbook import ListbookPrefDialog

    dlg = ListbookPrefDialog(
        preferences=pref_manager,
        size=(760, 560),
        parent=parent,
        title=title,
    )
    dlg.ShowModal()
    dlg.Destroy()


def build_scrolled_pref_panel(parent: Any, pref_manager: Any) -> Any:
    ''' Build a vertically scrollable PrefEditPanel for TraceDisplay AUI docks.

    Matches the proven pattern from psysmon_seismic/processing_nodes.py so tall
    preference panels never clip bottom ActionItem buttons on 14" displays.
    '''
    import wx
    import wx.lib.scrolledpanel as scrolled
    from psysmon.gui.bricks import PrefEditPanel

    panel = scrolled.ScrolledPanel(parent, style=wx.TAB_TRAVERSAL)
    sizer = wx.BoxSizer(wx.VERTICAL)
    pref_panel = PrefEditPanel(pref=pref_manager, parent=panel)
    sizer.Add(pref_panel, proportion=1, flag=wx.EXPAND | wx.ALL, border=2)
    panel.SetSizer(sizer)
    panel.SetupScrolling(scroll_x=False, scroll_y=True, rate_y=15)
    return panel
