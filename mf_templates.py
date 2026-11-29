# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Universal template bank ingestion for ``psysmon_matchfilter``.

Supported Input Formats (Zero ``redpy`` or ``eqcorrscan`` Imports)
------------------------------------------------------------------
Keeping this loader free of ``redpy`` (which forces ``matplotlib.use('agg')``)
and ``eqcorrscan`` guarantees that pSysmon's wxPython ``WXAgg`` backend stays
intact even when loading REDPy ``*.h5`` databases directly inside ``TraceDisplay``:

  1. ``MatchedFilterTemplateBuilderNode`` directories (``mf_templates_index.csv``
     + lossless FLOAT64 ``.mseed`` + ``.npz`` metadata).
  2. ``psysmon_redpy`` family stacks (``famNNNNN_stack.mseed`` + ``.npz`` +
     auto-harvested sibling ``famNNNNN_aligned_events_meta.csv`` & aligned streams).
  3. ``psysmon_redpy`` aligned streams alone (``famNNNNN_aligned.pkl`` / ``.mseed``
     or split per-station ``famNNNNN_<SCNL>_aligned.*``).
  4. Direct read-only PyTables REDPy HDF5 databases (``*.h5``).
  5. Generic custom ObsPy-readable waveform files/folders (``.mseed``, ``.sac``, ``.pkl``).

Physical Amplitude (``ref_amp``) & 1-Bit Integrity Guarantees
-------------------------------------------------------------
- Every ``TemplateChannel`` stores BOTH:
  - ``unit_norm_data``      : Zero-mean unit-norm template used for correlation
                              (1-bit square wave when ``use_1bit=True``).
  - ``phys_unit_norm_data`` : Zero-mean unit-norm of the **physical** waveform
                              (NEVER 1-bit distorted; aliases ``unit_norm_data``
                              when ``use_1bit=False``) so coherent least-squares
                              amplitude/``delta_ml`` estimation remains unbiased
                              even under ``use_1bit=True``.
- ``TemplateBankEntry.aligned_events`` ALWAYS stays physical (1-bit sign is
  applied only inside ``build_subspace_basis`` when constructing the correlation
  basis, preserving a physical SVD basis for amplitude estimation).
- Cropping via ``crop_pre_sec`` / ``crop_post_sec`` proportionally rescales
  ``ref_amp`` by ``peak(cropped) / peak(original)`` so ``delta_ml`` and Strategy B
  ``rel_template`` thresholds stay physically accurate when cropping long codas.
- ``psysmon_redpy`` stack & aligned ``.pkl`` loaders account for ``normalize_mode``:
  when ``normalize_mode == 'none'`` (where ``scale_factor == 1.0`` is a sentinel)
  or ``aligned_stream_apply_norm == False``, physical peaks are measured directly
  from the waveforms; when ``normalize_mode == 'rms'``, RMS scale factors are
  converted to physical peaks via ``rms_scale * (peak / rms)``.
'''

from __future__ import annotations

import csv
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime, read as obspy_read

from .mf_utils import (
    NORM_ZERO_FLOOR,
    format_scnl,
    match_station_channel,
    normalize_location,
    parse_scnl_string,
    parse_template_filter,
    scnl_key,
    template_matches_filter,
    zero_mean_unit_norm,
)

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')


def _vectorized_unit_norm_stack(mat: np.ndarray) -> Optional[np.ndarray]:
    ''' Compute an equal-weight unit-norm average stack across rows of ``(M, L)``.

    Replaces per-event Python loops with vectorized NumPy demeaning and L2
    normalization, rejecting near-zero rows below ``NORM_ZERO_FLOOR`` (1e-18).
    '''
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 4:
        return None
    clean = np.where(np.isfinite(arr), arr, 0.0)
    zm = clean - np.mean(clean, axis=1, keepdims=True)
    norms = np.linalg.norm(zm, axis=1)
    good = norms > NORM_ZERO_FLOOR
    if not np.any(good):
        return None
    unit_rows = zm[good] / norms[good, np.newaxis]
    return np.mean(unit_rows, axis=0)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TemplateChannel:
    ''' Single-channel waveform template with moveout & physical amplitude metadata.

    Timing Convention
    -----------------
    For an event onset ``t_onset``, this channel's template window spans:
        ``[t_onset + moveout_sec - pre_sec,  t_onset + moveout_sec - pre_sec + duration_sec]``
    '''
    network: str
    station: str
    location: str
    channel: str
    sampling_rate: float
    data: np.ndarray                             # float64 physical/stack waveform
    moveout_sec: float = 0.0                     # arrival offset relative to t_onset [s]
    pre_sec: float = 0.0                         # seconds before channel reference [s]
    ref_amp: float = float('nan')                # physical peak amplitude (counts or m/s)
    unit_norm_data: Optional[np.ndarray] = None       # correlation vector (may be 1-bit)
    phys_unit_norm_data: Optional[np.ndarray] = None  # physical unit vector (never 1-bit)

    def __post_init__(self) -> None:
        self.network = str(self.network or '').strip()
        self.station = str(self.station or '').strip()
        self.location = normalize_location(self.location)
        self.channel = str(self.channel or '').strip()
        self.sampling_rate = float(self.sampling_rate)
        self.data = np.asarray(self.data, dtype=np.float64)
        self.moveout_sec = float(self.moveout_sec)
        self.pre_sec = float(self.pre_sec)
        if not np.isfinite(self.ref_amp) or self.ref_amp <= 0.0:
            if self.data.size > 0:
                centered = self.data - np.nanmean(self.data)
                peak = float(np.nanmax(np.abs(centered)))
                self.ref_amp = peak if (np.isfinite(peak) and peak > 0.0) else float('nan')
        if self.phys_unit_norm_data is None:
            if self.unit_norm_data is not None:
                # Caller provided only unit_norm_data (non-1bit direct construction)
                phys_u, _ = zero_mean_unit_norm(self.data)
                self.phys_unit_norm_data = phys_u if phys_u.size == self.unit_norm_data.size else self.unit_norm_data
            else:
                self.phys_unit_norm_data, _ = zero_mean_unit_norm(self.data)
        if self.unit_norm_data is None:
            # Share exact array reference when use_1bit=False (zero duplicate RAM)
            self.unit_norm_data = self.phys_unit_norm_data

    @property
    def scnl(self) -> Tuple[str, str, str, str]:
        return (self.network, self.station, self.location, self.channel)

    @property
    def scnl_str(self) -> str:
        return format_scnl(self.network, self.station, self.location, self.channel)

    @property
    def npts(self) -> int:
        return int(self.data.size)

    @property
    def duration_sec(self) -> float:
        return float(self.npts) / self.sampling_rate if self.sampling_rate > 0 else 0.0

    @property
    def post_sec(self) -> float:
        return max(0.0, self.duration_sec - self.pre_sec)


@dataclass
class TemplateBankEntry:
    ''' Multi-channel template (plus optional physical aligned event matrix for SVD). '''
    template_id: str
    channels: List[TemplateChannel]
    pre_sec: float
    post_sec: float
    source_format: str
    source_path: str
    family_num: Optional[int] = None
    fmin: float = 0.0
    fmax: float = 0.0
    known_event_times_utc: List[float] = field(default_factory=list)
    aligned_events: Optional[Dict[Tuple[str, str, str, str], np.ndarray]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_sec(self) -> float:
        if self.channels:
            return max(ch.duration_sec for ch in self.channels)
        return float(self.pre_sec + self.post_sec)

    @property
    def max_moveout_sec(self) -> float:
        if not self.channels:
            return 0.0
        return float(max(abs(ch.moveout_sec) for ch in self.channels))

    @property
    def min_moveout_sec(self) -> float:
        if not self.channels:
            return 0.0
        return float(min(ch.moveout_sec for ch in self.channels))

    @property
    def n_aligned_events(self) -> int:
        if not self.aligned_events:
            return 0
        return int(max((arr.shape[0] for arr in self.aligned_events.values() if arr.ndim == 2), default=0))


@dataclass
class TemplateBank:
    ''' Collection of loaded TemplateBankEntry objects. '''
    entries: List[TemplateBankEntry]
    source_path: str
    warnings: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def template_ids(self) -> List[str]:
        return [e.template_id for e in self.entries]

    def by_id(self, template_id: str) -> Optional[TemplateBankEntry]:
        for e in self.entries:
            if e.template_id == template_id:
                return e
        return None

    @property
    def max_pre_sec(self) -> float:
        return max((e.pre_sec for e in self.entries), default=0.0)

    @property
    def max_post_sec(self) -> float:
        return max((e.post_sec for e in self.entries), default=0.0)

    @property
    def max_moveout_sec(self) -> float:
        return max((e.max_moveout_sec for e in self.entries), default=0.0)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def load_template_bank(
    source_path: str,
    family_filter: str = 'all',
    station_filter: str = '',
    channel_filter: str = '',
    crop_pre_sec: float = 0.0,
    crop_post_sec: float = 0.0,
    use_1bit: bool = False,
    log: Optional[logging.Logger] = None,
) -> TemplateBank:
    ''' Load a ``TemplateBank`` from any supported file or directory path.

    Applies family/template filtering, station/channel glob filtering, optional
    pre/post cropping (with proportional ``ref_amp`` rescaling), and optional
    1-bit correlation normalization (while preserving physical ``phys_unit_norm_data``
    and physical ``aligned_events``).
    '''
    _log = log or logger
    if not source_path or not str(source_path).strip():
        raise ValueError("Template source path is empty.")
    abs_path = os.path.abspath(os.path.expanduser(str(source_path).strip()))
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Template source not found: {abs_path}")

    parsed_filter = parse_template_filter(family_filter)
    warnings_list: List[str] = []
    entries: List[TemplateBankEntry] = []

    if os.path.isdir(abs_path):
        entries = _load_from_directory(abs_path, parsed_filter, warnings_list, _log)
    else:
        entries = _load_from_file(abs_path, parsed_filter, warnings_list, _log)

    # Apply station/channel filters, optional cropping, and optional 1-bit sign norm
    filtered_entries: List[TemplateBankEntry] = []
    for entry in entries:
        kept_ch: List[TemplateChannel] = []
        for ch in entry.channels:
            if not match_station_channel(
                ch.station, ch.channel,
                station_filter=station_filter,
                channel_filter=channel_filter,
            ):
                continue
            ch_proc = _crop_and_prepare_channel(
                ch,
                crop_pre_sec=float(crop_pre_sec or 0.0),
                crop_post_sec=float(crop_post_sec or 0.0),
                use_1bit=bool(use_1bit),
            )
            if ch_proc is not None and ch_proc.npts >= 4:
                kept_ch.append(ch_proc)

        if not kept_ch:
            continue

        # Crop aligned_events consistently while keeping them strictly physical
        cropped_aligned = None
        if entry.aligned_events:
            cropped_aligned = {}
            kept_map = {c.scnl: c for c in kept_ch}
            for scnl_k, mat in entry.aligned_events.items():
                if scnl_k not in kept_map:
                    continue
                orig_ch = next((c for c in entry.channels if c.scnl == scnl_k), None)
                if orig_ch is None:
                    continue
                sub_mat = _crop_aligned_matrix(
                    mat,
                    orig_pre_sec=orig_ch.pre_sec,
                    sr=orig_ch.sampling_rate,
                    crop_pre_sec=float(crop_pre_sec or 0.0),
                    crop_post_sec=float(crop_post_sec or 0.0),
                )
                if sub_mat is not None and sub_mat.shape[1] >= 4:
                    cropped_aligned[scnl_k] = sub_mat
            if not cropped_aligned:
                cropped_aligned = None

        new_pre = max(c.pre_sec for c in kept_ch)
        new_post = max(c.post_sec for c in kept_ch)
        entry.channels = kept_ch
        entry.pre_sec = float(new_pre)
        entry.post_sec = float(new_post)
        entry.aligned_events = cropped_aligned
        filtered_entries.append(entry)

    return TemplateBank(entries=filtered_entries, source_path=abs_path, warnings=warnings_list)


# ---------------------------------------------------------------------------
# Cropping & Channel Preparation
# ---------------------------------------------------------------------------

def _compute_crop_slice(
    npts: int,
    orig_pre_sec: float,
    sr: float,
    crop_pre_sec: float,
    crop_post_sec: float,
) -> Tuple[int, int, float]:
    ''' Return ``(start_idx, end_idx, new_pre_sec)`` for optional template cropping. '''
    if crop_pre_sec <= 0.0 and crop_post_sec <= 0.0:
        return 0, npts, orig_pre_sec
    idx_ref = int(round(orig_pre_sec * sr))
    idx_ref = max(0, min(npts - 1, idx_ref))
    if crop_pre_sec > 0.0:
        start_idx = max(0, idx_ref - int(round(crop_pre_sec * sr)))
    else:
        start_idx = 0
    if crop_post_sec > 0.0:
        end_idx = min(npts, idx_ref + int(round(crop_post_sec * sr)))
    else:
        end_idx = npts
    if end_idx <= start_idx + 3:
        return 0, npts, orig_pre_sec
    new_pre_sec = float(idx_ref - start_idx) / sr
    return start_idx, end_idx, new_pre_sec


def _crop_and_prepare_channel(
    ch: TemplateChannel,
    crop_pre_sec: float,
    crop_post_sec: float,
    use_1bit: bool,
) -> Optional[TemplateChannel]:
    ''' Crop a ``TemplateChannel``, proportionally rescale ``ref_amp``, and build
    both ``phys_unit_norm_data`` and (optional 1-bit) ``unit_norm_data``.
    '''
    start_idx, end_idx, new_pre = _compute_crop_slice(
        ch.npts, ch.pre_sec, ch.sampling_rate, crop_pre_sec, crop_post_sec
    )
    seg = np.asarray(ch.data[start_idx:end_idx], dtype=np.float64).copy()
    if seg.size < 4:
        return None

    # Physical zero-mean unit-norm (ALWAYS built from physical waveform, never 1-bit)
    phys_unit, phys_norm = zero_mean_unit_norm(seg)
    if phys_norm < NORM_ZERO_FLOOR:
        return None

    if use_1bit:
        unit_norm, norm_val = zero_mean_unit_norm(np.sign(seg))
        if norm_val < NORM_ZERO_FLOOR:
            return None
    else:
        unit_norm = phys_unit

    # Proportionally rescale physical ref_amp when cropping removes the original peak.
    # Measure both peaks on the same globally demeaned waveform ``orig_c`` so
    # cropping that retains the original peak keeps ``seg_peak / orig_peak == 1.0``
    # exactly without sub-window mean drift.
    new_ref_amp = ch.ref_amp
    if (start_idx > 0 or end_idx < ch.npts) and np.isfinite(ch.ref_amp) and ch.ref_amp > 0.0:
        orig_c = ch.data - np.nanmean(ch.data)
        seg_c = orig_c[start_idx:end_idx]
        orig_peak = float(np.nanmax(np.abs(orig_c))) if orig_c.size else 0.0
        seg_peak = float(np.nanmax(np.abs(seg_c))) if seg_c.size else 0.0
        if (
            np.isfinite(orig_peak)
            and np.isfinite(seg_peak)
            and orig_peak > NORM_ZERO_FLOOR
            and seg_peak > NORM_ZERO_FLOOR
        ):
            new_ref_amp = float(ch.ref_amp) * (seg_peak / orig_peak)

    return TemplateChannel(
        network=ch.network,
        station=ch.station,
        location=ch.location,
        channel=ch.channel,
        sampling_rate=ch.sampling_rate,
        data=seg,
        moveout_sec=ch.moveout_sec,
        pre_sec=new_pre,
        ref_amp=new_ref_amp,
        unit_norm_data=unit_norm,
        phys_unit_norm_data=phys_unit,
    )


def _crop_aligned_matrix(
    mat: np.ndarray,
    orig_pre_sec: float,
    sr: float,
    crop_pre_sec: float,
    crop_post_sec: float,
    use_1bit: bool = False,
) -> Optional[np.ndarray]:
    ''' Crop an ``(M, L)`` aligned-event matrix while preserving physical amplitudes.

    Note: ``use_1bit`` is kept in the signature for compatibility only; aligned
    events are intentionally kept physical so ``mf_subspace.build_subspace_basis``
    can build both a 1-bit correlation basis and a physical amplitude basis.
    '''
    _ = use_1bit
    if mat is None or mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] < 4:
        return None
    start_idx, end_idx, _ = _compute_crop_slice(
        mat.shape[1], orig_pre_sec, sr, crop_pre_sec, crop_post_sec
    )
    return np.asarray(mat[:, start_idx:end_idx], dtype=np.float64).copy()


# ---------------------------------------------------------------------------
# Directory & File Dispatchers
# ---------------------------------------------------------------------------

def _load_from_directory(
    dir_path: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> List[TemplateBankEntry]:
    # Format 1: MatchedFilterTemplateBuilderNode directory
    idx_csv = os.path.join(dir_path, 'mf_templates_index.csv')
    if os.path.isfile(idx_csv):
        return _load_mf_builder_dir(dir_path, idx_csv, parsed_filter, warnings_list, log)

    files = sorted(os.listdir(dir_path))

    # Format 2: psysmon_redpy family stacks (famNNNNN_stack.mseed or .npz)
    stack_mseeds = [f for f in files if re.match(r'^fam\d+_stack\.mseed$', f, re.IGNORECASE)]
    if stack_mseeds:
        entries = []
        for sf in stack_mseeds:
            e = _load_redpy_stack_file(
                os.path.join(dir_path, sf), parsed_filter, warnings_list, log
            )
            if e is not None:
                entries.append(e)
        return entries

    # Format 3: psysmon_redpy aligned streams alone
    aligned_fams = _discover_redpy_aligned_families(dir_path, files)
    if aligned_fams:
        entries = []
        for fam_prefix, aligned_files in sorted(aligned_fams.items()):
            e = _load_redpy_aligned_family(
                dir_path, fam_prefix, aligned_files, parsed_filter, warnings_list, log
            )
            if e is not None:
                entries.append(e)
        return entries

    # Format 4: Direct REDPy HDF5 inside folder or <dir>/h5/
    h5_candidates = [os.path.join(dir_path, f) for f in files if f.endswith('.h5')]
    h5_sub = os.path.join(dir_path, 'h5')
    if not h5_candidates and os.path.isdir(h5_sub):
        h5_candidates = [
            os.path.join(h5_sub, f) for f in sorted(os.listdir(h5_sub)) if f.endswith('.h5')
        ]
    if h5_candidates:
        entries = []
        for h5p in h5_candidates:
            entries.extend(_load_redpy_h5_direct(h5p, parsed_filter, warnings_list, log))
        return entries

    # Format 5: Generic folder of .mseed / .sac / .pkl files
    generic_files = [
        f for f in files
        if f.lower().endswith(('.mseed', '.sac', '.pkl', '.pickle'))
        and not f.lower().endswith('_aligned.mseed')
        and not f.lower().endswith('_aligned.pkl')
    ]
    entries = []
    for gf in generic_files:
        e = _load_generic_stream_file(
            os.path.join(dir_path, gf), parsed_filter, warnings_list, log
        )
        if e is not None:
            entries.append(e)
    return entries


def _load_from_file(
    file_path: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> List[TemplateBankEntry]:
    low = file_path.lower()
    base = os.path.basename(file_path)
    dir_path = os.path.dirname(file_path)

    if base == 'mf_templates_index.csv':
        return _load_mf_builder_dir(dir_path, file_path, parsed_filter, warnings_list, log)

    if low.endswith('.h5'):
        return _load_redpy_h5_direct(file_path, parsed_filter, warnings_list, log)

    if re.match(r'^fam\d+_stack\.(mseed|npz)$', base, re.IGNORECASE):
        mseed_path = re.sub(r'\.npz$', '.mseed', file_path, flags=re.IGNORECASE)
        if os.path.isfile(mseed_path):
            e = _load_redpy_stack_file(mseed_path, parsed_filter, warnings_list, log)
            return [e] if e is not None else []
        e = _load_redpy_stack_npz_only(file_path, parsed_filter, warnings_list, log)
        return [e] if e is not None else []

    m_al = re.match(r'^(fam\d+)(?:_.*)?_aligned\.(pkl|mseed)$', base, re.IGNORECASE)
    if m_al:
        fam_prefix = m_al.group(1)
        e = _load_redpy_aligned_family(
            dir_path, fam_prefix, [base], parsed_filter, warnings_list, log
        )
        return [e] if e is not None else []

    if low.endswith('.npz'):
        # Check sibling .mseed from MatchedFilterTemplateBuilderNode
        mseed_sib = re.sub(r'\.npz$', '.mseed', file_path, flags=re.IGNORECASE)
        if os.path.isfile(mseed_sib):
            e = _load_mf_builder_pair(mseed_sib, file_path, parsed_filter, warnings_list, log)
            return [e] if e is not None else []
        e = _load_redpy_stack_npz_only(file_path, parsed_filter, warnings_list, log)
        return [e] if e is not None else []

    # Generic ObsPy file (possibly with sibling .npz metadata from builder)
    npz_sib = re.sub(r'\.(mseed|sac|pkl|pickle)$', '.npz', file_path, flags=re.IGNORECASE)
    if os.path.isfile(npz_sib):
        e = _load_mf_builder_pair(file_path, npz_sib, parsed_filter, warnings_list, log)
        if e is not None:
            return [e]

    e = _load_generic_stream_file(file_path, parsed_filter, warnings_list, log)
    return [e] if e is not None else []


# ---------------------------------------------------------------------------
# Format 1: MatchedFilterTemplateBuilderNode Directory
# ---------------------------------------------------------------------------

def _load_mf_builder_dir(
    dir_path: str,
    idx_csv: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> List[TemplateBankEntry]:
    entries: List[TemplateBankEntry] = []
    with open(idx_csv, 'r', encoding='utf-8') as fp:
        for row in csv.DictReader(fp):
            tid = str(row.get('template_id') or '').strip()
            if not tid:
                continue
            fam_num = _extract_fam_num(tid)
            if not template_matches_filter(tid, fam_num, parsed_filter):
                continue
            mseed_rel = str(row.get('mseed_file') or f'{tid}.mseed').strip()
            npz_rel = str(row.get('npz_file') or f'{tid}.npz').strip()
            mseed_path = mseed_rel if os.path.isabs(mseed_rel) else os.path.join(dir_path, mseed_rel)
            npz_path = npz_rel if os.path.isabs(npz_rel) else os.path.join(dir_path, npz_rel)
            if not os.path.isfile(mseed_path):
                warnings_list.append(f"Missing template MiniSEED listed in index: {mseed_path}")
                continue
            e = _load_mf_builder_pair(
                mseed_path,
                npz_path if os.path.isfile(npz_path) else None,
                None,  # already filtered
                warnings_list,
                log,
                override_tid=tid,
            )
            if e is not None:
                entries.append(e)
    return entries


def _load_mf_builder_pair(
    mseed_path: str,
    npz_path: Optional[str],
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
    override_tid: Optional[str] = None,
) -> Optional[TemplateBankEntry]:
    tid = override_tid or os.path.splitext(os.path.basename(mseed_path))[0]
    fam_num = _extract_fam_num(tid)
    if not template_matches_filter(tid, fam_num, parsed_filter):
        return None

    st = obspy_read(mseed_path)
    meta: Dict[str, Any] = {}
    moveout_map: Dict[Tuple[str, str, str, str], float] = {}
    ref_amp_map: Dict[Tuple[str, str, str, str], float] = {}
    known_times: List[float] = []
    pre_sec = 0.0
    post_sec = 0.0
    fmin = 0.0
    fmax = 0.0

    if npz_path and os.path.isfile(npz_path):
        with np.load(npz_path, allow_pickle=True) as z:
            if 'template_id' in z and not override_tid:
                tid = str(z['template_id'].item() if z['template_id'].ndim == 0 else z['template_id'])
            if 'pre_sec' in z:
                pre_sec = float(z['pre_sec'])
            if 'post_sec' in z:
                post_sec = float(z['post_sec'])
            if 'fmin' in z:
                fmin = float(z['fmin'])
            if 'fmax' in z:
                fmax = float(z['fmax'])
            if 'known_event_times_utc' in z:
                kt = np.asarray(z['known_event_times_utc'], dtype=np.float64).ravel()
                known_times = [float(t) for t in kt if np.isfinite(t)]
            elif 'event_start_utc' in z:
                val = z['event_start_utc'].item() if z['event_start_utc'].ndim == 0 else z['event_start_utc']
                if val:
                    known_times = [float(UTCDateTime(str(val)).timestamp)]
            if 'channels' in z:
                ch_strs = [str(x) for x in np.asarray(z['channels']).ravel()]
                mv_arr = np.asarray(z['moveout_sec'], dtype=np.float64).ravel() if 'moveout_sec' in z else np.zeros(len(ch_strs))
                amp_arr = np.asarray(z['ref_amp_by_ch'], dtype=np.float64).ravel() if 'ref_amp_by_ch' in z else np.full(len(ch_strs), np.nan)
                for i, cs in enumerate(ch_strs):
                    k = parse_scnl_string(cs)
                    if i < mv_arr.size:
                        moveout_map[k] = float(mv_arr[i])
                    if i < amp_arr.size and np.isfinite(amp_arr[i]) and amp_arr[i] > 0:
                        ref_amp_map[k] = float(amp_arr[i])
            if 'time_reference_mode' in z:
                meta['time_reference_mode'] = str(z['time_reference_mode'])

    channels: List[TemplateChannel] = []
    for tr in st:
        k = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
        mv = moveout_map.get(k, 0.0)
        ramp = ref_amp_map.get(k, float('nan'))
        channels.append(TemplateChannel(
            network=k[0], station=k[1], location=k[2], channel=k[3],
            sampling_rate=float(tr.stats.sampling_rate),
            data=np.asarray(tr.data, dtype=np.float64),
            moveout_sec=mv,
            pre_sec=pre_sec,
            ref_amp=ramp,
        ))

    if not channels:
        return None
    if post_sec <= 0.0:
        post_sec = max(c.post_sec for c in channels)

    return TemplateBankEntry(
        template_id=tid,
        channels=channels,
        pre_sec=pre_sec,
        post_sec=post_sec,
        source_format='mf_builder',
        source_path=mseed_path,
        family_num=fam_num,
        fmin=fmin,
        fmax=fmax,
        known_event_times_utc=known_times,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Format 2 & 3: psysmon_redpy Family Stacks & Aligned Event Streams
# ---------------------------------------------------------------------------

def _harvest_redpy_meta_csv(meta_csv_path: str) -> Tuple[List[float], Dict[Tuple[str, str, str, str], float]]:
    ''' Read known_event_times_utc and median physical scale_factor per SCNL from
    sibling famNNNNN_aligned_events_meta.csv generated by psysmon_redpy.
    '''
    known_set = set()
    amps_by_ch: Dict[Tuple[str, str, str, str], List[float]] = {}
    if not os.path.isfile(meta_csv_path):
        return [], {}
    try:
        with open(meta_csv_path, 'r', encoding='utf-8') as fp:
            for row in csv.DictReader(fp):
                t_str = (row.get('aligned_time_utc') or row.get('orig_time_utc') or '').strip()
                if t_str:
                    try:
                        known_set.add(round(float(UTCDateTime(t_str).timestamp), 3))
                    except Exception:
                        pass
                sc = (row.get('scnl') or row.get('channel_id') or '').strip()
                if sc:
                    k = parse_scnl_string(sc)
                else:
                    k = scnl_key(
                        row.get('network', ''), row.get('station', ''),
                        row.get('location', ''), row.get('channel', ''),
                    )
                sf_raw = row.get('scale_factor') or row.get('max_amp') or ''
                if sf_raw:
                    try:
                        val = float(sf_raw)
                        if np.isfinite(val) and val > 0.0:
                            amps_by_ch.setdefault(k, []).append(val)
                    except ValueError:
                        pass
    except Exception as exc:
        logger.debug("Could not parse sibling meta CSV %s: %s", meta_csv_path, exc)

    med_amps = {k: float(np.median(vs)) for k, vs in amps_by_ch.items() if vs}
    return sorted(known_set), med_amps


def _discover_redpy_aligned_families(dir_path: str, files: Sequence[str]) -> Dict[str, List[str]]:
    fams: Dict[str, List[str]] = {}
    for f in files:
        m = re.match(r'^(fam\d+)(?:_.+)?_aligned\.(pkl|mseed)$', f, re.IGNORECASE)
        if m:
            fams.setdefault(m.group(1), []).append(f)
    return fams


def _resolve_redpy_channel_ref_amp(
    stack_data: np.ndarray,
    csv_scale: float,
    aligned_peak: float,
    normalize_mode: str = '',
    normalize_stack_output: bool = False,
) -> float:
    ''' Resolve physical peak ``ref_amp`` for a ``psysmon_redpy`` stacked channel.

    Handles all four ``RedpyFamilyStackNode`` / ``RedpyOutputNode`` normalization
    modes accurately:
      - ``'none'`` : ``scale_factor`` in ``_meta.csv`` is the sentinel ``1.0``
        (NOT a physical amplitude). When ``normalize_stack_output=False`` the
        stack trace itself carries true physical amplitude; otherwise use the
        median peak measured directly from un-normalized aligned events.
      - ``'rms'``  : ``scale_factor`` is RMS (typically 3x–6x smaller than peak).
        Prefer un-normalized aligned event peak when available, otherwise scale
        ``csv_scale * (peak(stack) / rms(stack))`` to convert RMS -> peak.
      - ``'window_amp'`` / ``'peak'`` / unspecified : ``scale_factor`` is already
        a physical peak amplitude.
    '''
    nmode = str(normalize_mode or '').strip().lower()
    arr = np.asarray(stack_data, dtype=np.float64)
    centered = arr - np.nanmean(arr) if arr.size else arr
    st_peak = float(np.nanmax(np.abs(centered))) if centered.size else float('nan')

    if nmode == 'none':
        if not normalize_stack_output and np.isfinite(st_peak) and st_peak > NORM_ZERO_FLOOR:
            return st_peak
        if np.isfinite(aligned_peak) and aligned_peak > NORM_ZERO_FLOOR:
            return float(aligned_peak)
        return st_peak if (np.isfinite(st_peak) and st_peak > NORM_ZERO_FLOOR) else float('nan')

    if nmode == 'rms':
        if np.isfinite(aligned_peak) and aligned_peak > NORM_ZERO_FLOOR:
            return float(aligned_peak)
        if np.isfinite(csv_scale) and csv_scale > 0.0 and centered.size >= 4:
            st_rms = float(np.sqrt(np.nanmean(centered * centered)))
            if np.isfinite(st_rms) and st_rms > NORM_ZERO_FLOOR and np.isfinite(st_peak) and st_peak > 0.0:
                return float(csv_scale) * (st_peak / st_rms)
            return float(csv_scale)
        return st_peak if (np.isfinite(st_peak) and st_peak > NORM_ZERO_FLOOR) else float('nan')

    # Default ('window_amp', 'peak', or legacy metadata without normalize_mode):
    if np.isfinite(csv_scale) and csv_scale > 0.0:
        return float(csv_scale)
    if np.isfinite(aligned_peak) and aligned_peak > 0.0:
        return float(aligned_peak)
    return st_peak if (np.isfinite(st_peak) and st_peak > NORM_ZERO_FLOOR) else float('nan')


def _load_aligned_events_for_family(
    dir_path: str,
    fam_prefix: str,
    aligned_files: Optional[List[str]] = None,
) -> Tuple[Dict[Tuple[str, str, str, str], np.ndarray], Dict[Tuple[str, str, str, str], float], List[float], Dict[Tuple[str, str, str, str], float]]:
    ''' Load aligned event matrices ``(M, L)`` per SCNL, sampling rates, known UTC
    times, and median physical peak amplitudes from ``psysmon_redpy`` aligned files.

    Amplitude Integrity Rule
    ------------------------
    ``RedpyFamilyStackNode`` defaults to ``aligned_stream_apply_norm=False``, so
    aligned ``.pkl`` traces already carry true physical amplitudes even when
    ``tr.stats.redpy['scale_factor']`` records ``1.0`` (``normalize_mode='none'``)
    or an RMS value (``normalize_mode='rms'``). We therefore measure physical peak
    directly from ``arr`` whenever the trace is un-normalized, and convert RMS to
    peak via ``sf * peak / rms`` when ``normalize_mode == 'rms'``.
    '''
    if aligned_files is None:
        all_files = sorted(os.listdir(dir_path))
        aligned_files = [
            f for f in all_files
            if re.match(rf'^{re.escape(fam_prefix)}(?:_.+)?_aligned\.(pkl|mseed)$', f, re.IGNORECASE)
        ]
    # Prefer .pkl over .mseed if both exist for the same stem
    by_stem: Dict[str, str] = {}
    for f in sorted(aligned_files):
        stem = os.path.splitext(f)[0]
        if stem not in by_stem or f.lower().endswith('.pkl'):
            by_stem[stem] = f

    traces_by_scnl: Dict[Tuple[str, str, str, str], List[np.ndarray]] = {}
    sr_by_scnl: Dict[Tuple[str, str, str, str], float] = {}
    amps_by_scnl: Dict[Tuple[str, str, str, str], List[float]] = {}
    known_set = set()

    for f in by_stem.values():
        fpath = os.path.join(dir_path, f)
        try:
            st = obspy_read(fpath)
        except Exception as exc:
            logger.warning("Failed reading aligned stream %s: %s", fpath, exc)
            continue
        for tr in st:
            k = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
            arr = np.asarray(tr.data, dtype=np.float64)
            if arr.size < 4:
                continue
            traces_by_scnl.setdefault(k, []).append(arr)
            sr_by_scnl[k] = float(tr.stats.sampling_rate)

            centered = arr - np.nanmean(arr)
            direct_peak = float(np.nanmax(np.abs(centered)))
            redpy_meta = getattr(tr.stats, 'redpy', None)
            if isinstance(redpy_meta, dict):
                t_al = redpy_meta.get('aligned_time_utc') or redpy_meta.get('orig_time_utc')
                if t_al:
                    try:
                        known_set.add(round(float(UTCDateTime(str(t_al)).timestamp), 3))
                    except Exception:
                        pass
                norm_mode = str(redpy_meta.get('normalize_mode', '') or '').strip().lower()
                was_normed = redpy_meta.get('normalized', None)
                sf_raw = redpy_meta.get('scale_factor')
                try:
                    sf_val = float(sf_raw) if sf_raw is not None else float('nan')
                except (TypeError, ValueError):
                    sf_val = float('nan')

                # Case 1: Traces were NOT normalized in the aligned stream -> direct peak is exact
                if was_normed is False or norm_mode == 'none':
                    if np.isfinite(direct_peak) and direct_peak > NORM_ZERO_FLOOR:
                        amps_by_scnl.setdefault(k, []).append(direct_peak)
                # Case 2: Normalized by RMS -> convert RMS scale_factor back to physical peak
                elif norm_mode == 'rms' and np.isfinite(sf_val) and sf_val > 0.0:
                    arr_rms = float(np.sqrt(np.nanmean(centered * centered)))
                    if np.isfinite(arr_rms) and arr_rms > NORM_ZERO_FLOOR and np.isfinite(direct_peak):
                        amps_by_scnl.setdefault(k, []).append(sf_val * (direct_peak / arr_rms))
                    else:
                        amps_by_scnl.setdefault(k, []).append(sf_val)
                # Case 3: Normalized by window_amp / peak -> scale_factor is physical peak
                elif np.isfinite(sf_val) and sf_val > 0.0:
                    # Guard legacy un-normalized .pkl without 'normalized' key where sf==1.0
                    if was_normed is None and abs(sf_val - 1.0) < 1e-9 and np.isfinite(direct_peak) and direct_peak > 2.0:
                        amps_by_scnl.setdefault(k, []).append(direct_peak)
                    else:
                        amps_by_scnl.setdefault(k, []).append(sf_val)
                elif np.isfinite(direct_peak) and direct_peak > NORM_ZERO_FLOOR:
                    amps_by_scnl.setdefault(k, []).append(direct_peak)
            else:
                if np.isfinite(direct_peak) and direct_peak > NORM_ZERO_FLOOR:
                    amps_by_scnl.setdefault(k, []).append(direct_peak)

    mats: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    for k, arr_list in traces_by_scnl.items():
        min_len = min(a.size for a in arr_list)
        if min_len >= 4:
            mats[k] = np.vstack([a[:min_len] for a in arr_list])

    med_amps = {k: float(np.median(vs)) for k, vs in amps_by_scnl.items() if vs}
    return mats, sr_by_scnl, sorted(known_set), med_amps


def _load_redpy_stack_file(
    mseed_path: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> Optional[TemplateBankEntry]:
    ''' Load a ``psysmon_redpy`` stacked family (``.mseed`` + sibling ``.npz`` / ``_meta.csv``). '''
    dir_path = os.path.dirname(mseed_path)
    base = os.path.basename(mseed_path)
    m = re.match(r'^(fam(\d+))_stack\.mseed$', base, re.IGNORECASE)
    fam_prefix = m.group(1) if m else os.path.splitext(base)[0]
    fam_num = int(m.group(2)) if m else _extract_fam_num(fam_prefix)

    if not template_matches_filter(fam_prefix, fam_num, parsed_filter):
        return None

    st = obspy_read(mseed_path)
    npz_path = os.path.join(dir_path, f'{fam_prefix}_stack.npz')
    meta_csv_path = os.path.join(dir_path, f'{fam_prefix}_aligned_events_meta.csv')

    pre_sec = 0.0
    post_sec = 0.0
    fmin = 0.0
    fmax = 0.0
    norm_mode = ''
    norm_stack_out = False
    meta: Dict[str, Any] = {}

    if os.path.isfile(npz_path):
        with np.load(npz_path, allow_pickle=True) as z:
            if 'pre_sec' in z:
                pre_sec = float(z['pre_sec'])
            if 'post_sec' in z:
                post_sec = float(z['post_sec'])
            if 'fmin' in z:
                fmin = float(z['fmin'])
            if 'fmax' in z:
                fmax = float(z['fmax'])
            if 'normalize_mode' in z:
                nm = str(z['normalize_mode'].item() if z['normalize_mode'].ndim == 0 else z['normalize_mode'])
                norm_mode = nm.strip().lower()
                meta['normalize_mode'] = norm_mode
            if 'normalize_stack_output' in z:
                norm_stack_out = bool(z['normalize_stack_output'])
                meta['normalize_stack_output'] = norm_stack_out
            if 'align_mode' in z:
                am = str(z['align_mode'].item() if z['align_mode'].ndim == 0 else z['align_mode'])
                meta['align_mode'] = am
                if am.strip().lower() == 'per_channel':
                    msg = (
                        f"Template {fam_prefix} was stacked with align_mode='per_channel'; "
                        "relative inter-station moveout may be altered."
                    )
                    warnings_list.append(msg)
                    log.warning(msg)
            if 'stack_operator' in z:
                op = str(z['stack_operator'].item() if z['stack_operator'].ndim == 0 else z['stack_operator'])
                meta['stack_operator'] = op
                if op.strip().lower() == 'pws':
                    log.info(
                        "Template %s uses phase-weighted stack (pws); physical amplitudes "
                        "will be drawn from sibling _meta.csv / aligned streams when available.",
                        fam_prefix,
                    )

    known_times, csv_amps = _harvest_redpy_meta_csv(meta_csv_path)
    aligned_mats, _al_srs, al_known, al_amps = _load_aligned_events_for_family(dir_path, fam_prefix)
    if not known_times and al_known:
        known_times = al_known

    channels: List[TemplateChannel] = []
    for tr in st:
        k = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
        arr = np.asarray(tr.data, dtype=np.float64)
        ramp = _resolve_redpy_channel_ref_amp(
            stack_data=arr,
            csv_scale=csv_amps.get(k, float('nan')),
            aligned_peak=al_amps.get(k, float('nan')),
            normalize_mode=norm_mode,
            normalize_stack_output=norm_stack_out,
        )
        channels.append(TemplateChannel(
            network=k[0], station=k[1], location=k[2], channel=k[3],
            sampling_rate=float(tr.stats.sampling_rate),
            data=arr,
            moveout_sec=0.0,
            pre_sec=pre_sec,
            ref_amp=ramp,
        ))

    if not channels:
        return None
    if post_sec <= 0.0:
        post_sec = max(c.post_sec for c in channels)

    return TemplateBankEntry(
        template_id=fam_prefix,
        channels=channels,
        pre_sec=pre_sec,
        post_sec=post_sec,
        source_format='redpy_stack',
        source_path=mseed_path,
        family_num=fam_num,
        fmin=fmin,
        fmax=fmax,
        known_event_times_utc=known_times,
        aligned_events=aligned_mats if aligned_mats else None,
        metadata=meta,
    )


def _load_redpy_stack_npz_only(
    npz_path: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> Optional[TemplateBankEntry]:
    ''' Load a standalone ``psysmon_redpy`` ``famNNNNN_stack.npz`` archive. '''
    base = os.path.basename(npz_path)
    m = re.match(r'^(fam(\d+))_stack\.npz$', base, re.IGNORECASE)
    tid = m.group(1) if m else os.path.splitext(base)[0]
    fam_num = int(m.group(2)) if m else _extract_fam_num(tid)
    if not template_matches_filter(tid, fam_num, parsed_filter):
        return None

    dir_path = os.path.dirname(npz_path)
    meta_csv_path = os.path.join(dir_path, f'{tid}_aligned_events_meta.csv')
    known_times, csv_amps = _harvest_redpy_meta_csv(meta_csv_path)
    aligned_mats, _al_srs, al_known, al_amps = _load_aligned_events_for_family(dir_path, tid)
    if not known_times and al_known:
        known_times = al_known

    norm_mode = ''
    norm_stack_out = False
    with np.load(npz_path, allow_pickle=True) as z:
        pre_sec = float(z['pre_sec']) if 'pre_sec' in z else 0.0
        post_sec = float(z['post_sec']) if 'post_sec' in z else 0.0
        fmin = float(z['fmin']) if 'fmin' in z else 0.0
        fmax = float(z['fmax']) if 'fmax' in z else 0.0
        if 'normalize_mode' in z:
            nm = str(z['normalize_mode'].item() if z['normalize_mode'].ndim == 0 else z['normalize_mode'])
            norm_mode = nm.strip().lower()
        if 'normalize_stack_output' in z:
            norm_stack_out = bool(z['normalize_stack_output'])
        ch_strs = [str(x) for x in np.asarray(z['channels']).ravel()] if 'channels' in z else []
        srs = np.asarray(z['samprates'], dtype=np.float64).ravel() if 'samprates' in z else np.full(len(ch_strs), 100.0)
        stacks = z['stacks'] if 'stacks' in z else (z['stack'] if 'stack' in z else None)
        if stacks is None:
            return None
        stacks_arr = np.asarray(stacks, dtype=np.float64)
        if stacks_arr.ndim == 1:
            stacks_arr = stacks_arr[np.newaxis, :]

    channels: List[TemplateChannel] = []
    for i in range(stacks_arr.shape[0]):
        k = parse_scnl_string(ch_strs[i]) if i < len(ch_strs) else ('', f'CH{i}', '', 'HHZ')
        sr = float(srs[i]) if i < srs.size else float(srs[0])
        ramp = _resolve_redpy_channel_ref_amp(
            stack_data=stacks_arr[i],
            csv_scale=csv_amps.get(k, float('nan')),
            aligned_peak=al_amps.get(k, float('nan')),
            normalize_mode=norm_mode,
            normalize_stack_output=norm_stack_out,
        )
        channels.append(TemplateChannel(
            network=k[0], station=k[1], location=k[2], channel=k[3],
            sampling_rate=sr,
            data=stacks_arr[i],
            moveout_sec=0.0,
            pre_sec=pre_sec,
            ref_amp=ramp,
        ))
    if not channels:
        return None
    if post_sec <= 0.0:
        post_sec = max(c.post_sec for c in channels)

    return TemplateBankEntry(
        template_id=tid,
        channels=channels,
        pre_sec=pre_sec,
        post_sec=post_sec,
        source_format='redpy_stack',
        source_path=npz_path,
        family_num=fam_num,
        fmin=fmin,
        fmax=fmax,
        known_event_times_utc=known_times,
        aligned_events=aligned_mats if aligned_mats else None,
    )


def _load_redpy_aligned_family(
    dir_path: str,
    fam_prefix: str,
    aligned_files: List[str],
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> Optional[TemplateBankEntry]:
    ''' Load a ``psysmon_redpy`` aligned-event gather and compute a vectorized
    unit-norm linear stack for MFD alongside ``aligned_events`` for SVD subspace.
    '''
    fam_num = _extract_fam_num(fam_prefix)
    if not template_matches_filter(fam_prefix, fam_num, parsed_filter):
        return None

    mats, sr_by_scnl, al_known, al_amps = _load_aligned_events_for_family(
        dir_path, fam_prefix, aligned_files=aligned_files
    )
    if not mats:
        return None

    meta_csv_path = os.path.join(dir_path, f'{fam_prefix}_aligned_events_meta.csv')
    csv_known, csv_amps = _harvest_redpy_meta_csv(meta_csv_path)
    known_times = csv_known or al_known

    # Estimate pre_sec & normalize_mode from sibling stack npz if present
    pre_sec = 0.0
    norm_mode = ''
    npz_path = os.path.join(dir_path, f'{fam_prefix}_stack.npz')
    if os.path.isfile(npz_path):
        try:
            with np.load(npz_path, allow_pickle=True) as z:
                if 'pre_sec' in z:
                    pre_sec = float(z['pre_sec'])
                if 'normalize_mode' in z:
                    nm = str(z['normalize_mode'].item() if z['normalize_mode'].ndim == 0 else z['normalize_mode'])
                    norm_mode = nm.strip().lower()
        except Exception:
            pass

    channels: List[TemplateChannel] = []
    for k, mat in sorted(mats.items()):
        stack = _vectorized_unit_norm_stack(mat)
        if stack is None:
            continue
        # Prefer direct physical peaks measured from aligned stream (al_amps)
        # when normalize_mode is 'none' or 'rms'
        if norm_mode in ('none', 'rms') and k in al_amps:
            ramp = al_amps[k]
        else:
            ramp = al_amps.get(k, csv_amps.get(k, float('nan')))
        channels.append(TemplateChannel(
            network=k[0], station=k[1], location=k[2], channel=k[3],
            sampling_rate=sr_by_scnl[k],
            data=stack,
            moveout_sec=0.0,
            pre_sec=pre_sec,
            ref_amp=ramp,
        ))
    if not channels:
        return None

    return TemplateBankEntry(
        template_id=fam_prefix,
        channels=channels,
        pre_sec=pre_sec,
        post_sec=max(c.post_sec for c in channels),
        source_format='redpy_aligned',
        source_path=os.path.join(dir_path, aligned_files[0]),
        family_num=fam_num,
        known_event_times_utc=known_times,
        aligned_events=mats,
    )


# ---------------------------------------------------------------------------
# Format 4: Direct Read-Only PyTables REDPy HDF5 (ZERO redpy Imports!)
# ---------------------------------------------------------------------------

def _decode_attr_list(raw: Any) -> List[str]:
    if isinstance(raw, (bytes, np.bytes_)):
        raw = raw.decode('utf-8', errors='replace')
    if isinstance(raw, str):
        return [s.strip() for s in raw.split(',') if s.strip()]
    if isinstance(raw, (list, tuple, np.ndarray)):
        out = []
        for x in raw:
            if isinstance(x, (bytes, np.bytes_)):
                out.append(x.decode('utf-8', errors='replace').strip())
            else:
                out.append(str(x).strip())
        return out
    return [str(raw).strip()]


def _load_redpy_h5_direct(
    h5_path: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> List[TemplateBankEntry]:
    ''' Read REDPy HDF5 families & waveforms directly via read-only PyTables.

    Avoids importing ``redpy`` (whose ``redpy/outputs/image.py`` calls
    ``matplotlib.use('agg')`` and breaks TraceDisplay's wxPython WXAgg backend).
    '''
    import tables

    entries: List[TemplateBankEntry] = []
    with tables.open_file(h5_path, mode='r') as h5:
        target_group = None
        for grp in h5.list_nodes('/', classname='Group'):
            if 'repeaters' in grp and 'families' in grp:
                target_group = grp
                break
        if target_group is None:
            warnings_list.append(f"No REDPy repeaters/families tables found in {h5_path}")
            return entries

        rtable = target_group.repeaters
        ftable = target_group.families
        n_rep = len(rtable)
        n_fam = len(ftable)
        if n_rep == 0 or n_fam == 0:
            return entries

        sr = float(getattr(rtable.attrs, 'samprate', 100.0))
        winlen = int(getattr(rtable.attrs, 'winlen', 1024))
        fmin = float(getattr(rtable.attrs, 'fmin', 0.0))
        fmax = float(getattr(rtable.attrs, 'fmax', 0.0))

        # rtable.attrs.scnl = [station_list, channel_list, network_list, location_list]
        scnl_attr = getattr(rtable.attrs, 'scnl', None)
        if scnl_attr is None or len(scnl_attr) < 4:
            warnings_list.append(f"REDPy HDF5 {h5_path} missing rtable.attrs.scnl metadata.")
            return entries
        sta_list = _decode_attr_list(scnl_attr[0])
        cha_list = _decode_attr_list(scnl_attr[1])
        net_list = _decode_attr_list(scnl_attr[2])
        loc_list = _decode_attr_list(scnl_attr[3])
        nsta = len(sta_list)
        if nsta == 0:
            return entries

        # Broadcast single network/location values if stored as scalar list
        if len(net_list) == 1 and nsta > 1:
            net_list = net_list * nsta
        if len(loc_list) == 1 and nsta > 1:
            loc_list = loc_list * nsta

        scnl_keys = [
            scnl_key(net_list[i], sta_list[i], loc_list[i], cha_list[i])
            for i in range(nsta)
        ]

        # Read lightweight columns once
        start_times = rtable.col('startTime')
        win_starts = rtable.col('windowStart')
        win_amps = rtable.col('windowAmp')

        for fnum in range(n_fam):
            tid = f'fam{fnum:05d}'
            if not template_matches_filter(tid, fnum, parsed_filter):
                continue
            frow = ftable[fnum]
            raw_members = frow['members']
            if isinstance(raw_members, (bytes, np.bytes_)):
                raw_members = raw_members.decode('utf-8', errors='replace')
            member_indices = [int(tok) for tok in str(raw_members).strip().split() if tok.isdigit()]
            if not member_indices:
                continue

            # Extract correlation windows [wstart : wstart + winlen] per station
            aligned_by_ch: Dict[Tuple[str, str, str, str], List[np.ndarray]] = {k: [] for k in scnl_keys}
            amps_by_ch: Dict[Tuple[str, str, str, str], List[float]] = {k: [] for k in scnl_keys}
            known_times: List[float] = []

            for r_idx in member_indices:
                if r_idx < 0 or r_idx >= n_rep:
                    continue
                wf_flat = np.asarray(rtable[r_idx]['waveform'], dtype=np.float64)
                if wf_flat.size < nsta * 4:
                    continue
                wshape = wf_flat.size // nsta
                wf_2d = wf_flat[: nsta * wshape].reshape(nsta, wshape)
                wstart = int(win_starts[r_idx])
                wstart = max(0, min(max(0, wshape - winlen), wstart))
                wend = min(wshape, wstart + winlen)
                seg_len = wend - wstart
                if seg_len < 4:
                    continue

                # Parse known event time at correlation window start
                st_raw = start_times[r_idx]
                if isinstance(st_raw, (bytes, np.bytes_)):
                    st_raw = st_raw.decode('utf-8', errors='replace')
                try:
                    t_ev = UTCDateTime(str(st_raw).strip()).timestamp + float(wstart) / sr
                    known_times.append(float(t_ev))
                except Exception:
                    pass

                for i, k in enumerate(scnl_keys):
                    seg = wf_2d[i, wstart:wend]
                    if seg.size < winlen:
                        pad = np.zeros(winlen, dtype=np.float64)
                        pad[: seg.size] = seg
                        seg = pad
                    aligned_by_ch[k].append(seg)
                    if win_amps.ndim == 2 and i < win_amps.shape[1]:
                        av = float(win_amps[r_idx, i])
                        if np.isfinite(av) and av > 0.0:
                            amps_by_ch[k].append(av)

            channels: List[TemplateChannel] = []
            aligned_mats: Dict[Tuple[str, str, str, str], np.ndarray] = {}
            for k in scnl_keys:
                segs = aligned_by_ch[k]
                if not segs:
                    continue
                mat = np.vstack(segs)
                aligned_mats[k] = mat
                # Vectorized unit-norm average stack (robust against large magnitude spread)
                stack = _vectorized_unit_norm_stack(mat)
                if stack is None:
                    continue
                med_amp = float(np.median(amps_by_ch[k])) if amps_by_ch[k] else float('nan')
                channels.append(TemplateChannel(
                    network=k[0], station=k[1], location=k[2], channel=k[3],
                    sampling_rate=sr,
                    data=stack,
                    moveout_sec=0.0,
                    pre_sec=0.0,
                    ref_amp=med_amp,
                ))

            if channels:
                entries.append(TemplateBankEntry(
                    template_id=tid,
                    channels=channels,
                    pre_sec=0.0,
                    post_sec=float(winlen) / sr,
                    source_format='redpy_h5',
                    source_path=h5_path,
                    family_num=fnum,
                    fmin=fmin,
                    fmax=fmax,
                    known_event_times_utc=sorted(known_times),
                    aligned_events=aligned_mats,
                    metadata={'n_members': len(member_indices), 'core_row': int(frow['core'])},
                ))
    return entries


# ---------------------------------------------------------------------------
# Format 5: Generic Custom ObsPy Stream (.mseed / .sac / .pkl)
# ---------------------------------------------------------------------------

def _load_generic_stream_file(
    file_path: str,
    parsed_filter: Optional[Dict[str, Any]],
    warnings_list: List[str],
    log: logging.Logger,
) -> Optional[TemplateBankEntry]:
    tid = os.path.splitext(os.path.basename(file_path))[0]
    fam_num = _extract_fam_num(tid)
    if not template_matches_filter(tid, fam_num, parsed_filter):
        return None

    try:
        st = obspy_read(file_path)
    except Exception as exc:
        warnings_list.append(f"Failed reading template stream {file_path}: {exc}")
        return None
    if len(st) == 0:
        return None

    min_t0 = min(UTCDateTime(tr.stats.starttime) for tr in st)
    channels: List[TemplateChannel] = []
    for tr in st:
        k = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
        mv = float(UTCDateTime(tr.stats.starttime) - min_t0)
        channels.append(TemplateChannel(
            network=k[0], station=k[1], location=k[2], channel=k[3],
            sampling_rate=float(tr.stats.sampling_rate),
            data=np.asarray(tr.data, dtype=np.float64),
            moveout_sec=mv,
            pre_sec=0.0,
        ))
    if not channels:
        return None

    # Only treat real historical timestamps (> 2001-01-01) as known event times
    known = [float(min_t0.timestamp)] if min_t0.timestamp > 978307200.0 else []
    return TemplateBankEntry(
        template_id=tid,
        channels=channels,
        pre_sec=0.0,
        post_sec=max(c.duration_sec for c in channels),
        source_format='generic_stream',
        source_path=file_path,
        family_num=fam_num,
        known_event_times_utc=known,
    )


def _extract_fam_num(template_id: str) -> Optional[int]:
    m = re.match(r'^fam_?(\d+)$', str(template_id or '').strip(), flags=re.IGNORECASE)
    return int(m.group(1)) if m else None
