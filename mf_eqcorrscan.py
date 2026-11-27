# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Lazy-imported live EQcorrscan (PR #615 / v0.5.2) benchmark adapter for
psysmon_matchfilter.

CRITICAL ISOLATION RULE:
  ``eqcorrscan`` is NEVER imported at module import time; all imports occur
  strictly inside ``scan_mfd_eqcorrscan`` / ``scan_subspace_eqcorrscan`` so
  pSysmon startup and TraceDisplay remain lightweight and completely isolated.

Key Parity & Safety Guards:
  - Auto-harmonizes heterogeneous sampling rates (e.g. 100 Hz + 200 Hz) onto
    min(sr) on a working copy because EQcorrscan raises MatchFilterError on
    mixed-rate streams.
  - Recovers exact event onset time accounting for moveout minimum offset:
        t_onset = detect_time - min_c(moveout_c - pre_sec_c)
  - Normalizes MFD ``detect_val`` (cccsum) by ``no_chans`` -> mean CC in [-1, 1],
    and applies post-filtering for ``mad_and_floor``.
  - Auto-subchunks continuous streams > ``eqcorrscan_subspace_chunk_sec``
    (default 3600 s) in subspace mode to prevent upstream ``_do_ffts`` from
    allocating ~7 GB RAM on 24h multiplexed streams.
'''

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from .mf_core import (
    TemplateScanResult,
    deduplicate_detections_per_template,
    estimate_relative_amplitude_and_dml,
    extract_detections_from_score,
)
from .mf_subspace import SubspaceBasis, build_subspace_basis
from .mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
from .mf_utils import (
    match_template_channels_to_stream,
    prepare_continuous_trace,
)

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')


def _prune_empty_parties_dir(remove_root: bool = True) -> None:
    ''' Prune empty ./.parties/<year>/<julday> directories left behind by
    upstream EQcorrscan Tribe._detect_serial when save_progress=False.
    Never removes any directory containing files.
    '''
    root = os.path.join(os.getcwd(), '.parties')
    if not os.path.isdir(root):
        return
    try:
        for dirpath, _dirnames, _filenames in os.walk(root, topdown=False):
            if dirpath == root and not remove_root:
                continue
            try:
                if not os.listdir(dirpath):
                    os.rmdir(dirpath)
            except OSError:
                pass
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Internal Harmonization Helpers
# ---------------------------------------------------------------------------

def _harmonize_stream_and_template(
    entry: TemplateBankEntry,
    matched_pairs: Sequence[Tuple[TemplateChannel, Trace]],
    pre_filter_mode: str,
    fmin: float,
    fmax: float,
    use_1bit: bool,
    log: logging.Logger,
) -> Tuple[float, Stream, List[Tuple[TemplateChannel, Trace]], Dict[int, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]], UTCDateTime, UTCDateTime]:
    ''' Prepare a uniform-sampling-rate working copy of matched continuous traces
    and templates on a common [t_start, t_end] window for EQcorrscan.
    '''
    srs = sorted({round(float(tch.sampling_rate), 4) for tch, _ in matched_pairs})
    cont_srs = sorted({round(float(tr.stats.sampling_rate), 4) for _, tr in matched_pairs})
    all_srs = sorted(set(srs) | set(cont_srs))
    target_sr = float(min(all_srs))

    if len(all_srs) > 1:
        log.warning(
            "EQcorrscan backend: Heterogeneous sampling rates %s detected for template %s; "
            "auto-harmonizing working copy to %.2f Hz.",
            all_srs, entry.template_id, target_sr,
        )

    efmin, efmax = float(fmin or 0.0), float(fmax or 0.0)
    if str(pre_filter_mode or 'none').strip().lower() == 'template_band':
        if entry.fmin > 0.0 and entry.fmax > entry.fmin:
            efmin, efmax = float(entry.fmin), float(entry.fmax)

    # Prepare continuous traces at target_sr
    raw_amp_cache: Dict[int, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]] = {}
    prepared_cont: List[Tuple[TemplateChannel, Trace, Trace]] = []
    for tch, orig_tr in matched_pairs:
        raw_data, raw_valid, raw_t0, raw_sr = prepare_continuous_trace(
            orig_tr, target_sr=target_sr,
            pre_filter_mode=pre_filter_mode, fmin=efmin, fmax=efmax,
            use_1bit=False,
        )
        raw_amp_cache[id(orig_tr)] = (raw_data, raw_valid, raw_t0, raw_sr)
        if use_1bit:
            work_data = np.where(raw_valid, np.sign(raw_data), 0.0)
        else:
            work_data = np.where(raw_valid, raw_data, 0.0)

        wtr = Trace(data=work_data.astype(np.float32, copy=True))
        wtr.stats.network = tch.network or orig_tr.stats.network
        wtr.stats.station = tch.station
        wtr.stats.location = tch.location
        wtr.stats.channel = tch.channel
        wtr.stats.sampling_rate = target_sr
        wtr.stats.starttime = raw_t0

        # Harmonize template channel to target_sr if needed
        if abs(tch.sampling_rate - target_sr) > 1e-3:
            t_tmp = Trace(data=tch.data.astype(np.float64, copy=True))
            t_tmp.stats.sampling_rate = tch.sampling_rate
            t_tmp.interpolate(sampling_rate=target_sr, method='lanczos', a=12)
            harm_tch = TemplateChannel(
                network=tch.network,
                station=tch.station,
                location=tch.location,
                channel=tch.channel,
                sampling_rate=target_sr,
                data=np.asarray(t_tmp.data, dtype=np.float64),
                moveout_sec=tch.moveout_sec,
                pre_sec=tch.pre_sec,
                ref_amp=tch.ref_amp,
            )
        else:
            harm_tch = tch

        prepared_cont.append((harm_tch, orig_tr, wtr))

    # Align continuous traces onto common overlap [t_start, t_end]
    t_start = max(UTCDateTime(wtr.stats.starttime) for _, _, wtr in prepared_cont)
    t_end = min(UTCDateTime(wtr.stats.endtime) for _, _, wtr in prepared_cont)
    st_work = Stream()
    harm_pairs: List[Tuple[TemplateChannel, Trace]] = []
    if t_end > t_start:
        n_common = int(round(float(t_end - t_start) * target_sr)) + 1
        for harm_tch, orig_tr, wtr in prepared_cont:
            wtr.trim(starttime=t_start, endtime=t_end, pad=True, fill_value=0.0, nearest_sample=True)
            if wtr.stats.npts > n_common:
                wtr.data = wtr.data[:n_common]
            elif wtr.stats.npts < n_common:
                pad = np.zeros(n_common, dtype=np.float32)
                pad[: wtr.stats.npts] = wtr.data
                wtr.data = pad
            wtr.stats.starttime = t_start
            st_work.append(wtr)
            harm_pairs.append((harm_tch, orig_tr))

    return target_sr, st_work, harm_pairs, raw_amp_cache, t_start, t_end


# ---------------------------------------------------------------------------
# Live EQcorrscan MFD Backend
# ---------------------------------------------------------------------------

def scan_mfd_eqcorrscan(
    stream: Stream,
    template_bank: TemplateBank,
    threshold_mode: str = 'mad_and_floor',
    mad_multiplier: float = 8.0,
    min_score_floor: float = 0.35,
    min_chans_active: int = 2,
    trig_int_sec: float = 5.0,
    known_event_tol_sec: float = 2.0,
    ignore_network_location: bool = False,
    pre_filter_mode: str = 'none',
    fmin: float = 0.0,
    fmax: float = 0.0,
    use_1bit: bool = False,
    ownership_limits: Optional[Tuple[UTCDateTime, UTCDateTime]] = None,
    cores: int = 1,
    log: Optional[logging.Logger] = None,
) -> Dict[str, TemplateScanResult]:
    ''' Run live EQcorrscan matched_filter backend for parity benchmarking. '''
    _log = log or logger
    try:
        from eqcorrscan.core.match_filter import match_filter as eqc_match_filter
    except ImportError as exc:
        raise RuntimeError(
            "EQcorrscan backend requested, but 'eqcorrscan' is not installed in the active environment."
        ) from exc

    results: Dict[str, TemplateScanResult] = {}
    if stream is None or len(stream) == 0 or len(template_bank) == 0:
        return results

    mode = str(threshold_mode or 'mad_and_floor').strip().lower()
    own_start = ownership_limits[0].timestamp if ownership_limits is not None else None
    own_end = ownership_limits[1].timestamp if ownership_limits is not None else None

    for entry in template_bank.entries:
        matched = match_template_channels_to_stream(
            entry.channels, stream,
            ignore_network_location=ignore_network_location,
            log=_log,
        )
        eff_min_ch = max(1, min(int(min_chans_active), len(entry.channels)))
        if len(matched) < eff_min_ch:
            continue

        target_sr, st_work, harm_pairs, raw_amp_cache, t_start, t_end = _harmonize_stream_and_template(
            entry, matched, pre_filter_mode, fmin, fmax, use_1bit, _log
        )
        if len(st_work) < eff_min_ch or t_end <= t_start:
            continue

        # Build EQcorrscan template Stream encoding exact relative moveout offsets
        ref_epoch = UTCDateTime(2000, 1, 1)
        tpl_stream = Stream()
        offsets = []
        for harm_tch, _ in harm_pairs:
            off = float(harm_tch.moveout_sec - harm_tch.pre_sec)
            offsets.append(off)
            ttr = Trace(data=harm_tch.unit_norm_data.astype(np.float32, copy=True))
            ttr.stats.network = harm_tch.network
            ttr.stats.station = harm_tch.station
            ttr.stats.location = harm_tch.location
            ttr.stats.channel = harm_tch.channel
            ttr.stats.sampling_rate = target_sr
            ttr.stats.starttime = ref_epoch + off
            tpl_stream.append(ttr)

        # EQcorrscan sets d.detect_time to start of earliest template trace:
        # t_earliest = t_onset + min_offset  =>  t_onset = d.detect_time - min_offset
        min_offset = float(min(offsets))
        n_ch = len(tpl_stream)

        if mode == 'fixed':
            eqc_thr_type = 'absolute'
            eqc_thr = float(min_score_floor) * float(n_ch)
        else:
            eqc_thr_type = 'MAD'
            eqc_thr = float(mad_multiplier)

        parties_existed = os.path.isdir(os.path.join(os.getcwd(), '.parties'))
        try:
            eqc_dets = eqc_match_filter(
                template_names=[entry.template_id],
                template_list=[tpl_stream],
                st=st_work.copy(),
                threshold=eqc_thr,
                threshold_type=eqc_thr_type,
                trig_int=float(trig_int_sec),
                plot=False,
                cores=max(1, int(cores)),
                xcorr_func='fftw',
                concurrency='concurrent',
            )
        finally:
            _prune_empty_parties_dir(remove_root=not parties_existed)

        known_arr = np.asarray(entry.known_event_times_utc, dtype=np.float64)
        out_dets: List[Dict[str, Any]] = []
        eff_thr_used = float(min_score_floor) if mode == 'fixed' else float('nan')

        for d in eqc_dets:
            no_ch = max(1, int(getattr(d, 'no_chans', n_ch)))
            mean_cc = float(d.detect_val) / float(no_ch)
            thr_cc = float(d.threshold) / float(no_ch) if np.isfinite(getattr(d, 'threshold', np.nan)) else float('nan')
            if mode == 'mad_and_floor':
                eff_thr_used = max(thr_cc, float(min_score_floor)) if np.isfinite(thr_cc) else float(min_score_floor)
                if mean_cc < float(min_score_floor):
                    continue
            elif mode == 'mad':
                eff_thr_used = thr_cc

            t_det = UTCDateTime(d.detect_time) - min_offset
            if own_start is not None and own_end is not None:
                if not (own_start <= t_det.timestamp < own_end):
                    continue

            rel_amp, dml = estimate_relative_amplitude_and_dml(t_det, harm_pairs, raw_amp_cache)
            is_known = False
            if known_arr.size > 0:
                is_known = bool(np.min(np.abs(known_arr - t_det.timestamp)) <= float(known_event_tol_sec))

            mad_ratio = float('nan')
            if mode != 'fixed' and np.isfinite(thr_cc) and thr_cc > 0.0:
                mad_ratio = float(mad_multiplier) * (mean_cc / thr_cc)

            out_dets.append({
                'detection_time_utc': t_det.isoformat(),
                'detection_timestamp': float(t_det.timestamp),
                'template_id': entry.template_id,
                'detection_mode': 'mfd',
                'backend': 'eqcorrscan',
                'score': mean_cc,
                'mad_ratio': mad_ratio,
                'threshold_used': eff_thr_used,
                'n_chans_active': no_ch,
                'n_chans_template': len(entry.channels),
                'rel_amp_ratio': rel_amp,
                'delta_ml': dml,
                'is_known_event': is_known,
                'is_best_template': True,
                'best_template_id': entry.template_id,
                'sub_sample_shift_s': 0.0,
                'per_channel_scores': '',
            })

        out_dets = deduplicate_detections_per_template(out_dets, trig_int_sec=trig_int_sec)
        results[entry.template_id] = TemplateScanResult(
            template_id=entry.template_id,
            detection_mode='mfd',
            backend='eqcorrscan',
            grid_starttime=t_start,
            grid_sr=target_sr,
            network_score=np.zeros(0, dtype=np.float64),
            n_chans_active=np.zeros(0, dtype=np.int32),
            per_channel_scores={},
            median_score=float('nan'),
            mad_score=float('nan'),
            threshold_used=eff_thr_used,
            detections=out_dets,
            n_chans_matched=n_ch,
            n_chans_template=len(entry.channels),
            subspace_dim=1,
            energy_captured=1.0,
        )

    return results


# ---------------------------------------------------------------------------
# Live EQcorrscan SVD Subspace Backend (Auto-Subchunked for Bounded RAM)
# ---------------------------------------------------------------------------

def scan_subspace_eqcorrscan(
    stream: Stream,
    template_bank: TemplateBank,
    subspace_energy_threshold: float = 0.90,
    subspace_max_dim: int = 5,
    threshold_mode: str = 'mad_and_floor',
    mad_multiplier: float = 8.0,
    min_score_floor: float = 0.35,
    min_chans_active: int = 2,
    trig_int_sec: float = 5.0,
    known_event_tol_sec: float = 2.0,
    ignore_network_location: bool = False,
    pre_filter_mode: str = 'none',
    fmin: float = 0.0,
    fmax: float = 0.0,
    use_1bit: bool = False,
    eqcorrscan_subspace_chunk_sec: float = 3600.0,
    ownership_limits: Optional[Tuple[UTCDateTime, UTCDateTime]] = None,
    basis_cache: Optional[Dict[str, SubspaceBasis]] = None,
    log: Optional[logging.Logger] = None,
) -> Dict[str, TemplateScanResult]:
    ''' Run live EQcorrscan subspace.Detector(multiplex=True) with automatic
    sub-chunking (default 3600 s) to avoid multi-GB full-day FFT allocations.

    Uses EQcorrscan's own ``Detector``, ``multi()``, ``_do_ffts()``, and
    ``_det_stat_freq()`` so both ``fixed`` and ``mad`` / ``mad_and_floor``
    thresholding run on the exact upstream EQcorrscan detection statistic.
    '''
    _log = log or logger
    try:
        from eqcorrscan.core.subspace import (
            Detector as EqcSubspaceDetector,
            _det_stat_freq,
            _do_ffts,
            multi as eqc_multi,
        )
    except ImportError as exc:
        raise RuntimeError(
            "EQcorrscan backend requested, but 'eqcorrscan' is not installed in the active environment."
        ) from exc

    results: Dict[str, TemplateScanResult] = {}
    if stream is None or len(stream) == 0 or len(template_bank) == 0:
        return results

    chunk_sec = max(60.0, float(eqcorrscan_subspace_chunk_sec or 3600.0))

    for entry in template_bank.entries:
        matched = match_template_channels_to_stream(
            entry.channels, stream,
            ignore_network_location=ignore_network_location,
            log=_log,
        )
        eff_min_ch = max(1, min(int(min_chans_active), len(entry.channels)))
        if len(matched) < eff_min_ch:
            continue

        target_sr, st_work, harm_pairs, raw_amp_cache, t_start, t_end = _harmonize_stream_and_template(
            entry, matched, pre_filter_mode, fmin, fmax, use_1bit, _log
        )
        if len(st_work) < eff_min_ch or t_end <= t_start:
            continue

        # Ensure unique (station, channel) keys as required by EQcorrscan subspace
        dedup_pairs: List[Tuple[TemplateChannel, Trace, Trace]] = []
        seen_sc = set()
        for (harm_tch, orig_tr), wtr in zip(harm_pairs, st_work):
            sc = (harm_tch.station, harm_tch.channel)
            if sc in seen_sc:
                _log.warning("EQcorrscan subspace: skipping duplicate (station, channel) %s.", sc)
                continue
            seen_sc.add(sc)
            dedup_pairs.append((harm_tch, orig_tr, wtr))

        if len(dedup_pairs) < eff_min_ch:
            continue

        # Sort by (station, channel) to match EQcorrscan's canonical stachans ordering
        dedup_pairs.sort(key=lambda item: (item[0].station, item[0].channel))
        ordered_tchs = [p[0] for p in dedup_pairs]
        ordered_orig = [(p[0], p[1]) for p in dedup_pairs]
        ordered_wtrs = [p[2] for p in dedup_pairs]
        Nc = len(ordered_tchs)

        # Equalize template channel sample count L_tpl (required by EQcorrscan multiplex)
        L_tpl = min(tch.npts for tch in ordered_tchs)
        if L_tpl < 4:
            continue

        # Build joint-network basis using exact Harris (2006) SVD (matches EQcorrscan multiplex=True)
        # Also trim aligned_events to L_tpl if needed
        basis = build_subspace_basis(
            entry=entry,
            aggregation='joint_network',
            energy_threshold=subspace_energy_threshold,
            max_dim=subspace_max_dim,
            channels_subset=ordered_tchs,
            log=_log,
        )
        if basis_cache is not None:
            basis_cache[entry.template_id] = basis
        k_dim = basis.dimension
        if k_dim <= 0:
            continue

        # Interleave basis vectors in EQcorrscan multiplex layout: shape (Nc * L_tpl, k_dim)
        u_mp_cols = []
        for m_idx in range(k_dim):
            ch_stream = Stream()
            for tch in ordered_tchs:
                vec = basis.basis_by_ch[tch.scnl][m_idx, :L_tpl]
                tr_u = Trace(data=vec.astype(np.float64, copy=True))
                tr_u.stats.station = tch.station
                tr_u.stats.channel = tch.channel
                tr_u.stats.sampling_rate = target_sr
                ch_stream.append(tr_u)
            mp_col = eqc_multi(ch_stream)
            nv = float(np.linalg.norm(mp_col))
            if nv > 1e-12:
                mp_col = mp_col / nv
            u_mp_cols.append(mp_col)
        u_mp = np.column_stack(u_mp_cols)  # shape (Nc * L_tpl, k_dim)

        # Populate official EQcorrscan subspace.Detector
        detector = EqcSubspaceDetector(
            name=entry.template_id,
            sampling_rate=target_sr,
            multiplex=True,
            stachans=[(tch.station, tch.channel) for tch in ordered_tchs],
            lowcut=None,
            highcut=None,
            filt_order=4,
            dimension=k_dim,
            data=[u_mp],
            u=[u_mp],
            sigma=[basis.singular_values],
        )

        # Pre-shift each continuous trace by -moveout_sec so channels align at common onset
        # (shift index = round((moveout_sec - pre_sec) * sr) relative to min_offset)
        offsets = [float(tch.moveout_sec - tch.pre_sec) for tch in ordered_tchs]
        min_offset = float(min(offsets))
        n_total = min(wtr.stats.npts for wtr in ordered_wtrs)
        shifted_arrays: List[np.ndarray] = []
        max_shift_samp = 0
        for tch, wtr, off in zip(ordered_tchs, ordered_wtrs, offsets):
            shift_s = int(round((off - min_offset) * target_sr))
            max_shift_samp = max(max_shift_samp, shift_s)
            arr = np.asarray(wtr.data[:n_total], dtype=np.float64)
            arr = arr - np.mean(arr)
            if shift_s > 0:
                if shift_s >= n_total:
                    shifted = np.zeros(n_total, dtype=np.float64)
                else:
                    shifted = np.zeros(n_total, dtype=np.float64)
                    shifted[: n_total - shift_s] = arr[shift_s:]
            else:
                shifted = arr
            shifted_arrays.append(shifted)

        n_eff = n_total - max_shift_samp
        if n_eff < L_tpl:
            continue

        # Sub-chunk evaluation via EQcorrscan's _do_ffts + _det_stat_freq
        n_out_total = n_eff - L_tpl + 1
        full_stat = np.full(n_out_total, np.nan, dtype=np.float64)
        chunk_samp = max(L_tpl * 4, int(round(chunk_sec * target_sr)))

        if n_eff > chunk_samp:
            _log.info(
                "EQcorrscan subspace: sub-chunking %.1f s stream into %.0f s chunks for %s.",
                float(n_eff) / target_sr, chunk_sec, entry.template_id,
            )

        pos = 0
        while pos < n_out_total:
            out_count = min(chunk_samp - L_tpl + 1, n_out_total - pos)
            seg_end = pos + out_count + L_tpl - 1
            chunk_st = Stream()
            for tch, s_arr in zip(ordered_tchs, shifted_arrays):
                ctr = Trace(data=s_arr[pos:seg_end].copy())
                ctr.stats.station = tch.station
                ctr.stats.channel = tch.channel
                ctr.stats.sampling_rate = target_sr
                ctr.stats.starttime = t_start + float(pos) / target_sr
                chunk_st.append(ctr)

            mp_data = eqc_multi(chunk_st)
            mp_tr = Trace(data=mp_data)
            mp_tr.stats.station = 'Multi'
            mp_tr.stats.sampling_rate = target_sr
            mp_tr.stats.starttime = t_start + float(pos) / target_sr
            mp_stream = [Stream([mp_tr])]

            fft_vars = _do_ffts(detector, mp_stream, Nc)
            stat_chunk = _det_stat_freq(
                fft_vars[0][0], fft_vars[1][0], fft_vars[2][0],
                fft_vars[3], Nc, fft_vars[4], fft_vars[5],
            )
            valid_len = min(out_count, stat_chunk.size)
            full_stat[pos : pos + valid_len] = np.clip(stat_chunk[:valid_len], 0.0, 1.0)
            pos += out_count

        # Index 0 of full_stat corresponds to onset time t_start - min_offset
        onset_grid_t0 = t_start - min_offset
        n_active_arr = np.where(np.isfinite(full_stat), Nc, 0).astype(np.int32)

        med, mad, thr, dets = extract_detections_from_score(
            entry=entry,
            detection_mode='subspace',
            backend='eqcorrscan',
            grid_t0=onset_grid_t0,
            grid_sr=target_sr,
            score=full_stat,
            n_active=n_active_arr,
            per_ch_grid={},
            matched_pairs=ordered_orig,
            raw_trace_cache=raw_amp_cache,
            threshold_mode=threshold_mode,
            mad_multiplier=mad_multiplier,
            min_score_floor=min_score_floor,
            trig_int_sec=trig_int_sec,
            known_event_tol_sec=known_event_tol_sec,
            ownership_limits=ownership_limits,
        )

        results[entry.template_id] = TemplateScanResult(
            template_id=entry.template_id,
            detection_mode='subspace',
            backend='eqcorrscan',
            grid_starttime=onset_grid_t0,
            grid_sr=target_sr,
            network_score=full_stat,
            n_chans_active=n_active_arr,
            per_channel_scores={},
            median_score=med,
            mad_score=mad,
            threshold_used=thr,
            detections=dets,
            n_chans_matched=Nc,
            n_chans_template=len(entry.channels),
            subspace_dim=k_dim,
            energy_captured=basis.energy_captured,
        )

    return results
