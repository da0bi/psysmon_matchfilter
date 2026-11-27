# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Vectorized overlap-save FFT Matched-Filter Detection (MFD) engine for
psysmon_matchfilter.

Highlights:
  - Overlap-save FFT correlation with exact float64 prefix-sum sliding variances
  - Automatic fft_len expansion when template length L > fft_len // 2
  - Exact gap/zero-variance NaN masking and partial-outage (min_chans_active) handling
  - Moveout-aware network stacking supporting heterogeneous sampling rates
  - MAD + absolute floor thresholding with dead-window (MAD < 1e-6) protection
  - Parabolic 3-point sub-sample peak lag refinement (±0.5 sample)
  - Physical relative amplitude ratio & local delta-ML estimation
  - Global cross-window deduplication and cross-template best-template attribution
'''

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import find_peaks

from .mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
from .mf_utils import (
    match_template_channels_to_stream,
    prepare_continuous_trace,
    zero_mean_unit_norm,
)

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TemplateScanResult:
    ''' Full continuous score curve and extracted detections for one template. '''
    template_id: str
    detection_mode: str
    backend: str
    grid_starttime: UTCDateTime
    grid_sr: float
    network_score: np.ndarray                      # shape (N_grid,), float64, NaN where invalid
    n_chans_active: np.ndarray                     # shape (N_grid,), int32
    per_channel_scores: Dict[Tuple[str, str, str, str], np.ndarray] = field(default_factory=dict)
    median_score: float = float('nan')
    mad_score: float = float('nan')
    threshold_used: float = float('nan')
    detections: List[Dict[str, Any]] = field(default_factory=list)
    n_chans_matched: int = 0
    n_chans_template: int = 0
    subspace_dim: int = 1
    energy_captured: float = 1.0


# ---------------------------------------------------------------------------
# Overlap-Save FFT Sliding Inner Product, Variance & NCC
# ---------------------------------------------------------------------------

def overlap_save_dot_and_var_batch(
    x: np.ndarray,
    valid_mask: np.ndarray,
    vectors_2d: np.ndarray,
    fft_len: int = 8192,
    workers: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ''' Compute exact sliding inner products <v_k, x_w - mean(x_w)> and window
    variances ||x_w - mean(x_w)||^2 for K zero-mean vectors of length L over 1D
    trace x of length N using overlap-save FFT.

    Returns:
      dots      : ndarray (K, M), float64  (M = max(0, N - L + 1))
      var_sum   : ndarray (M,), float64    sum((x_w - mean(x_w))^2)
      valid_out : ndarray (M,), bool       True where all L samples valid & var > 0
    '''
    x64 = np.asarray(x, dtype=np.float64)
    vmask = np.asarray(valid_mask, dtype=bool)
    vecs = np.asarray(vectors_2d, dtype=np.float64)
    if vecs.ndim == 1:
        vecs = vecs[np.newaxis, :]

    K, L = vecs.shape
    N = int(x64.size)
    if K == 0 or L < 2 or N < L:
        return (
            np.empty((K, 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )

    M = N - L + 1

    # Ensure each vector is strictly zero-mean so <v, x_w> == <v, x_w - mean(x_w)>
    vecs_zm = vecs - np.mean(vecs, axis=1, keepdims=True)

    # Exact float64 prefix sums for sliding validity & variance
    c_valid = np.empty(N + 1, dtype=np.int64)
    c_valid[0] = 0
    np.cumsum(vmask.astype(np.int64), out=c_valid[1:])
    win_valid = (c_valid[L:] - c_valid[:-L]) == L

    x_clean = np.where(vmask, x64, 0.0)
    cs1 = np.empty(N + 1, dtype=np.float64)
    cs1[0] = 0.0
    np.cumsum(x_clean, out=cs1[1:])

    cs2 = np.empty(N + 1, dtype=np.float64)
    cs2[0] = 0.0
    np.cumsum(x_clean * x_clean, out=cs2[1:])

    sum_x = cs1[L:] - cs1[:-L]
    sum_x2 = cs2[L:] - cs2[:-L]
    var_sum = sum_x2 - (sum_x * sum_x) / float(L)
    var_sum = np.maximum(0.0, var_sum)
    valid_out = win_valid & (var_sum > 1e-24)

    # Overlap-save FFT (auto-expand fft_len when L > fft_len // 2)
    nfft = int(next_fast_len(max(int(fft_len), 2 * L)))
    step = nfft - L + 1

    V_fft_conj = np.conj(rfft(vecs_zm, n=nfft, axis=1, workers=workers))
    dots = np.empty((K, M), dtype=np.float64)

    pos = 0
    while pos < M:
        out_len = min(step, M - pos)
        seg_end = min(N, pos + out_len + L - 1)
        seg = x_clean[pos:seg_end]
        X_fft = rfft(seg, n=nfft, workers=workers)
        conv = irfft(V_fft_conj * X_fft[np.newaxis, :], n=nfft, axis=1, workers=workers)
        dots[:, pos : pos + out_len] = conv[:, :out_len]
        pos += out_len

    return dots, var_sum, valid_out


def overlap_save_ncc_batch(
    x: np.ndarray,
    valid_mask: np.ndarray,
    templates_2d: np.ndarray,
    fft_len: int = 8192,
    workers: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    ''' Compute exact normalized cross-correlation (NCC in [-1, 1]) for K templates
    of length L across 1D trace x of length N.

    Returns:
      ncc       : ndarray (K, M), float64 (NaN where invalid or zero-variance)
      valid_out : ndarray (M,), bool
    '''
    vecs = np.asarray(templates_2d, dtype=np.float64)
    if vecs.ndim == 1:
        vecs = vecs[np.newaxis, :]
    K, L = vecs.shape
    if K == 0 or L < 2 or x.size < L:
        return np.empty((K, 0), dtype=np.float64), np.empty(0, dtype=bool)

    unit_vecs = np.zeros_like(vecs, dtype=np.float64)
    active_rows = np.zeros(K, dtype=bool)
    for i in range(K):
        u, nv = zero_mean_unit_norm(vecs[i])
        if nv > 1e-12:
            unit_vecs[i] = u
            active_rows[i] = True

    dots, var_sum, valid_out = overlap_save_dot_and_var_batch(
        x, valid_mask, unit_vecs, fft_len=fft_len, workers=workers
    )
    M = valid_out.size
    ncc = np.full((K, M), np.nan, dtype=np.float64)
    if np.any(valid_out):
        denom = np.sqrt(var_sum[valid_out])
        for i in range(K):
            if active_rows[i]:
                vals = dots[i, valid_out] / denom
                ncc[i, valid_out] = np.clip(vals, -1.0, 1.0)
    return ncc, valid_out


# ---------------------------------------------------------------------------
# Grid Alignment, Thresholding, Peak Picking & Amplitude / dML Estimation
# ---------------------------------------------------------------------------

def align_channel_series_to_grid(
    series: np.ndarray,
    valid: np.ndarray,
    series_t0: UTCDateTime,
    series_sr: float,
    grid_t0: UTCDateTime,
    grid_sr: float,
    grid_n: int,
) -> Tuple[np.ndarray, np.ndarray]:
    ''' Project a per-channel score/dot/var series onto the common network UTC grid.

    Uses exact integer sample shifts when series_sr == grid_sr (zero interpolation
    smoothing), and linear interpolation on valid samples for heterogeneous rates.
    '''
    out_val = np.zeros(grid_n, dtype=np.float64)
    out_ok = np.zeros(grid_n, dtype=bool)
    m = int(series.size)
    if m == 0 or grid_n == 0:
        return out_val, out_ok

    if abs(series_sr - grid_sr) < 1e-4:
        shift = int(round(float(series_t0 - grid_t0) * grid_sr))
        src_start = max(0, -shift)
        dst_start = max(0, shift)
        count = min(m - src_start, grid_n - dst_start)
        if count > 0:
            s_slice = series[src_start : src_start + count]
            v_slice = valid[src_start : src_start + count] & np.isfinite(s_slice)
            out_ok[dst_start : dst_start + count] = v_slice
            out_val[dst_start : dst_start + count] = np.where(v_slice, s_slice, 0.0)
        return out_val, out_ok

    # Heterogeneous sampling rates: map onto network grid by exact UTC timestamps
    t_src = float(series_t0 - grid_t0) + np.arange(m, dtype=np.float64) / series_sr
    t_dst = np.arange(grid_n, dtype=np.float64) / grid_sr
    in_bounds = (t_dst >= t_src[0]) & (t_dst <= t_src[-1])
    if not np.any(in_bounds):
        return out_val, out_ok

    idx_f = (t_dst[in_bounds] - t_src[0]) * series_sr
    i0 = np.clip(np.floor(idx_f).astype(np.int64), 0, m - 1)
    i1 = np.clip(i0 + 1, 0, m - 1)
    frac = idx_f - i0
    both_ok = valid[i0] & valid[i1] & np.isfinite(series[i0]) & np.isfinite(series[i1])
    interp = np.where(both_ok, (1.0 - frac) * series[i0] + frac * series[i1], 0.0)
    out_ok[in_bounds] = both_ok
    out_val[in_bounds] = interp
    return out_val, out_ok


def compute_score_threshold(
    score: np.ndarray,
    threshold_mode: str = 'mad_and_floor',
    mad_multiplier: float = 8.0,
    min_score_floor: float = 0.35,
) -> Tuple[float, float, float]:
    ''' Return (median, mad, effective_threshold) with dead-window MAD < 1e-6 guard. '''
    finite = score[np.isfinite(score)]
    if finite.size == 0:
        return float('nan'), float('nan'), float('inf')

    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    mode = str(threshold_mode or 'mad_and_floor').strip().lower()
    floor_v = float(min_score_floor)

    if mode == 'fixed':
        return med, mad, floor_v

    if mad < 1e-6:
        # Dead/constant window guard: never collapse threshold to 0
        if mode == 'mad':
            return med, mad, float('inf')
        # mad_and_floor: still require genuine non-trivial floor
        return med, mad, max(floor_v, 1e-6)

    mad_thr = med + float(mad_multiplier) * mad
    if mode == 'mad':
        return med, mad, float(mad_thr)
    return med, mad, float(max(mad_thr, floor_v))


def refine_peak_subsample(score: np.ndarray, idx: int) -> Tuple[float, float]:
    ''' Parabolic 3-point sub-sample lag refinement around peak index ``idx``.

    Returns (delta_samples in [-0.5, 0.5], refined_peak_score).
    '''
    y1 = float(score[idx])
    if idx <= 0 or idx >= score.size - 1:
        return 0.0, y1
    y0 = float(score[idx - 1])
    y2 = float(score[idx + 1])
    if not (np.isfinite(y0) and np.isfinite(y1) and np.isfinite(y2)):
        return 0.0, y1
    denom = y0 - 2.0 * y1 + y2
    if denom >= -1e-12:
        return 0.0, y1
    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    y_ref = y1 - 0.25 * (y0 - y2) * delta
    return delta, float(max(y1, y_ref))


def estimate_relative_amplitude_and_dml(
    t_det: UTCDateTime,
    matched_pairs: Sequence[Tuple[TemplateChannel, Trace]],
    raw_trace_cache: Dict[int, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]],
) -> Tuple[float, float]:
    ''' Estimate physical relative amplitude ratio median_c(A_det / A_ref) and
    local magnitude difference delta_ML = log10(rel_amp_ratio).
    '''
    ratios: List[float] = []
    for tch, tr in matched_pairs:
        if not np.isfinite(tch.ref_amp) or tch.ref_amp <= 0.0:
            continue
        data, valid, t0, sr = raw_trace_cache[id(tr)]
        t_seg_start = t_det + tch.moveout_sec - tch.pre_sec
        idx0 = int(round(float(t_seg_start - t0) * sr))
        idx1 = idx0 + tch.npts
        if idx0 < 0 or idx1 > data.size:
            continue
        vseg = valid[idx0:idx1]
        if not np.all(vseg):
            continue
        seg = data[idx0:idx1]
        amp = float(np.max(np.abs(seg - np.mean(seg))))
        if np.isfinite(amp) and amp > 0.0:
            ratios.append(amp / float(tch.ref_amp))

    if not ratios:
        return float('nan'), float('nan')
    rel_amp = float(np.median(ratios))
    dml = float(np.log10(rel_amp)) if rel_amp > 0.0 else float('nan')
    return rel_amp, dml


def extract_detections_from_score(
    entry: TemplateBankEntry,
    detection_mode: str,
    backend: str,
    grid_t0: UTCDateTime,
    grid_sr: float,
    score: np.ndarray,
    n_active: np.ndarray,
    per_ch_grid: Dict[Tuple[str, str, str, str], np.ndarray],
    matched_pairs: Sequence[Tuple[TemplateChannel, Trace]],
    raw_trace_cache: Dict[int, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]],
    threshold_mode: str = 'mad_and_floor',
    mad_multiplier: float = 8.0,
    min_score_floor: float = 0.35,
    trig_int_sec: float = 5.0,
    known_event_tol_sec: float = 2.0,
    ownership_limits: Optional[Tuple[UTCDateTime, UTCDateTime]] = None,
) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    ''' Pick peaks from a continuous score curve, refine lags, estimate dML,
    and tag known vs newly discovered events.
    '''
    med, mad, thr = compute_score_threshold(
        score,
        threshold_mode=threshold_mode,
        mad_multiplier=mad_multiplier,
        min_score_floor=min_score_floor,
    )
    if not np.isfinite(thr) or score.size == 0:
        return med, mad, thr, []

    work = np.where(np.isfinite(score), score, -np.inf)
    dist = max(1, int(round(float(trig_int_sec) * grid_sr)))
    peaks, _props = find_peaks(work, height=thr, distance=dist)
    if peaks.size == 0:
        return med, mad, thr, []

    known_arr = np.asarray(entry.known_event_times_utc, dtype=np.float64)
    own_start = ownership_limits[0].timestamp if ownership_limits is not None else None
    own_end = ownership_limits[1].timestamp if ownership_limits is not None else None

    detections: List[Dict[str, Any]] = []
    for idx in peaks:
        idx = int(idx)
        delta_samp, _ = refine_peak_subsample(score, idx)
        sub_shift_s = float(delta_samp) / grid_sr
        t_det = grid_t0 + (float(idx) / grid_sr) + sub_shift_s

        # Strict half-open window ownership [own_start, own_end)
        if own_start is not None and own_end is not None:
            if not (own_start <= t_det.timestamp < own_end):
                continue

        peak_val = float(score[idx])
        mad_ratio = float((peak_val - med) / mad) if (np.isfinite(mad) and mad >= 1e-6) else float('nan')

        rel_amp, dml = estimate_relative_amplitude_and_dml(t_det, matched_pairs, raw_trace_cache)

        is_known = False
        if known_arr.size > 0:
            is_known = bool(np.min(np.abs(known_arr - t_det.timestamp)) <= float(known_event_tol_sec))

        ch_scores_str_parts = []
        for scnl_k, arr in per_ch_grid.items():
            if idx < arr.size and np.isfinite(arr[idx]):
                ch_scores_str_parts.append(f"{scnl_k[1]}.{scnl_k[3]}={arr[idx]:.3f}")

        detections.append({
            'detection_time_utc': t_det.isoformat(),
            'detection_timestamp': float(t_det.timestamp),
            'template_id': entry.template_id,
            'detection_mode': detection_mode,
            'backend': backend,
            'score': peak_val,
            'mad_ratio': mad_ratio,
            'threshold_used': float(thr),
            'n_chans_active': int(n_active[idx]),
            'n_chans_template': len(entry.channels),
            'rel_amp_ratio': rel_amp,
            'delta_ml': dml,
            'is_known_event': is_known,
            'is_best_template': True,
            'best_template_id': entry.template_id,
            'sub_sample_shift_s': sub_shift_s,
            'per_channel_scores': ';'.join(ch_scores_str_parts),
        })

    return med, mad, thr, detections


# ---------------------------------------------------------------------------
# High-Level Multi-Template MFD Scanner (scipy_fft)
# ---------------------------------------------------------------------------

def scan_mfd_scipy(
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
    fft_len: int = 8192,
    ownership_limits: Optional[Tuple[UTCDateTime, UTCDateTime]] = None,
    return_per_channel: bool = True,
    workers: Optional[int] = None,
    log: Optional[logging.Logger] = None,
) -> Dict[str, TemplateScanResult]:
    ''' Run vectorized overlap-save MFD for all entries in template_bank on stream. '''
    _log = log or logger
    results: Dict[str, TemplateScanResult] = {}
    if stream is None or len(stream) == 0 or len(template_bank) == 0:
        return results

    # Prepare trace caches keyed by (id(tr), target_sr, fmin, fmax, use_1bit)
    proc_cache: Dict[Tuple[int, float, float, float, bool], Tuple[np.ndarray, np.ndarray, UTCDateTime, float]] = {}
    raw_amp_cache: Dict[int, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]] = {}

    for entry in template_bank.entries:
        matched = match_template_channels_to_stream(
            entry.channels, stream,
            ignore_network_location=ignore_network_location,
            log=_log,
        )
        eff_min_ch = max(1, min(int(min_chans_active), len(entry.channels)))
        if len(matched) < eff_min_ch:
            _log.debug(
                "Template %s: only %d matched channels (< min_chans_active=%d); skipping.",
                entry.template_id, len(matched), eff_min_ch,
            )
            continue

        # Determine effective filter corners for this template
        efmin, efmax = float(fmin or 0.0), float(fmax or 0.0)
        if str(pre_filter_mode or 'none').strip().lower() == 'template_band':
            if entry.fmin > 0.0 and entry.fmax > entry.fmin:
                efmin, efmax = float(entry.fmin), float(entry.fmax)

        # Common network onset grid spanning the continuous stream at highest matched rate
        net_sr = float(max(tch.sampling_rate for tch, _ in matched))
        grid_t0 = min(UTCDateTime(tr.stats.starttime) for _, tr in matched)
        grid_t1 = max(UTCDateTime(tr.stats.endtime) for _, tr in matched)
        grid_n = int(round(float(grid_t1 - grid_t0) * net_sr)) + 1
        if grid_n < 4:
            continue

        sum_cc = np.zeros(grid_n, dtype=np.float64)
        n_active = np.zeros(grid_n, dtype=np.int32)
        per_ch_grid: Dict[Tuple[str, str, str, str], np.ndarray] = {}

        for tch, tr in matched:
            tr_id = id(tr)
            if tr_id not in raw_amp_cache:
                raw_amp_cache[tr_id] = prepare_continuous_trace(
                    tr, target_sr=tch.sampling_rate,
                    pre_filter_mode=pre_filter_mode, fmin=efmin, fmax=efmax,
                    use_1bit=False,
                )
            ckey = (tr_id, round(tch.sampling_rate, 4), round(efmin, 4), round(efmax, 4), bool(use_1bit))
            if ckey not in proc_cache:
                if not use_1bit and abs(raw_amp_cache[tr_id][3] - tch.sampling_rate) < 1e-3:
                    proc_cache[ckey] = raw_amp_cache[tr_id]
                else:
                    proc_cache[ckey] = prepare_continuous_trace(
                        tr, target_sr=tch.sampling_rate,
                        pre_filter_mode=pre_filter_mode, fmin=efmin, fmax=efmax,
                        use_1bit=use_1bit,
                    )

            x, valid, t0_tr, sr_tr = proc_cache[ckey]
            ncc_2d, v_out = overlap_save_ncc_batch(
                x, valid, tch.unit_norm_data[np.newaxis, :],
                fft_len=fft_len, workers=workers,
            )
            if v_out.size == 0:
                continue

            # Exact event-onset time corresponding to index 0 of ncc_2d:
            # window covers [t_onset + moveout - pre_sec, ...], so t_onset = t0_tr + pre_sec - moveout
            onset_t0 = t0_tr + (tch.pre_sec - tch.moveout_sec)
            aligned_cc, aligned_ok = align_channel_series_to_grid(
                ncc_2d[0], v_out, onset_t0, sr_tr, grid_t0, net_sr, grid_n
            )
            sum_cc += np.where(aligned_ok, aligned_cc, 0.0)
            n_active += aligned_ok.astype(np.int32)
            if return_per_channel:
                per_ch_grid[tch.scnl] = np.where(aligned_ok, aligned_cc, np.nan)

        net_score = np.where(
            n_active >= eff_min_ch,
            sum_cc / np.maximum(n_active, 1),
            np.nan,
        )

        med, mad, thr, dets = extract_detections_from_score(
            entry=entry,
            detection_mode='mfd',
            backend='scipy_fft',
            grid_t0=grid_t0,
            grid_sr=net_sr,
            score=net_score,
            n_active=n_active,
            per_ch_grid=per_ch_grid,
            matched_pairs=matched,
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
            detection_mode='mfd',
            backend='scipy_fft',
            grid_starttime=grid_t0,
            grid_sr=net_sr,
            network_score=net_score,
            n_chans_active=n_active,
            per_channel_scores=per_ch_grid,
            median_score=med,
            mad_score=mad,
            threshold_used=thr,
            detections=dets,
            n_chans_matched=len(matched),
            n_chans_template=len(entry.channels),
            subspace_dim=1,
            energy_captured=1.0,
        )

    return results


# ---------------------------------------------------------------------------
# Global Cross-Window & Cross-Template Deduplication
# ---------------------------------------------------------------------------

def deduplicate_detections_per_template(
    detections: Sequence[Dict[str, Any]],
    trig_int_sec: float = 5.0,
) -> List[Dict[str, Any]]:
    ''' Remove duplicate detections per template within trig_int_sec (keeping highest score).

    Essential after multi-window TimeWindowLooper runs to eliminate boundary duplicates
    from window_overlap > 0 or parabolic sub-sample refinement crossing t_win_end.
    '''
    if not detections:
        return []
    tol = max(0.0, float(trig_int_sec))
    by_tpl: Dict[str, List[Dict[str, Any]]] = {}
    for d in detections:
        by_tpl.setdefault(str(d['template_id']), []).append(dict(d))

    kept_all: List[Dict[str, Any]] = []
    for _tid, dlist in by_tpl.items():
        # Highest score first
        dlist.sort(key=lambda r: float(r.get('score', -np.inf)), reverse=True)
        accepted: List[Dict[str, Any]] = []
        accepted_ts: List[float] = []
        for cand in dlist:
            ts = float(cand.get('detection_timestamp') or UTCDateTime(cand['detection_time_utc']).timestamp)
            if any(abs(ts - at) < tol for at in accepted_ts):
                continue
            cand['detection_timestamp'] = ts
            accepted.append(cand)
            accepted_ts.append(ts)
        kept_all.extend(accepted)

    kept_all.sort(key=lambda r: (float(r['detection_timestamp']), -float(r.get('score', 0.0))))
    return kept_all


def annotate_best_template(
    detections: List[Dict[str, Any]],
    trig_int_sec: float = 5.0,
) -> List[Dict[str, Any]]:
    ''' Annotate cross-template co-detections within trig_int_sec with
    ``is_best_template`` and ``best_template_id`` (highest score wins).
    '''
    if not detections:
        return detections
    tol = max(0.0, float(trig_int_sec))
    order = sorted(
        range(len(detections)),
        key=lambda i: float(detections[i].get('score', -np.inf)),
        reverse=True,
    )
    winners: List[Tuple[float, str]] = []
    for idx in order:
        d = detections[idx]
        ts = float(d.get('detection_timestamp') or UTCDateTime(d['detection_time_utc']).timestamp)
        d['detection_timestamp'] = ts
        matched_winner = None
        for w_ts, w_tid in winners:
            if abs(ts - w_ts) < tol:
                matched_winner = w_tid
                break
        if matched_winner is None:
            d['is_best_template'] = True
            d['best_template_id'] = str(d['template_id'])
            winners.append((ts, str(d['template_id'])))
        else:
            d['is_best_template'] = False
            d['best_template_id'] = matched_winner

    detections.sort(key=lambda r: (float(r['detection_timestamp']), -float(r.get('score', 0.0))))
    return detections
