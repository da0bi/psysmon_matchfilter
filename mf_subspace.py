# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Harris (2006) rank-k SVD Subspace Detection engine for psysmon_matchfilter.

Supports two mathematically distinct aggregation modes:
  1. ``per_channel`` (default, outage-resilient):
     Builds an independent zero-mean orthonormal SVD basis U_c (k_c x L_c) on
     each channel. Computes per-channel fractional energy projection:
         z_c(t) = clip(sum_{m=1}^{k_c} NCC(u_{c,m}, x_c(t))^2, 0, 1)
     and averages z_c(t) across all active channels (requiring >= min_chans_active).

  2. ``joint_network`` (exact Harris 2006 / EQcorrscan ``multiplex=True`` parity):
     Concatenates zero-mean channel traces per aligned event into a single
     unit-norm network vector, computes joint SVD basis U = [U_1; ...; U_C],
     and evaluates the exact multiplexed projection statistic:
         z_joint(t) = sum_{m=1}^{k} (sum_c <u_{m,c}, x_tilde_c(t + dt_c)>)^2
                      / sum_c ||x_tilde_c(t + dt_c)||^2
     using overlap-save FFT dot products and float64 prefix-sum variances.
'''

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from .mf_core import (
    TemplateScanResult,
    align_channel_series_to_grid,
    extract_detections_from_score,
    overlap_save_dot_and_var_batch,
    overlap_save_ncc_batch,
)
from .mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
from .mf_utils import (
    match_template_channels_to_stream,
    prepare_continuous_trace,
    zero_mean_unit_norm,
)

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')


# ---------------------------------------------------------------------------
# Subspace Basis Dataclass & Builder
# ---------------------------------------------------------------------------

@dataclass
class SubspaceBasis:
    ''' Orthonormal SVD subspace basis for a single TemplateBankEntry. '''
    template_id: str
    aggregation: str                                      # 'per_channel' | 'joint_network'
    channels: List[TemplateChannel]
    basis_by_ch: Dict[Tuple[str, str, str, str], np.ndarray]  # scnl -> (k_c, L_c) float64
    singular_values: np.ndarray                           # network or mean channel singular values
    dimension: int                                        # selected rank k
    energy_captured: float                                # cumulative fractional energy [0, 1]
    n_events_used: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


def _select_rank(singular_values: np.ndarray, energy_threshold: float, max_dim: int) -> Tuple[int, float]:
    ''' Select subspace dimension k achieving >= energy_threshold capped by max_dim. '''
    s = np.asarray(singular_values, dtype=np.float64)
    if s.size == 0:
        return 1, 0.0
    e = s * s
    total = float(np.sum(e))
    if total <= 1e-24:
        return 1, 0.0
    cum = np.cumsum(e) / total
    thr = float(np.clip(energy_threshold, 0.01, 1.0))
    idx = int(np.searchsorted(cum, thr))
    k = min(max(1, idx + 1), max(1, int(max_dim)), int(s.size))
    return k, float(cum[k - 1])


def _orthonormalize_zero_mean_rows(mat_k_l: np.ndarray) -> np.ndarray:
    ''' Ensure rows of (k, L) matrix are strictly zero-mean and mutually orthonormal. '''
    if mat_k_l.size == 0:
        return mat_k_l
    zm = mat_k_l - np.mean(mat_k_l, axis=1, keepdims=True)
    # Economy QR on transpose -> orthonormal columns, then transpose back
    q, r = np.linalg.qr(zm.T, mode='reduced')
    diag = np.abs(np.diag(r))
    keep = diag > 1e-10
    if not np.any(keep):
        return np.zeros((0, mat_k_l.shape[1]), dtype=np.float64)
    out = q[:, keep].T
    # Preserve sign convention of original rows
    for i in range(out.shape[0]):
        if i < zm.shape[0] and float(np.dot(out[i], zm[i])) < 0.0:
            out[i] = -out[i]
    return np.ascontiguousarray(out, dtype=np.float64)


def build_subspace_basis(
    entry: TemplateBankEntry,
    aggregation: str = 'per_channel',
    energy_threshold: float = 0.90,
    max_dim: int = 5,
    channels_subset: Optional[Sequence[TemplateChannel]] = None,
    log: Optional[logging.Logger] = None,
) -> SubspaceBasis:
    ''' Build a Harris (2006) rank-k SVD subspace basis for ``entry``.

    If ``entry.aligned_events`` has < 2 events, falls back cleanly to a rank-1
    basis formed from the entry's template waveforms.
    '''
    _log = log or logger
    agg = str(aggregation or 'per_channel').strip().lower()
    if agg not in ('per_channel', 'joint_network'):
        agg = 'per_channel'

    ch_list = list(channels_subset) if channels_subset is not None else list(entry.channels)
    if not ch_list:
        return SubspaceBasis(
            template_id=entry.template_id,
            aggregation=agg,
            channels=[],
            basis_by_ch={},
            singular_values=np.zeros(0, dtype=np.float64),
            dimension=0,
            energy_captured=0.0,
            n_events_used=0,
        )

    aligned = entry.aligned_events or {}

    if agg == 'joint_network':
        return _build_joint_network_basis(
            entry, ch_list, aligned, energy_threshold, max_dim, _log
        )
    return _build_per_channel_basis(
        entry, ch_list, aligned, energy_threshold, max_dim, _log
    )


def _build_per_channel_basis(
    entry: TemplateBankEntry,
    ch_list: List[TemplateChannel],
    aligned: Dict[Tuple[str, str, str, str], np.ndarray],
    energy_threshold: float,
    max_dim: int,
    log: logging.Logger,
) -> SubspaceBasis:
    basis_by_ch: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    sv_list: List[np.ndarray] = []
    dims: List[int] = []
    energies: List[float] = []
    n_events_max = 1

    for ch in ch_list:
        mat = aligned.get(ch.scnl)
        if mat is not None and mat.ndim == 2 and mat.shape[0] >= 2:
            L = min(ch.npts, mat.shape[1])
            cols = []
            for r in range(mat.shape[0]):
                u, nv = zero_mean_unit_norm(mat[r, :L])
                if nv > 1e-12:
                    cols.append(u)
            if len(cols) >= 2:
                n_events_max = max(n_events_max, len(cols))
                # Data matrix X of shape (L, M)
                X = np.column_stack(cols)
                U, s, _Vt = np.linalg.svd(X, full_matrices=False)
                k, e_cap = _select_rank(s, energy_threshold, max_dim)
                u_basis = _orthonormalize_zero_mean_rows(U[:, :k].T)
                if u_basis.shape[0] > 0:
                    basis_by_ch[ch.scnl] = u_basis
                    sv_list.append(s)
                    dims.append(int(u_basis.shape[0]))
                    energies.append(e_cap)
                    continue

        # Rank-1 fallback from stack waveform
        u, nv = zero_mean_unit_norm(ch.data)
        if nv > 1e-12:
            basis_by_ch[ch.scnl] = u[np.newaxis, :]
            sv_list.append(np.array([1.0], dtype=np.float64))
            dims.append(1)
            energies.append(1.0)

    if not basis_by_ch:
        return SubspaceBasis(
            template_id=entry.template_id,
            aggregation='per_channel',
            channels=ch_list,
            basis_by_ch={},
            singular_values=np.zeros(0, dtype=np.float64),
            dimension=0,
            energy_captured=0.0,
            n_events_used=0,
        )

    # Representative singular value spectrum (normalized & averaged across channels)
    max_s_len = max(s.size for s in sv_list)
    s_mat = np.zeros((len(sv_list), max_s_len), dtype=np.float64)
    for i, s in enumerate(sv_list):
        s_norm = s / max(float(s[0]), 1e-12)
        s_mat[i, : s.size] = s_norm
    rep_sv = np.mean(s_mat, axis=0)

    return SubspaceBasis(
        template_id=entry.template_id,
        aggregation='per_channel',
        channels=ch_list,
        basis_by_ch=basis_by_ch,
        singular_values=rep_sv,
        dimension=int(max(dims)),
        energy_captured=float(np.mean(energies)),
        n_events_used=n_events_max,
    )


def _build_joint_network_basis(
    entry: TemplateBankEntry,
    ch_list: List[TemplateChannel],
    aligned: Dict[Tuple[str, str, str, str], np.ndarray],
    energy_threshold: float,
    max_dim: int,
    log: logging.Logger,
) -> SubspaceBasis:
    ''' Exact Harris (2006) / EQcorrscan multiplex=True joint-network SVD basis. '''
    # Check common event count across channels that have aligned matrices
    ch_mats = [aligned.get(ch.scnl) for ch in ch_list]
    has_all_aligned = all(
        (m is not None and m.ndim == 2 and m.shape[0] >= 2) for m in ch_mats
    )

    lengths = [ch.npts for ch in ch_list]
    if has_all_aligned:
        n_ev = min(int(m.shape[0]) for m in ch_mats)  # type: ignore[union-attr]
        lengths = [min(ch.npts, int(m.shape[1])) for ch, m in zip(ch_list, ch_mats)]  # type: ignore[union-attr]
        cols = []
        for ev_i in range(n_ev):
            blocks = []
            for ch, m, L in zip(ch_list, ch_mats, lengths):
                seg = np.asarray(m[ev_i, :L], dtype=np.float64)  # type: ignore[index]
                seg = np.where(np.isfinite(seg), seg, 0.0)
                seg = seg - np.mean(seg)
                blocks.append(seg)
            vec = np.concatenate(blocks)
            nv = float(np.linalg.norm(vec))
            if nv > 1e-12:
                cols.append(vec / nv)
        if len(cols) >= 2:
            X = np.column_stack(cols)
            U, s, _Vt = np.linalg.svd(X, full_matrices=False)
            k, e_cap = _select_rank(s, energy_threshold, max_dim)
            # Slice joint basis vectors back into per-channel blocks (preserving exact joint norm)
            basis_by_ch: Dict[Tuple[str, str, str, str], np.ndarray] = {}
            offset = 0
            for ch, L in zip(ch_list, lengths):
                block = np.ascontiguousarray(U[offset : offset + L, :k].T, dtype=np.float64)
                # Each channel block is already mathematically zero-mean because every
                # input block was zero-mean; remove any ~1e-16 floating-point drift
                block = block - np.mean(block, axis=1, keepdims=True)
                basis_by_ch[ch.scnl] = block
                offset += L
            return SubspaceBasis(
                template_id=entry.template_id,
                aggregation='joint_network',
                channels=ch_list,
                basis_by_ch=basis_by_ch,
                singular_values=s,
                dimension=k,
                energy_captured=e_cap,
                n_events_used=len(cols),
            )

    # Rank-1 fallback: concatenate demeaned template channels and unit-normalize jointly
    blocks = []
    for ch in ch_list:
        seg = np.where(np.isfinite(ch.data), ch.data, 0.0)
        seg = seg - np.mean(seg)
        blocks.append(seg)
    vec = np.concatenate(blocks)
    nv = float(np.linalg.norm(vec))
    basis_by_ch = {}
    if nv > 1e-12:
        vec = vec / nv
        offset = 0
        for ch in ch_list:
            L = ch.npts
            basis_by_ch[ch.scnl] = np.ascontiguousarray(vec[offset : offset + L][np.newaxis, :], dtype=np.float64)
            offset += L

    return SubspaceBasis(
        template_id=entry.template_id,
        aggregation='joint_network',
        channels=ch_list,
        basis_by_ch=basis_by_ch,
        singular_values=np.array([1.0], dtype=np.float64),
        dimension=1 if basis_by_ch else 0,
        energy_captured=1.0 if basis_by_ch else 0.0,
        n_events_used=1,
    )


# ---------------------------------------------------------------------------
# Overlap-Save Subspace Scanner (scipy_fft)
# ---------------------------------------------------------------------------

def scan_subspace_scipy(
    stream: Stream,
    template_bank: TemplateBank,
    subspace_aggregation: str = 'per_channel',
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
    fft_len: int = 8192,
    ownership_limits: Optional[Tuple[UTCDateTime, UTCDateTime]] = None,
    return_per_channel: bool = True,
    workers: Optional[int] = None,
    basis_cache: Optional[Dict[str, SubspaceBasis]] = None,
    log: Optional[logging.Logger] = None,
) -> Dict[str, TemplateScanResult]:
    ''' Run vectorized overlap-save SVD Subspace Detection across template_bank. '''
    _log = log or logger
    agg = str(subspace_aggregation or 'per_channel').strip().lower()
    if agg not in ('per_channel', 'joint_network'):
        agg = 'per_channel'

    results: Dict[str, TemplateScanResult] = {}
    if stream is None or len(stream) == 0 or len(template_bank) == 0:
        return results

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
            continue

        matched_tchs = [tch for tch, _ in matched]
        basis = build_subspace_basis(
            entry=entry,
            aggregation=agg,
            energy_threshold=subspace_energy_threshold,
            max_dim=subspace_max_dim,
            channels_subset=matched_tchs,
            log=_log,
        )
        if basis_cache is not None:
            basis_cache[entry.template_id] = basis
        if basis.dimension <= 0 or not basis.basis_by_ch:
            continue

        efmin, efmax = float(fmin or 0.0), float(fmax or 0.0)
        if str(pre_filter_mode or 'none').strip().lower() == 'template_band':
            if entry.fmin > 0.0 and entry.fmax > entry.fmin:
                efmin, efmax = float(entry.fmin), float(entry.fmax)

        net_sr = float(max(tch.sampling_rate for tch, _ in matched))
        grid_t0 = min(UTCDateTime(tr.stats.starttime) for _, tr in matched)
        grid_t1 = max(UTCDateTime(tr.stats.endtime) for _, tr in matched)
        grid_n = int(round(float(grid_t1 - grid_t0) * net_sr)) + 1
        if grid_n < 4:
            continue

        n_active = np.zeros(grid_n, dtype=np.int32)
        per_ch_grid: Dict[Tuple[str, str, str, str], np.ndarray] = {}

        if agg == 'per_channel':
            sum_z = np.zeros(grid_n, dtype=np.float64)
            for tch, tr in matched:
                u_mat = basis.basis_by_ch.get(tch.scnl)
                if u_mat is None or u_mat.shape[0] == 0:
                    continue
                x, valid, t0_tr, sr_tr = _get_prepared_trace(
                    tr, tch.sampling_rate, pre_filter_mode, efmin, efmax, use_1bit,
                    proc_cache, raw_amp_cache,
                )
                ncc_k, v_out = overlap_save_ncc_batch(
                    x, valid, u_mat, fft_len=fft_len, workers=workers
                )
                if v_out.size == 0:
                    continue
                # z_c(t) = sum_m NCC(u_{c,m}, x_c)^2 in [0, 1]
                z_ch = np.where(v_out, np.clip(np.sum(ncc_k * ncc_k, axis=0), 0.0, 1.0), np.nan)
                onset_t0 = t0_tr + (tch.pre_sec - tch.moveout_sec)
                al_z, al_ok = align_channel_series_to_grid(
                    z_ch, v_out, onset_t0, sr_tr, grid_t0, net_sr, grid_n
                )
                sum_z += np.where(al_ok, al_z, 0.0)
                n_active += al_ok.astype(np.int32)
                if return_per_channel:
                    per_ch_grid[tch.scnl] = np.where(al_ok, al_z, np.nan)

            net_score = np.where(
                n_active >= eff_min_ch,
                np.clip(sum_z / np.maximum(n_active, 1), 0.0, 1.0),
                np.nan,
            )

        else:
            # Exact Harris (2006) / EQcorrscan multiplex=True joint-network projection
            k_dim = basis.dimension
            sum_dots = np.zeros((k_dim, grid_n), dtype=np.float64)
            sum_var = np.zeros(grid_n, dtype=np.float64)
            for tch, tr in matched:
                u_block = basis.basis_by_ch.get(tch.scnl)
                if u_block is None or u_block.shape[0] != k_dim:
                    continue
                x, valid, t0_tr, sr_tr = _get_prepared_trace(
                    tr, tch.sampling_rate, pre_filter_mode, efmin, efmax, use_1bit,
                    proc_cache, raw_amp_cache,
                )
                dots_k, var_sum, v_out = overlap_save_dot_and_var_batch(
                    x, valid, u_block, fft_len=fft_len, workers=workers
                )
                if v_out.size == 0:
                    continue
                onset_t0 = t0_tr + (tch.pre_sec - tch.moveout_sec)
                al_var, al_ok = align_channel_series_to_grid(
                    var_sum, v_out, onset_t0, sr_tr, grid_t0, net_sr, grid_n
                )
                sum_var += np.where(al_ok, al_var, 0.0)
                n_active += al_ok.astype(np.int32)

                ch_dot_sq = np.zeros(grid_n, dtype=np.float64)
                for m_idx in range(k_dim):
                    al_d, al_dok = align_channel_series_to_grid(
                        dots_k[m_idx], v_out, onset_t0, sr_tr, grid_t0, net_sr, grid_n
                    )
                    mask_m = al_ok & al_dok
                    sum_dots[m_idx] += np.where(mask_m, al_d, 0.0)
                    if return_per_channel:
                        ch_dot_sq += np.where(mask_m, al_d * al_d, 0.0)

                if return_per_channel:
                    # Per-channel diagnostic projection normalized by channel basis energy & variance
                    ch_u_norm2 = float(np.sum(u_block * u_block))
                    denom_ch = np.where(al_ok & (al_var > 1e-24), al_var * max(ch_u_norm2, 1e-12), np.nan)
                    per_ch_grid[tch.scnl] = np.clip(ch_dot_sq / denom_ch, 0.0, 1.0)

            num = np.sum(sum_dots * sum_dots, axis=0)
            valid_net = (n_active >= eff_min_ch) & (sum_var > 1e-24)
            net_score = np.where(
                valid_net,
                np.clip(num / np.where(valid_net, sum_var, 1.0), 0.0, 1.0),
                np.nan,
            )

        med, mad, thr, dets = extract_detections_from_score(
            entry=entry,
            detection_mode='subspace',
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
            detection_mode='subspace',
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
            subspace_dim=basis.dimension,
            energy_captured=basis.energy_captured,
        )

    return results


def _get_prepared_trace(
    tr: Trace,
    target_sr: float,
    pre_filter_mode: str,
    fmin: float,
    fmax: float,
    use_1bit: bool,
    proc_cache: Dict[Tuple[int, float, float, float, bool], Tuple[np.ndarray, np.ndarray, UTCDateTime, float]],
    raw_amp_cache: Dict[int, Tuple[np.ndarray, np.ndarray, UTCDateTime, float]],
) -> Tuple[np.ndarray, np.ndarray, UTCDateTime, float]:
    tr_id = id(tr)
    if tr_id not in raw_amp_cache:
        raw_amp_cache[tr_id] = prepare_continuous_trace(
            tr, target_sr=target_sr,
            pre_filter_mode=pre_filter_mode, fmin=fmin, fmax=fmax,
            use_1bit=False,
        )
    ckey = (tr_id, round(target_sr, 4), round(fmin, 4), round(fmax, 4), bool(use_1bit))
    if ckey not in proc_cache:
        if not use_1bit and abs(raw_amp_cache[tr_id][3] - target_sr) < 1e-3:
            proc_cache[ckey] = raw_amp_cache[tr_id]
        else:
            proc_cache[ckey] = prepare_continuous_trace(
                tr, target_sr=target_sr,
                pre_filter_mode=pre_filter_mode, fmin=fmin, fmax=fmax,
                use_1bit=use_1bit,
            )
    return proc_cache[ckey]
