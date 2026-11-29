# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Multi-core time-tiled Harris (2006) rank-k SVD Subspace Detection engine for
``psysmon_matchfilter``.

Mathematical Formulations
-------------------------
Supports two distinct aggregation modes:

1. **``per_channel`` (default, outage- & Strategy-B-resilient)**:
   Builds an independent zero-mean orthonormal SVD basis ``U_c`` (``k_c x L_c``)
   on each channel from aligned event waveforms. Computes the per-channel
   fractional energy projection:

       z_c(t) = clip( sum_{m=1}^{k_c} NCC(u_{c,m}, x_c(t))^2, 0, 1 )

   and averages ``z_c(t)`` across all active unmasked channels (requiring
   ``n_active >= min_chans_active``). When Strategy B masks a single-station
   transient, the masked channel is cleanly excluded from both numerator and
   denominator ``n_active``.

2. **``joint_network`` (exact Harris 2006 / EQcorrscan ``multiplex=True`` parity)**:
   Concatenates demeaned channel traces per aligned event into a single
   unit-norm network vector, computes joint SVD basis ``U = [U_1; ...; U_C]``,
   and evaluates the multiplexed network projection statistic:

       z_joint(t) = sum_{m=1}^{k} ( sum_c <u_{m,c}, x_tilde_c(t + dt_c)> )^2
                    / sum_c || x_tilde_c(t + dt_c) ||^2

   During a partial station outage (or single-station Strategy B mask),
   ``z_joint(t)`` degrades conservatively in ``[0, 1]`` while on-peak physical
   amplitude estimation solves the exact k x k normal equations
   ``G_active * p = r`` via BLAS ``DGEMM``/``DGEMV`` so amplitude/``delta_ml``
   remains strictly unbiased.

Threading, Caching & 1-Bit Design
---------------------------------
- ``stream`` is merged once and prepared into a shared physical ``raw_amp_cache``
  keyed by ``(tr_scnl, sr, fmin, fmax)`` (never re-filtering for ``use_1bit``).
- When ``use_1bit=True``, ``build_subspace_basis`` constructs a 1-bit correlation
  basis ``corr_basis`` AND a physical basis ``phys_basis`` from the untouched
  physical ``entry.aligned_events`` so coherent amplitudes stay unbiased.
- Uniform-rate channels run inside disjoint L2/L3-resident time tiles via
  ``ThreadPoolExecutor(max_workers=n_workers)`` with ``workers=1`` inside tiles
  (zero nested oversubscription, zero full-day ``dots_k``/``ncc_k`` allocations).
  ``np.linalg.svd`` runs outside the thread pool because LAPACK already
  parallelizes SVD internally.
'''

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from scipy.fft import irfft, next_fast_len, rfft

from .mf_core import (
    DEFAULT_TILE_FRAMES,
    TILE_MIN_GRID_SAMPLES,
    VAR_ZERO_FLOOR,
    TemplateScanResult,
    accumulate_channel_series_to_grid,
    align_channel_series_to_grid,
    extract_detections_from_score,
    overlap_save_dot_and_var_batch,
    overlap_save_ncc_batch,
)
from .mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
from .mf_utils import (
    NORM_ZERO_FLOOR,
    check_amplitude_scale_mismatch,
    compute_pre_amplitude_mask,
    match_template_channels_to_stream,
    merge_continuous_stream,
    parse_optional_float,
    prepare_traces_parallel,
    resolve_num_workers,
    scnl_key,
    zero_mean_unit_norm,
)

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')


# ---------------------------------------------------------------------------
# Subspace Basis Dataclass & Vectorized SVD Builder
# ---------------------------------------------------------------------------

@dataclass
class SubspaceBasis:
    ''' Orthonormal SVD subspace basis for a single ``TemplateBankEntry``. '''
    template_id: str
    aggregation: str                                          # 'per_channel' | 'joint_network'
    channels: List[TemplateChannel]
    basis_by_ch: Dict[Tuple[str, str, str, str], np.ndarray]  # scnl -> (k_c, L_c) float64
    singular_values: np.ndarray                               # network or mean channel singular values
    dimension: int                                            # selected rank k
    energy_captured: float                                    # cumulative fractional energy [0, 1]
    n_events_used: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


def _select_rank(singular_values: np.ndarray, energy_threshold: float, max_dim: int) -> Tuple[int, float]:
    ''' Select minimal rank ``k`` achieving ``>= energy_threshold`` capped by ``max_dim``. '''
    s = np.asarray(singular_values, dtype=np.float64)
    if s.size == 0:
        return 1, 0.0
    e = s * s
    total = float(np.sum(e))
    if total <= VAR_ZERO_FLOOR:
        return 1, 0.0
    cum = np.cumsum(e) / total
    thr = float(np.clip(energy_threshold, 0.01, 1.0))
    idx = int(np.searchsorted(cum, thr))
    k = min(max(1, idx + 1), max(1, int(max_dim)), int(s.size))
    return k, float(cum[k - 1])


def _orthonormalize_zero_mean_rows(mat_k_l: np.ndarray) -> np.ndarray:
    ''' Ensure rows of ``(k, L)`` matrix are strictly zero-mean and orthonormal. '''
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
    # Preserve sign convention of original singular vectors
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
    use_1bit: bool = False,
    log: Optional[logging.Logger] = None,
) -> SubspaceBasis:
    ''' Build a Harris (2006) rank-k SVD subspace basis for ``entry``.

    Parameters
    ----------
    entry : TemplateBankEntry
        Template entry carrying channel waveforms and optional physical
        ``aligned_events`` matrices.
    aggregation : {'per_channel', 'joint_network'}
        Per-channel independent SVD or multiplexed joint-network SVD.
    energy_threshold : float
        Cumulative singular-value energy fraction in ``(0, 1]`` for rank selection.
    max_dim : int
        Maximum allowed subspace rank ``k``.
    channels_subset : Sequence[TemplateChannel], optional
        Restrict basis construction to channels matched in the active stream.
    use_1bit : bool
        If ``True``, applies ``np.sign()`` to aligned/template waveforms before
        SVD (used for 1-bit correlation basis while keeping ``entry.aligned_events``
        strictly physical for unbiased amplitude projection).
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
            entry, ch_list, aligned, energy_threshold, max_dim, use_1bit, _log
        )
    return _build_per_channel_basis(
        entry, ch_list, aligned, energy_threshold, max_dim, use_1bit, _log
    )


def _build_per_channel_basis(
    entry: TemplateBankEntry,
    ch_list: List[TemplateChannel],
    aligned: Dict[Tuple[str, str, str, str], np.ndarray],
    energy_threshold: float,
    max_dim: int,
    use_1bit: bool,
    log: logging.Logger,
) -> SubspaceBasis:
    ''' Build independent zero-mean orthonormal SVD bases per channel (vectorized). '''
    basis_by_ch: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    sv_list: List[np.ndarray] = []
    dims: List[int] = []
    energies: List[float] = []
    n_events_max = 1

    for ch in ch_list:
        mat = aligned.get(ch.scnl)
        if mat is not None and mat.ndim == 2 and mat.shape[0] >= 2:
            L = min(ch.npts, mat.shape[1])
            sub = np.asarray(mat[:, :L], dtype=np.float64)
            sub = np.where(np.isfinite(sub), sub, 0.0)
            if use_1bit:
                sub = np.sign(sub)
            # Vectorized row demeaning & L2 normalization across all M events
            zm = sub - np.mean(sub, axis=1, keepdims=True)
            norms = np.linalg.norm(zm, axis=1)
            good = norms > NORM_ZERO_FLOOR
            if int(np.count_nonzero(good)) >= 2:
                unit_rows = zm[good] / norms[good, np.newaxis]
                n_events_max = max(n_events_max, int(unit_rows.shape[0]))
                # Data matrix X of shape (L, M); LAPACK DGESDD uses BLAS-3 internally
                X = np.ascontiguousarray(unit_rows.T)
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
        src = np.sign(ch.data) if use_1bit else ch.data
        u, nv = zero_mean_unit_norm(src)
        if nv > NORM_ZERO_FLOOR:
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
        s_norm = s / max(float(s[0]), NORM_ZERO_FLOOR)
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
    use_1bit: bool,
    log: logging.Logger,
) -> SubspaceBasis:
    ''' Exact Harris (2006) / EQcorrscan ``multiplex=True`` joint-network SVD basis. '''
    ch_mats = [aligned.get(ch.scnl) for ch in ch_list]
    has_all_aligned = all(
        (m is not None and m.ndim == 2 and m.shape[0] >= 2) for m in ch_mats
    )

    if has_all_aligned:
        n_ev = min(int(m.shape[0]) for m in ch_mats)  # type: ignore[union-attr]
        lengths = [min(ch.npts, int(m.shape[1])) for ch, m in zip(ch_list, ch_mats)]  # type: ignore[union-attr]
        # Vectorized per-channel demeaning across all n_ev events, then horizontal concat
        ch_blocks = []
        for m, L in zip(ch_mats, lengths):
            blk = np.asarray(m[:n_ev, :L], dtype=np.float64)  # type: ignore[index]
            blk = np.where(np.isfinite(blk), blk, 0.0)
            if use_1bit:
                blk = np.sign(blk)
            blk = blk - np.mean(blk, axis=1, keepdims=True)
            ch_blocks.append(blk)
        joint_mat = np.hstack(ch_blocks)  # (n_ev, sum(L))
        norms = np.linalg.norm(joint_mat, axis=1)
        good = norms > NORM_ZERO_FLOOR
        if int(np.count_nonzero(good)) >= 2:
            unit_rows = joint_mat[good] / norms[good, np.newaxis]
            X = np.ascontiguousarray(unit_rows.T)  # (sum(L), M_valid)
            U, s, _Vt = np.linalg.svd(X, full_matrices=False)
            k, e_cap = _select_rank(s, energy_threshold, max_dim)
            # Slice joint basis vectors back into per-channel blocks preserving joint norm
            basis_by_ch: Dict[Tuple[str, str, str, str], np.ndarray] = {}
            offset = 0
            for ch, L in zip(ch_list, lengths):
                block = np.ascontiguousarray(U[offset : offset + L, :k].T, dtype=np.float64)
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
                n_events_used=int(unit_rows.shape[0]),
            )

    # Rank-1 fallback: concatenate demeaned template channels and unit-normalize jointly
    blocks = []
    for ch in ch_list:
        seg = np.where(np.isfinite(ch.data), ch.data, 0.0)
        if use_1bit:
            seg = np.sign(seg)
        seg = seg - np.mean(seg)
        blocks.append(seg)
    vec = np.concatenate(blocks)
    nv = float(np.linalg.norm(vec))
    basis_by_ch = {}
    if nv > NORM_ZERO_FLOOR:
        vec = vec / nv
        offset = 0
        for ch in ch_list:
            L = ch.npts
            basis_by_ch[ch.scnl] = np.ascontiguousarray(
                vec[offset : offset + L][np.newaxis, :], dtype=np.float64
            )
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
# Disjoint Time-Tile Workers for Subspace Scanning (per_channel & joint_network)
# ---------------------------------------------------------------------------

def _tile_sliding_var_and_shift(
    x_slice: np.ndarray,
    v_slice: np.ndarray,
    L: int,
    use_1bit: bool,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    ''' Compute tile-local DC-shifted ``xs``, ``var_sum``, and ``v_out`` (L2/L3-resident). '''
    in_len = int(x_slice.size)
    out_total = in_len - L + 1
    if out_total <= 0:
        return None
    all_v = bool(v_slice.all())
    if all_v:
        win_v = np.ones(out_total, dtype=bool)
        if use_1bit:
            xw = np.sign(x_slice)
            xs = xw - float(np.mean(xw))
        else:
            xs = x_slice - float(np.mean(x_slice))
    else:
        c_v = np.empty(in_len + 1, dtype=np.int32)
        c_v[0] = 0
        np.cumsum(v_slice.astype(np.int32), out=c_v[1:])
        n_v = int(c_v[-1])
        win_v = (c_v[L:] - c_v[:-L]) == L
        if n_v == 0 or not np.any(win_v):
            return None
        xs = np.where(v_slice, np.sign(x_slice) if use_1bit else x_slice, 0.0)
        xs -= float(np.sum(xs)) / float(n_v)
        xs[~v_slice] = 0.0

    cs = np.empty(in_len + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(xs, out=cs[1:])
    sx = cs[L:] - cs[:-L]

    sq = np.empty(in_len, dtype=np.float64)
    np.multiply(xs, xs, out=sq)
    cs[0] = 0.0
    np.cumsum(sq, out=cs[1:])
    var_sum = cs[L:] - cs[:-L]
    np.square(sx, out=sx)
    sx /= float(L)
    var_sum -= sx
    np.maximum(var_sum, 0.0, out=var_sum)
    v_out = win_v & (var_sum > VAR_ZERO_FLOOR)
    if not np.any(v_out):
        return None
    return xs, var_sum, v_out


def _run_subspace_per_channel_tile(
    g0: int,
    g1: int,
    ch_specs: Sequence[Dict[str, Any]],
    sum_z: np.ndarray,
    n_active: np.ndarray,
    per_ch_grid: Optional[Dict[Tuple[str, str, str, str], np.ndarray]],
    use_1bit: bool,
) -> None:
    ''' Disjoint time-tile worker for ``per_channel`` SVD subspace projection. '''
    tile_len = g1 - g0
    if tile_len <= 0:
        return
    loc_sum = np.zeros(tile_len, dtype=np.float64)
    loc_nact = np.zeros(tile_len, dtype=np.int16)

    for sp in ch_specs:
        x_raw: np.ndarray = sp['x_raw']
        proc_v: np.ndarray = sp['proc_valid']
        L: int = sp['L']
        nfft: int = sp['nfft']
        step: int = sp['step']
        U_conj: np.ndarray = sp['U_fft_conj']  # (k_c, nfreq)
        shift: int = sp['shift']
        scnl = sp['scnl']
        M_ch = x_raw.size - L + 1
        m_lo = max(0, g0 - shift)
        m_hi = min(M_ch, g1 - shift)
        if m_hi <= m_lo:
            continue

        out_total = m_hi - m_lo
        in_len = out_total + L - 1
        prep = _tile_sliding_var_and_shift(
            x_raw[m_lo : m_lo + in_len], proc_v[m_lo : m_lo + in_len], L, use_1bit
        )
        if prep is None:
            continue
        xs, var_sum, v_out = prep
        inv_var = np.zeros(out_total, dtype=np.float64)
        inv_var[v_out] = 1.0 / var_sum[v_out]

        prod = np.empty_like(U_conj)
        g_dst0 = m_lo + shift - g0
        pos = 0
        while pos < out_total:
            ol = min(step, out_total - pos)
            seg = xs[pos : pos + ol + L - 1]
            X_fft = rfft(seg, n=nfft, workers=1)
            np.multiply(U_conj, X_fft[np.newaxis, :], out=prod)
            conv = irfft(prod, n=nfft, axis=1, overwrite_x=True, workers=1)
            blk = conv[:, :ol]
            # z_c = clip(sum_m (dot_m)^2 / var_sum, 0, 1)
            z_blk = np.sum(blk * blk, axis=0)
            z_blk *= inv_var[pos : pos + ol]
            np.clip(z_blk, 0.0, 1.0, out=z_blk)
            v_blk = v_out[pos : pos + ol]
            d0 = g_dst0 + pos
            d1 = d0 + ol
            if v_blk.all():
                loc_sum[d0:d1] += z_blk
                loc_nact[d0:d1] += 1
                if per_ch_grid is not None:
                    per_ch_grid[scnl][g0 + d0 : g0 + d1] = z_blk
            else:
                loc_sum[d0:d1] += np.where(v_blk, z_blk, 0.0)
                loc_nact[d0:d1] += v_blk.astype(np.int16)
                if per_ch_grid is not None:
                    per_ch_grid[scnl][g0 + d0 : g0 + d1] = np.where(v_blk, z_blk, np.nan)
            pos += ol

    sum_z[g0:g1] += loc_sum
    n_active[g0:g1] += loc_nact


def _run_subspace_joint_tile(
    g0: int,
    g1: int,
    k_dim: int,
    ch_specs: Sequence[Dict[str, Any]],
    sum_dots: np.ndarray,
    sum_var: np.ndarray,
    n_active: np.ndarray,
    per_ch_grid: Optional[Dict[Tuple[str, str, str, str], np.ndarray]],
    use_1bit: bool,
) -> None:
    ''' Disjoint time-tile worker for ``joint_network`` Harris (2006) subspace. '''
    tile_len = g1 - g0
    if tile_len <= 0:
        return
    loc_dots = np.zeros((k_dim, tile_len), dtype=np.float64)
    loc_var = np.zeros(tile_len, dtype=np.float64)
    loc_nact = np.zeros(tile_len, dtype=np.int16)

    for sp in ch_specs:
        x_raw: np.ndarray = sp['x_raw']
        proc_v: np.ndarray = sp['proc_valid']
        L: int = sp['L']
        nfft: int = sp['nfft']
        step: int = sp['step']
        U_conj: np.ndarray = sp['U_fft_conj']  # (k_dim, nfreq)
        ch_u_norm2: float = sp['ch_u_norm2']
        shift: int = sp['shift']
        scnl = sp['scnl']
        M_ch = x_raw.size - L + 1
        m_lo = max(0, g0 - shift)
        m_hi = min(M_ch, g1 - shift)
        if m_hi <= m_lo:
            continue

        out_total = m_hi - m_lo
        in_len = out_total + L - 1
        prep = _tile_sliding_var_and_shift(
            x_raw[m_lo : m_lo + in_len], proc_v[m_lo : m_lo + in_len], L, use_1bit
        )
        if prep is None:
            continue
        xs, var_sum, v_out = prep

        prod = np.empty_like(U_conj)
        g_dst0 = m_lo + shift - g0
        pos = 0
        while pos < out_total:
            ol = min(step, out_total - pos)
            seg = xs[pos : pos + ol + L - 1]
            X_fft = rfft(seg, n=nfft, workers=1)
            np.multiply(U_conj, X_fft[np.newaxis, :], out=prod)
            conv = irfft(prod, n=nfft, axis=1, overwrite_x=True, workers=1)
            blk = conv[:, :ol]
            v_blk = v_out[pos : pos + ol]
            var_blk = var_sum[pos : pos + ol]
            d0 = g_dst0 + pos
            d1 = d0 + ol
            if v_blk.all():
                loc_dots[:, d0:d1] += blk
                loc_var[d0:d1] += var_blk
                loc_nact[d0:d1] += 1
                if per_ch_grid is not None:
                    denom = var_blk * max(ch_u_norm2, NORM_ZERO_FLOOR)
                    per_ch_grid[scnl][g0 + d0 : g0 + d1] = np.clip(
                        np.sum(blk * blk, axis=0) / np.maximum(denom, VAR_ZERO_FLOOR), 0.0, 1.0
                    )
            else:
                loc_dots[:, d0:d1] += np.where(v_blk[np.newaxis, :], blk, 0.0)
                loc_var[d0:d1] += np.where(v_blk, var_blk, 0.0)
                loc_nact[d0:d1] += v_blk.astype(np.int16)
                if per_ch_grid is not None:
                    denom = np.where(v_blk & (var_blk > VAR_ZERO_FLOOR), var_blk * max(ch_u_norm2, NORM_ZERO_FLOOR), np.nan)
                    per_ch_grid[scnl][g0 + d0 : g0 + d1] = np.clip(
                        np.sum(blk * blk, axis=0) / denom, 0.0, 1.0
                    )
            pos += ol

    sum_dots[:, g0:g1] += loc_dots
    sum_var[g0:g1] += loc_var
    n_active[g0:g1] += loc_nact


# ---------------------------------------------------------------------------
# Public Multi-Core Overlap-Save Subspace Scanner (scipy_fft)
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
    *,
    n_workers: int = 0,
    min_peak_amp: Optional[float] = None,
    max_peak_amp: Optional[float] = None,
    max_rel_amp_ratio: Optional[float] = None,
    amp_gate_stat: str = 'median',
    pre_amp_mask_mode: str = 'off',
    pre_amp_mask_limit: Optional[float] = None,
    pre_amp_mask_pad_sec: float = 0.5,
    keep_continuous_curves: bool = True,
    snippet_out_by_tid: Optional[Dict[str, List[Tuple[float, Dict[str, Any], Dict[Tuple[str, str, str, str], np.ndarray]]]]] = None,
    max_snippet_channels: int = 6,
    skip_scale_check: bool = False,
) -> Dict[str, TemplateScanResult]:
    ''' Run multi-core time-tiled overlap-save SVD Subspace Detection across
    ``template_bank`` in either ``per_channel`` or ``joint_network`` mode.
    '''
    _log = log or logger
    agg = str(subspace_aggregation or 'per_channel').strip().lower()
    if agg not in ('per_channel', 'joint_network'):
        agg = 'per_channel'

    results: Dict[str, TemplateScanResult] = {}
    if stream is None or len(stream) == 0 or len(template_bank) == 0:
        return results

    req_w = workers if (workers is not None and int(n_workers or 0) == 0) else n_workers
    eff_w = resolve_num_workers(req_w)

    # 1. Single stream merge + parallel physical raw_amp_cache preparation
    merged_stream = merge_continuous_stream(stream)
    pf_mode = str(pre_filter_mode or 'none').strip().lower()
    mask_mode = str(pre_amp_mask_mode or 'off').strip().lower()
    mask_lim = parse_optional_float(pre_amp_mask_limit, field_name='pre_amp_mask_limit')

    matched_entries: List[Dict[str, Any]] = []
    prep_tasks_map: Dict[Any, Tuple[Any, Trace, Optional[float], str, float, float]] = {}

    for entry in template_bank.entries:
        matched = match_template_channels_to_stream(
            entry.channels,
            merged_stream,
            ignore_network_location=ignore_network_location,
            pre_merged=True,
            log=_log,
        )
        eff_min_ch = max(1, min(int(min_chans_active), len(entry.channels)))
        if len(matched) < eff_min_ch:
            continue

        efmin, efmax = float(fmin or 0.0), float(fmax or 0.0)
        if pf_mode == 'template_band' and entry.fmin > 0.0 and entry.fmax > entry.fmin:
            efmin, efmax = float(entry.fmin), float(entry.fmax)

        net_sr = float(max(tch.sampling_rate for tch, _ in matched))
        grid_t0 = min(UTCDateTime(tr.stats.starttime) for _, tr in matched)
        grid_t1 = max(UTCDateTime(tr.stats.endtime) for _, tr in matched)
        grid_n = int(round(float(grid_t1 - grid_t0) * net_sr)) + 1
        if grid_n < 4:
            continue

        trace_key_map: Dict[Tuple[str, str, str, str], Any] = {}
        for tch, tr in matched:
            tr_scnl = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
            ckey = (tr_scnl, round(float(tch.sampling_rate), 4), round(efmin, 4), round(efmax, 4))
            trace_key_map[tch.scnl] = ckey
            if ckey not in prep_tasks_map:
                prep_tasks_map[ckey] = (ckey, tr, tch.sampling_rate, pf_mode, efmin, efmax)

        matched_entries.append({
            'entry': entry,
            'matched': matched,
            'eff_min_ch': eff_min_ch,
            'net_sr': net_sr,
            'grid_t0': grid_t0,
            'grid_n': grid_n,
            'trace_key_map': trace_key_map,
        })

    if not matched_entries:
        return results

    raw_amp_cache = prepare_traces_parallel(list(prep_tasks_map.values()), n_workers=eff_w)
    if not skip_scale_check:
        check_amplitude_scale_mismatch(raw_amp_cache, template_bank, log=_log)

    want_per_ch = bool(return_per_channel and keep_continuous_curves)

    # 2. Scan each template using time-tiled multi-core overlap-save projection
    for info in matched_entries:
        entry: TemplateBankEntry = info['entry']
        matched: List[Tuple[TemplateChannel, Trace]] = info['matched']
        eff_min_ch: int = info['eff_min_ch']
        net_sr: float = info['net_sr']
        grid_t0: UTCDateTime = info['grid_t0']
        grid_n: int = info['grid_n']
        trace_key_map = info['trace_key_map']

        matched_tchs = [tch for tch, _ in matched]
        # Build physical SVD basis (for unbiased coherent amplitude) and optional 1-bit basis
        phys_basis = build_subspace_basis(
            entry=entry,
            aggregation=agg,
            energy_threshold=subspace_energy_threshold,
            max_dim=subspace_max_dim,
            channels_subset=matched_tchs,
            use_1bit=False,
            log=_log,
        )
        if use_1bit:
            corr_basis = build_subspace_basis(
                entry=entry,
                aggregation=agg,
                energy_threshold=subspace_energy_threshold,
                max_dim=subspace_max_dim,
                channels_subset=matched_tchs,
                use_1bit=True,
                log=_log,
            )
        else:
            corr_basis = phys_basis

        if basis_cache is not None:
            basis_cache[entry.template_id] = corr_basis
        if corr_basis.dimension <= 0 or not corr_basis.basis_by_ch:
            continue

        # Compute Strategy B boolean masks per channel (parallel when active & large)
        proc_valid_map: Dict[Tuple[str, str, str, str], np.ndarray] = {}
        if mask_mode != 'off' and mask_lim is not None:
            def _mk_mask(pair):
                tch_m, _tr_m = pair
                ck = trace_key_map[tch_m.scnl]
                d_r, b_v, _t0_r, s_r = raw_amp_cache[ck]
                return tch_m.scnl, compute_pre_amplitude_mask(
                    d_r, b_v, mode=mask_mode, limit=mask_lim,
                    ref_amp=float(tch_m.ref_amp), sr=s_r,
                    pad_sec=pre_amp_mask_pad_sec, label=tch_m.scnl_str, log=_log,
                )
            if eff_w > 1 and len(matched) >= 2 and grid_n >= TILE_MIN_GRID_SAMPLES:
                with ThreadPoolExecutor(max_workers=min(eff_w, len(matched))) as ex:
                    proc_valid_map = dict(ex.map(_mk_mask, matched))
            else:
                proc_valid_map = dict(_mk_mask(p) for p in matched)
        else:
            for tch, _tr in matched:
                proc_valid_map[tch.scnl] = raw_amp_cache[trace_key_map[tch.scnl]][1]

        n_active = np.zeros(grid_n, dtype=np.int16)
        per_ch_grid: Dict[Tuple[str, str, str, str], np.ndarray] = {}
        if want_per_ch:
            for tch, _ in matched:
                if tch.scnl in corr_basis.basis_by_ch:
                    per_ch_grid[tch.scnl] = np.full(grid_n, np.nan, dtype=np.float64)

        # Prepare uniform-rate tile specs vs heterogeneous-rate fallback channels
        uniform_specs: List[Dict[str, Any]] = []
        hetero_chs: List[Tuple[TemplateChannel, np.ndarray]] = []
        max_L = 2
        for tch, _tr in matched:
            u_mat = corr_basis.basis_by_ch.get(tch.scnl)
            if u_mat is None or u_mat.shape[0] == 0:
                continue
            if agg == 'joint_network' and u_mat.shape[0] != corr_basis.dimension:
                continue
            ckey = trace_key_map[tch.scnl]
            x_raw, _b_v, t0_r, sr_r = raw_amp_cache[ckey]
            if abs(sr_r - net_sr) < 1e-4:
                L = int(u_mat.shape[1])
                max_L = max(max_L, L)
                nfft_c = int(next_fast_len(max(int(fft_len), 2 * L)))
                step_c = nfft_c - L + 1
                u_zm = u_mat - np.mean(u_mat, axis=1, keepdims=True)
                onset_t0 = t0_r + (tch.pre_sec - tch.moveout_sec)
                uniform_specs.append({
                    'x_raw': x_raw,
                    'proc_valid': proc_valid_map[tch.scnl],
                    'L': L,
                    'nfft': nfft_c,
                    'step': step_c,
                    'U_fft_conj': np.conj(rfft(u_zm, n=nfft_c, axis=1, workers=1)),
                    'ch_u_norm2': float(np.sum(u_zm * u_zm)),
                    'shift': int(round(float(onset_t0 - grid_t0) * net_sr)),
                    'scnl': tch.scnl,
                })
            else:
                hetero_chs.append((tch, u_mat))

        ref_nfft = int(next_fast_len(max(int(fft_len), 2 * max_L)))
        ref_step = max(1, ref_nfft - max_L + 1)
        tile_out = max(ref_step, DEFAULT_TILE_FRAMES * ref_step)
        tiles = [(p, min(grid_n, p + tile_out)) for p in range(0, grid_n, tile_out)]
        use_pool = (eff_w > 1 and len(tiles) >= 2 and grid_n >= TILE_MIN_GRID_SAMPLES)

        if agg == 'per_channel':
            sum_z = np.zeros(grid_n, dtype=np.float64)
            if uniform_specs:
                if use_pool:
                    with ThreadPoolExecutor(max_workers=min(eff_w, len(tiles))) as ex:
                        futs = [
                            ex.submit(
                                _run_subspace_per_channel_tile,
                                g0, g1, uniform_specs, sum_z, n_active,
                                per_ch_grid if want_per_ch else None, use_1bit,
                            )
                            for g0, g1 in tiles
                        ]
                        for fut in futs:
                            fut.result()
                else:
                    for g0, g1 in tiles:
                        _run_subspace_per_channel_tile(
                            g0, g1, uniform_specs, sum_z, n_active,
                            per_ch_grid if want_per_ch else None, use_1bit,
                        )

            for tch, u_mat in hetero_chs:
                ckey = trace_key_map[tch.scnl]
                x_raw, _b_v, t0_r, sr_r = raw_amp_cache[ckey]
                proc_v = proc_valid_map[tch.scnl]
                x_corr = np.where(proc_v, np.sign(x_raw), 0.0) if use_1bit else x_raw
                ncc_k, v_out = overlap_save_ncc_batch(
                    x_corr, proc_v, u_mat, fft_len=fft_len, workers=eff_w
                )
                if v_out.size == 0:
                    continue
                z_ch = np.where(v_out, np.clip(np.sum(ncc_k * ncc_k, axis=0), 0.0, 1.0), np.nan)
                onset_t0 = t0_r + (tch.pre_sec - tch.moveout_sec)
                accumulate_channel_series_to_grid(
                    sum_z, n_active, z_ch, v_out, onset_t0, sr_r,
                    grid_t0, net_sr, grid_n,
                    per_ch_dest=per_ch_grid[tch.scnl] if want_per_ch else None,
                )

            net_score = np.where(
                n_active >= eff_min_ch,
                np.clip(sum_z / np.maximum(n_active, 1), 0.0, 1.0),
                np.nan,
            )
            del sum_z

        else:
            # Exact Harris (2006) / EQcorrscan multiplex=True joint-network projection
            k_dim = corr_basis.dimension
            sum_dots = np.zeros((k_dim, grid_n), dtype=np.float64)
            sum_var = np.zeros(grid_n, dtype=np.float64)
            if uniform_specs:
                if use_pool:
                    with ThreadPoolExecutor(max_workers=min(eff_w, len(tiles))) as ex:
                        futs = [
                            ex.submit(
                                _run_subspace_joint_tile,
                                g0, g1, k_dim, uniform_specs, sum_dots, sum_var,
                                n_active, per_ch_grid if want_per_ch else None, use_1bit,
                            )
                            for g0, g1 in tiles
                        ]
                        for fut in futs:
                            fut.result()
                else:
                    for g0, g1 in tiles:
                        _run_subspace_joint_tile(
                            g0, g1, k_dim, uniform_specs, sum_dots, sum_var,
                            n_active, per_ch_grid if want_per_ch else None, use_1bit,
                        )

            for tch, u_block in hetero_chs:
                ckey = trace_key_map[tch.scnl]
                x_raw, _b_v, t0_r, sr_r = raw_amp_cache[ckey]
                proc_v = proc_valid_map[tch.scnl]
                x_corr = np.where(proc_v, np.sign(x_raw), 0.0) if use_1bit else x_raw
                dots_k, var_sum, v_out = overlap_save_dot_and_var_batch(
                    x_corr, proc_v, u_block, fft_len=fft_len, workers=eff_w
                )
                if v_out.size == 0:
                    continue
                onset_t0 = t0_r + (tch.pre_sec - tch.moveout_sec)
                al_var, al_ok = align_channel_series_to_grid(
                    var_sum, v_out, onset_t0, sr_r, grid_t0, net_sr, grid_n
                )
                sum_var += np.where(al_ok, al_var, 0.0)
                n_active += al_ok.astype(np.int16)

                ch_dot_sq = np.zeros(grid_n, dtype=np.float64) if want_per_ch else None
                for m_idx in range(k_dim):
                    al_d, al_dok = align_channel_series_to_grid(
                        dots_k[m_idx], v_out, onset_t0, sr_r, grid_t0, net_sr, grid_n
                    )
                    mask_m = al_ok & al_dok
                    sum_dots[m_idx] += np.where(mask_m, al_d, 0.0)
                    if ch_dot_sq is not None:
                        ch_dot_sq += np.where(mask_m, al_d * al_d, 0.0)
                if ch_dot_sq is not None:
                    ch_u_norm2 = float(np.sum(u_block * u_block))
                    denom_ch = np.where(
                        al_ok & (al_var > VAR_ZERO_FLOOR),
                        al_var * max(ch_u_norm2, NORM_ZERO_FLOOR),
                        np.nan,
                    )
                    per_ch_grid[tch.scnl] = np.clip(ch_dot_sq / denom_ch, 0.0, 1.0)

            num = np.sum(sum_dots * sum_dots, axis=0)
            valid_net = (n_active >= eff_min_ch) & (sum_var > VAR_ZERO_FLOOR)
            net_score = np.where(
                valid_net,
                np.clip(num / np.where(valid_net, sum_var, 1.0), 0.0, 1.0),
                np.nan,
            )
            del sum_dots, sum_var, num

        snip_chs = (
            [c.scnl for c in entry.channels[:max_snippet_channels]]
            if snippet_out_by_tid is not None
            else None
        )
        local_snips: Optional[List[Any]] = [] if snippet_out_by_tid is not None else None

        med, mad, thr, dets, n_rej = extract_detections_from_score(
            entry=entry,
            detection_mode='subspace',
            backend='scipy_fft',
            grid_t0=grid_t0,
            grid_sr=net_sr,
            score=net_score,
            n_active=n_active,
            per_ch_grid=per_ch_grid if want_per_ch else {},
            matched_pairs=matched,
            raw_trace_cache=raw_amp_cache,
            threshold_mode=threshold_mode,
            mad_multiplier=mad_multiplier,
            min_score_floor=min_score_floor,
            trig_int_sec=trig_int_sec,
            known_event_tol_sec=known_event_tol_sec,
            ownership_limits=ownership_limits,
            trace_key_map=trace_key_map,
            proc_valid_map=proc_valid_map,
            min_peak_amp=min_peak_amp,
            max_peak_amp=max_peak_amp,
            max_rel_amp_ratio=max_rel_amp_ratio,
            amp_gate_stat=amp_gate_stat,
            phys_basis=phys_basis,
            corr_basis=corr_basis,
            subspace_aggregation=agg,
            use_1bit=use_1bit,
            snippet_channels=snip_chs,
            snippet_out=local_snips,
            return_amp_rejected=True,
        )

        if snippet_out_by_tid is not None and local_snips:
            snippet_out_by_tid.setdefault(entry.template_id, []).extend(local_snips)

        results[entry.template_id] = TemplateScanResult(
            template_id=entry.template_id,
            detection_mode='subspace',
            backend='scipy_fft',
            grid_starttime=grid_t0,
            grid_sr=net_sr,
            network_score=net_score if keep_continuous_curves else np.zeros(0, dtype=np.float64),
            n_chans_active=n_active.astype(np.int32) if keep_continuous_curves else np.zeros(0, dtype=np.int32),
            per_channel_scores=per_ch_grid if want_per_ch else {},
            median_score=med,
            mad_score=mad,
            threshold_used=thr,
            detections=dets,
            n_chans_matched=len(matched),
            n_chans_template=len(entry.channels),
            subspace_dim=corr_basis.dimension,
            energy_captured=corr_basis.energy_captured,
            n_amp_rejected=n_rej,
        )

    return results
