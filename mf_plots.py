# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Strictly headless OO Matplotlib diagnostic plotting for ``psysmon_matchfilter``.

Backend Isolation Rule
----------------------
NEVER imports ``matplotlib.pyplot`` (instantiates ``Figure`` + ``FigureCanvasAgg``
directly and calls ``fig.clear()`` after writing PNGs) so headless looper runs
never mutate pSysmon's interactive wxPython ``WXAgg`` backend or leak figure memory.

v0.2.0 Vectorization & Diagnostic Upgrades
------------------------------------------
- Vectorized ``_utc_to_mpl_dates`` using a precomputed Unix epoch offset
  (``epoch_offset + ts / 86400.0``), ~50x faster on 100k-event stick-slip swarms
  and immune to Matplotlib epoch-convention changes.
- Single-pass O(M) template grouping in ``plot_detection_timeline`` (replacing
  O(T * M) repeated list scans) plus optional translucent burst-episode shading
  bands (``axvspan``) when ``mf_burst_episodes.csv`` clustering is enabled.
- Physical template waveform display (``phys_unit_norm_data``) and physical
  ``amp=<median_peak_amp>`` labels on ``plot_top_detection_overlays``.
- Nanometric ``NORM_ZERO_FLOOR`` (1e-18) / ``VAR_ZERO_FLOOR`` (1e-36) scaling
  guards so restituted ``m/s`` templates render cleanly.
'''

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import AutoDateFormatter, AutoDateLocator, date2num
from matplotlib.figure import Figure
from obspy import UTCDateTime

from .mf_subspace import SubspaceBasis
from .mf_templates import TemplateBank, TemplateBankEntry
from .mf_utils import NORM_ZERO_FLOOR

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')

_VAR_FLOOR = 1e-36
_UNIX_EPOCH_MPL = float(date2num(datetime(1970, 1, 1, tzinfo=timezone.utc)))

_PALETTE = [
    '#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd',
    '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#7f7f7f',
]


def _save_fig(fig: Figure, out_path: str, dpi: int = 150) -> str:
    ''' Render OO ``Figure`` to PNG via ``FigureCanvasAgg`` and release artists. '''
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    fig.tight_layout()
    canvas.print_png(out_path)
    fig.clear()
    return out_path


def _utc_to_mpl_dates(timestamps: Sequence[float]) -> np.ndarray:
    ''' Vectorized conversion from POSIX UTC seconds to Matplotlib date numbers. '''
    arr = np.asarray(timestamps, dtype=np.float64)
    return _UNIX_EPOCH_MPL + arr / 86400.0


def _extract_ts(det: Dict[str, Any]) -> float:
    ts = det.get('detection_timestamp')
    if ts is not None:
        return float(ts)
    return float(UTCDateTime(det['detection_time_utc']).timestamp)


# ---------------------------------------------------------------------------
# 1. Detection Timeline + Cumulative Curve (+ Optional Episode Shading)
# ---------------------------------------------------------------------------

def plot_detection_timeline(
    detections: Sequence[Dict[str, Any]],
    out_path: str,
    title: str = 'Matched-Filter Detection Timeline',
    episodes: Optional[Sequence[Dict[str, Any]]] = None,
) -> Optional[str]:
    ''' Render 2-panel timeline (scores vs UTC + cumulative total/new counts),
    optionally shading detected burst/swarm episode intervals.
    '''
    if not detections:
        return None

    fig = Figure(figsize=(12, 6), dpi=150)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)

    # Optional burst/episode translucent highlight spans underneath scatter points
    if episodes:
        for i_ep, ep in enumerate(episodes):
            try:
                t0_m = _UNIX_EPOCH_MPL + float(UTCDateTime(ep['start_time_utc']).timestamp) / 86400.0
                t1_m = _UNIX_EPOCH_MPL + float(UTCDateTime(ep['end_time_utc']).timestamp) / 86400.0
                lbl = f'Episodes ({len(episodes)})' if i_ep == 0 else None
                ax1.axvspan(t0_m, t1_m, color='#ffb703', alpha=0.14, zorder=0, label=lbl)
                ax2.axvspan(t0_m, t1_m, color='#ffb703', alpha=0.14, zorder=0)
            except Exception:
                continue

    # Single-pass O(M) grouping by template_id (avoids O(T * M) scans)
    by_tid: Dict[str, List[Dict[str, Any]]] = {}
    for d in detections:
        by_tid.setdefault(str(d['template_id']), []).append(d)

    tids = sorted(by_tid.keys())
    color_map = {tid: _PALETTE[i % len(_PALETTE)] for i, tid in enumerate(tids)}

    for tid in tids:
        sub = by_tid[tid]
        sub_new = [d for d in sub if not bool(d.get('is_known_event', False))]
        sub_known = [d for d in sub if bool(d.get('is_known_event', False))]
        col = color_map[tid]
        if sub_new:
            ts = _utc_to_mpl_dates([_extract_ts(d) for d in sub_new])
            sc = [float(d['score']) for d in sub_new]
            ax1.scatter(ts, sc, s=26, color=col, alpha=0.85, marker='o', label=f'{tid} (new: {len(sub_new)})')
        if sub_known:
            ts = _utc_to_mpl_dates([_extract_ts(d) for d in sub_known])
            sc = [float(d['score']) for d in sub_known]
            ax1.scatter(
                ts, sc, s=34, facecolors='none', edgecolors=col, linewidths=1.2,
                marker='s', label=f'{tid} (known: {len(sub_known)})',
            )

    ax1.set_ylabel('Detection Score')
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    if len(tids) <= 8:
        ax1.legend(loc='upper right', fontsize=8, ncol=2)

    # Cumulative curves (sorted chronologically)
    ordered = sorted(detections, key=_extract_ts)
    all_ts = _utc_to_mpl_dates([_extract_ts(d) for d in ordered])
    cum_all = np.arange(1, len(ordered) + 1)
    ax2.step(all_ts, cum_all, where='post', color='#1f77b4', lw=1.8, label=f'All ({len(ordered)})')

    new_only = [d for d in ordered if not bool(d.get('is_known_event', False))]
    if new_only:
        new_ts = _utc_to_mpl_dates([_extract_ts(d) for d in new_only])
        cum_new = np.arange(1, len(new_only) + 1)
        ax2.step(new_ts, cum_new, where='post', color='#d62728', lw=1.6, linestyle='--', label=f'New ({len(new_only)})')

    locator = AutoDateLocator()
    ax2.xaxis.set_major_locator(locator)
    ax2.xaxis.set_major_formatter(AutoDateFormatter(locator))
    fig.autofmt_xdate()
    ax2.set_ylabel('Cumulative Detections')
    ax2.set_xlabel('UTC Time')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=9)

    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# 2. Score & MAD / dML Histograms
# ---------------------------------------------------------------------------

def plot_score_histogram(
    detections: Sequence[Dict[str, Any]],
    out_path: str,
    title: str = 'Detection Score & Relative Magnitude Distribution',
) -> Optional[str]:
    ''' Render 2-panel histogram: score (left) and relative magnitude / MAD (right). '''
    if not detections:
        return None

    fig = Figure(figsize=(11, 4.5), dpi=150)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    new_sc = [float(d['score']) for d in detections if not bool(d.get('is_known_event', False))]
    known_sc = [float(d['score']) for d in detections if bool(d.get('is_known_event', False))]

    bins = np.linspace(0.0, 1.0, 26)
    if new_sc:
        ax1.hist(new_sc, bins=bins, color='#d62728', alpha=0.70, label=f'New ({len(new_sc)})')
    if known_sc:
        ax1.hist(known_sc, bins=bins, color='#1f77b4', alpha=0.55, label=f'Known ({len(known_sc)})')
    ax1.set_xlabel('Detection Score')
    ax1.set_ylabel('Count')
    ax1.set_title('Score Distribution')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    dmls = [float(d['delta_ml']) for d in detections if np.isfinite(d.get('delta_ml', np.nan))]
    mads = [float(d['mad_ratio']) for d in detections if np.isfinite(d.get('mad_ratio', np.nan))]
    if dmls:
        ax2.hist(dmls, bins=20, color='#2ca02c', alpha=0.75)
        ax2.axvline(0.0, color='k', linestyle='--', lw=1.0, label='Template amp (dML=0)')
        ax2.set_xlabel('Relative Magnitude (delta-ML)')
        ax2.set_ylabel('Count')
        ax2.set_title('Relative Magnitude (dML)')
        ax2.legend(fontsize=8)
    elif mads:
        ax2.hist(mads, bins=20, color='#9467bd', alpha=0.75)
        ax2.set_xlabel('MAD Ratio')
        ax2.set_ylabel('Count')
        ax2.set_title('MAD Ratio Distribution')
    else:
        ax2.text(0.5, 0.5, 'No finite dML / MAD values', ha='center', va='center', transform=ax2.transAxes)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=11)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# 3. Template Bank Waveforms + SVD Singular-Value Energy Scree
# ---------------------------------------------------------------------------

def plot_templates_summary(
    template_bank: TemplateBank,
    out_path: str,
    basis_map: Optional[Dict[str, SubspaceBasis]] = None,
    energy_threshold: float = 0.90,
) -> Optional[str]:
    ''' Plot representative physical waveforms for up to 12 templates + SVD scree. '''
    if len(template_bank) == 0:
        return None

    show_entries = template_bank.entries[:12]
    has_svd = bool(
        basis_map and any(
            (b.singular_values.size > 1) for b in basis_map.values()
        )
    )

    fig = Figure(figsize=(12 if has_svd else 8, max(3.5, 0.9 * len(show_entries) + 1.2)), dpi=150)
    ax_wf = fig.add_subplot(1, 2, 1) if has_svd else fig.add_subplot(1, 1, 1)

    for idx, entry in enumerate(show_entries):
        ch = entry.channels[0]
        t_axis = np.arange(ch.npts, dtype=np.float64) / ch.sampling_rate - ch.pre_sec
        wf = ch.phys_unit_norm_data if ch.phys_unit_norm_data is not None else ch.unit_norm_data
        peak = float(np.max(np.abs(wf))) if (wf is not None and wf.size) else 1.0
        wf_scaled = wf / max(peak, NORM_ZERO_FLOOR) * 0.42
        col = _PALETTE[idx % len(_PALETTE)]
        ax_wf.plot(t_axis, wf_scaled + idx, color=col, lw=0.9)
        ax_wf.text(
            t_axis[0] if t_axis.size else 0.0,
            idx + 0.28,
            f"{entry.template_id} ({ch.station}.{ch.channel}, {len(entry.channels)} ch)",
            fontsize=7.5,
            color=col,
        )

    ax_wf.axvline(0.0, color='k', linestyle=':', lw=0.9, alpha=0.6)
    ax_wf.set_yticks([])
    ax_wf.set_xlabel('Time relative to template reference [s]')
    ax_wf.set_title(f'Loaded Templates (showing {len(show_entries)}/{len(template_bank)})')
    ax_wf.grid(True, axis='x', alpha=0.3)

    if has_svd and basis_map:
        ax_svd = fig.add_subplot(1, 2, 2)
        for idx, entry in enumerate(show_entries):
            b = basis_map.get(entry.template_id)
            if b is None or b.singular_values.size < 2:
                continue
            e = b.singular_values ** 2
            cum = np.cumsum(e) / max(float(np.sum(e)), _VAR_FLOOR)
            ranks = np.arange(1, cum.size + 1)
            col = _PALETTE[idx % len(_PALETTE)]
            ax_svd.plot(ranks, cum, marker='o', markersize=3.5, color=col, lw=1.2,
                        label=f'{entry.template_id} (k={b.dimension})')
        ax_svd.axhline(float(energy_threshold), color='r', linestyle='--', lw=1.0,
                       label=f'threshold={energy_threshold:.2f}')
        ax_svd.set_ylim(0.0, 1.05)
        ax_svd.set_xlabel('Subspace Rank k')
        ax_svd.set_ylabel('Cumulative Fractional Energy')
        ax_svd.set_title('SVD Singular-Value Energy Scree')
        ax_svd.grid(True, alpha=0.3)
        ax_svd.legend(loc='lower right', fontsize=7.5)

    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# 4. Top-K Newly Discovered Detection Waveform Overlays
# ---------------------------------------------------------------------------

def plot_top_detection_overlays(
    entry: TemplateBankEntry,
    top_snippets: Sequence[Tuple[float, Dict[str, Any], Dict[Tuple[str, str, str, str], np.ndarray]]],
    out_dir: str,
    max_channels: int = 6,
) -> Optional[str]:
    ''' Plot top-K newly discovered detections overlaid against physical template
    channels, annotating score, UTC timestamp, physical ``amp``, and ``dML``.
    '''
    if not top_snippets:
        return None

    ordered = sorted(top_snippets, key=lambda item: float(item[0]), reverse=True)
    n_det = len(ordered)
    chs = entry.channels[:max_channels]
    n_ch = len(chs)
    if n_ch == 0:
        return None

    fig = Figure(figsize=(max(9.0, 2.8 * n_ch), max(3.5, 1.65 * n_det + 1.2)), dpi=140)
    for row_i, (_sc, det, snip_map) in enumerate(ordered):
        for col_i, ch in enumerate(chs):
            ax = fig.add_subplot(n_det, n_ch, row_i * n_ch + col_i + 1)
            t_axis = np.arange(ch.npts, dtype=np.float64) / ch.sampling_rate - ch.pre_sec
            tpl_wf = ch.phys_unit_norm_data if ch.phys_unit_norm_data is not None else ch.unit_norm_data
            tpl_peak = max(float(np.max(np.abs(tpl_wf))), NORM_ZERO_FLOOR)
            ax.plot(t_axis, tpl_wf / tpl_peak, color='0.30', lw=1.0, alpha=0.85, label='Template')

            seg = snip_map.get(ch.scnl)
            if seg is not None and seg.size >= 4:
                L = min(seg.size, ch.npts)
                seg_c = seg[:L] - np.mean(seg[:L])
                seg_p = max(float(np.max(np.abs(seg_c))), NORM_ZERO_FLOOR)
                ax.plot(t_axis[:L], seg_c / seg_p, color='#d62728', lw=0.85, alpha=0.80, label='Detection')

            if row_i == 0:
                ax.set_title(f"{ch.station}.{ch.channel}", fontsize=8.5)
            if col_i == 0:
                dml = det.get('delta_ml', np.nan)
                amp = det.get('median_peak_amp', np.nan)
                dml_s = f"dML={dml:+.2f}" if np.isfinite(dml) else ""
                amp_s = f"amp={amp:.2g}" if np.isfinite(amp) else ""
                meta_line = ' '.join(tok for tok in (amp_s, dml_s) if tok)
                ax.set_ylabel(
                    f"#{row_i + 1} s={float(det['score']):.2f}\n{str(det['detection_time_utc'])[5:19]}\n{meta_line}",
                    fontsize=7,
                )
            ax.set_ylim(-1.15, 1.15)
            ax.set_yticks([])
            if row_i < n_det - 1:
                ax.set_xticks([])
            else:
                ax.set_xlabel('t [s]', fontsize=7.5)
            ax.grid(True, axis='x', alpha=0.25)

    safe_tid = re.sub(r'[^A-Za-z0-9_\-]+', '_', entry.template_id).strip('_') or 'template'
    out_path = os.path.join(out_dir, f'mf_top_detections_{safe_tid}.png')
    fig.suptitle(f'Top {n_det} New Detections vs Template: {entry.template_id}', fontsize=10.5)
    return _save_fig(fig, out_path)
