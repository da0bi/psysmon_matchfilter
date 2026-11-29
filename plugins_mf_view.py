# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Interactive Matched-Filter & SVD Subspace ViewPlugin for pSysmon ``TraceDisplay``.

Shortcuts
---------
- ``CTRL+M`` : Toggle ``MatchedFilterView`` display strip
- ``ALT+M``  : Toggle ``MatchedFilterView`` scrollable preferences dock

Design, Performance & Safety Guarantees (v0.2.0)
------------------------------------------------
- **Backend Isolation**: ZERO ``redpy``, ``eqcorrscan``, or ``matplotlib.pyplot``
  imports (protects ``TraceDisplay``'s wxPython ``WXAgg`` backend even when
  reading REDPy ``*.h5`` databases directly via read-only PyTables).
- **Physical ``m/s`` Cache Accuracy**: ``compute_stream_fingerprint`` formats
  sample values and 64-point RMS in scientific notation (``:.6e``), eliminating
  stale cached curves when adjusting ``ProcessingStack`` bandpass filters on
  restituted ``m/s`` streams (< 5e-7). Template bank caching uses
  ``path_content_mtime`` so in-place template overwrites reload automatically.
- **Dense Stick-Slip Burst Rendering (< 20 ms)**: Replaces per-detection
  ``axes.axvline()`` loops with **3 vectorized ``axes.vlines()``
  ``LineCollection``s** (new, known, other) using ``get_xaxis_transform()`` so
  viewing 2,000+ rapid stick-slip detections never freezes pan/zoom.
- **O(1) ``MeasurePoint`` (``M``) Readout**: Uses direct index arithmetic
  ``round((x - t0) * sr)`` (~1 us) instead of scanning up to 8.64M timestamps.
- **Full Strategy A/B & ``n_workers`` Tuning**: Exposes physical amplitude limits
  (``TextEditPrefItem`` accepting both counts and scientific ``m/s``), Strategy B
  masking, ``n_workers`` core control, ``amp-rej`` HUD counter, and 1-click
  ``Export Preset JSON...`` for direct transfer to ``MatchedFilterDetectorNode``.
'''

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from obspy import Stream, UTCDateTime

import psysmon
import psysmon.core.preferences_manager as preferences_manager
from psysmon.core.plugins import ViewPlugin

from .mf_core import TemplateScanResult, scan_mfd_scipy
from .mf_subspace import scan_subspace_scipy
from .mf_templates import TemplateBank, load_template_bank
from .mf_utils import (
    build_scrolled_pref_panel,
    parse_optional_float,
    path_content_mtime,
    save_mf_preset,
    scnl_key,
)

if psysmon.wx_available:
    import wx
    from psysmon.artwork.icons import iconsBlack16 as icons
    import psysmon.gui.view.plotpanel as psy_plotpanel
    import psysmon.gui.view.viewnode as psy_viewnode

logger = logging.getLogger('psysmon.packages.psysmon_matchfilter')


# ---------------------------------------------------------------------------
# Pure Headless Helpers (Testable Without wxPython Event Loop)
# ---------------------------------------------------------------------------

def decimate_minmax_for_plot(
    times: np.ndarray,
    values: np.ndarray,
    max_points: int = 100000,
) -> Tuple[np.ndarray, np.ndarray]:
    ''' Peak-preserving min/max envelope decimation for smooth Matplotlib plotting. '''
    n = int(values.size)
    if n == 0 or n <= max_points:
        return times, values
    n_bins = max(1, max_points // 2)
    step = n // n_bins
    usable = n_bins * step
    t_mat = times[:usable].reshape(n_bins, step)
    v_mat = values[:usable].reshape(n_bins, step)
    with np.errstate(all='ignore'):
        v_min = np.nanmin(v_mat, axis=1)
        v_max = np.nanmax(v_mat, axis=1)
    t_out = np.empty(2 * n_bins, dtype=np.float64)
    v_out = np.empty(2 * n_bins, dtype=np.float64)
    t_out[0::2] = t_mat[:, 0]
    t_out[1::2] = t_mat[:, -1]
    v_out[0::2] = v_min
    v_out[1::2] = v_max
    return t_out, v_out


def compute_stream_fingerprint(stream: Optional[Stream]) -> Tuple[Any, ...]:
    ''' Fast scientific-notation fingerprint of ``procStream`` to invalidate cached
    score curves reliably on pan/zoom or ``ProcessingStack`` bandpass edits,
    even for nanometric restituted ``m/s`` streams (< 5e-7).
    '''
    if stream is None or len(stream) == 0:
        return ()
    sig = []
    for tr in stream:
        n = int(tr.stats.npts)
        raw = tr.data
        arr = np.ma.filled(raw, 0.0) if np.ma.isMaskedArray(raw) else np.asarray(raw)
        if n > 0:
            v0 = float(arr[0])
            vm = float(arr[n // 2])
            first = v0 if np.isfinite(v0) else 0.0
            mid = vm if np.isfinite(vm) else 0.0
            step = max(1, n // 64)
            sub = np.asarray(arr[::step], dtype=np.float64)
            fin = sub[np.isfinite(sub)]
            rms = float(np.sqrt(np.mean(fin * fin))) if fin.size else 0.0
        else:
            first, mid, rms = 0.0, 0.0, 0.0
        sig.append((
            tr.id,
            round(float(tr.stats.starttime.timestamp), 4),
            n,
            round(float(tr.stats.sampling_rate), 4),
            f"{first:.6e}",
            f"{mid:.6e}",
            f"{rms:.6e}",
        ))
    return tuple(sorted(sig))


def run_view_scan(
    stream: Stream,
    template_bank: TemplateBank,
    params: Dict[str, Any],
    selected_template: str = '',
    show_all_template_markers: bool = False,
) -> Tuple[Optional[TemplateScanResult], List[Dict[str, Any]]]:
    ''' Run fast ``scipy_fft`` scan for ``TraceDisplay`` view (primary template +
    optional markers from all templates), honoring Strategy A/B limits and ``n_workers``.

    Returns ``(primary_result, other_template_detections)``.
    '''
    if stream is None or len(stream) == 0 or len(template_bank) == 0:
        return None, []

    primary_entry = template_bank.by_id(selected_template) if selected_template else None
    if primary_entry is None:
        primary_entry = template_bank.entries[0]

    if show_all_template_markers:
        active_bank = template_bank
    else:
        active_bank = TemplateBank(entries=[primary_entry], source_path=template_bank.source_path)

    min_amp = parse_optional_float(params.get('min_peak_amp'), field_name='min_peak_amp')
    max_amp = parse_optional_float(params.get('max_peak_amp'), field_name='max_peak_amp')
    max_rel = parse_optional_float(params.get('max_rel_amp_ratio'), field_name='max_rel_amp_ratio')
    mask_lim = parse_optional_float(params.get('pre_amp_mask_limit'), field_name='pre_amp_mask_limit')

    common_kwargs = dict(
        threshold_mode=str(params.get('threshold_mode', 'mad_and_floor')),
        mad_multiplier=float(params.get('mad_multiplier', 8.0)),
        min_score_floor=float(params.get('min_score_floor', 0.35)),
        min_chans_active=int(params.get('min_chans_active', 2)),
        trig_int_sec=float(params.get('trig_int_sec', 5.0)),
        known_event_tol_sec=float(params.get('known_event_tol_sec', 2.0)),
        ignore_network_location=bool(params.get('ignore_network_location', False)),
        pre_filter_mode=str(params.get('pre_filter_mode', 'none')),
        fmin=float(params.get('fmin', 1.0)),
        fmax=float(params.get('fmax', 10.0)),
        use_1bit=bool(params.get('use_1bit', False)),
        fft_len=int(params.get('fft_len', 8192)),
        return_per_channel=True,
        keep_continuous_curves=True,
        n_workers=int(params.get('n_workers', 0)),
        min_peak_amp=min_amp,
        max_peak_amp=max_amp,
        max_rel_amp_ratio=max_rel,
        amp_gate_stat=str(params.get('amp_gate_stat', 'median')),
        pre_amp_mask_mode=str(params.get('pre_amp_mask_mode', 'off')),
        pre_amp_mask_limit=mask_lim,
        pre_amp_mask_pad_sec=float(params.get('pre_amp_mask_pad_sec', 0.5)),
    )

    mode = str(params.get('detection_mode', 'mfd')).strip().lower()
    if mode == 'subspace':
        res_map = scan_subspace_scipy(
            stream=stream,
            template_bank=active_bank,
            subspace_aggregation=str(params.get('subspace_aggregation', 'per_channel')),
            subspace_energy_threshold=float(params.get('subspace_energy_threshold', 0.90)),
            subspace_max_dim=int(params.get('subspace_max_dim', 5)),
            **common_kwargs,
        )
    else:
        res_map = scan_mfd_scipy(
            stream=stream,
            template_bank=active_bank,
            **common_kwargs,
        )

    primary_res = res_map.get(primary_entry.template_id)
    other_dets: List[Dict[str, Any]] = []
    if show_all_template_markers:
        for tid, r in res_map.items():
            if tid != primary_entry.template_id and r.detections:
                other_dets.extend(r.detections)

    return primary_res, other_dets


# ---------------------------------------------------------------------------
# TraceDisplay ViewPlugin & ViewNode (wxPython GUI)
# ---------------------------------------------------------------------------

if psysmon.wx_available:

    class MatchedFilterView(ViewPlugin):
        ''' Interactive ``TraceDisplay`` ViewPlugin for matched-filter & subspace tuning. '''
        nodeClass = 'TraceDisplay'

        def __init__(self):
            ViewPlugin.__init__(
                self,
                name='matched filter',
                category='view',
                tags=['matched filter', 'subspace', 'template', 'detection'],
            )
            self.logger = psysmon.get_logger(self)
            self.icons['active'] = (
                getattr(icons, 'waveform_icon_16', None)
                or getattr(icons, 'hand_pro_icon_16', None)
            )
            self.accelerator_string = 'CTRL+M'
            self.pref_accelerator_string = 'ALT+M'

            self._tpl_cache_key: Optional[Tuple[Any, ...]] = None
            self._tpl_bank: Optional[TemplateBank] = None
            self._scan_cache_key: Optional[Tuple[Any, ...]] = None
            self._scan_cache_val: Tuple[Optional[TemplateScanResult], List[Dict[str, Any]]] = (None, [])

            self._create_preferences()

        def _create_preferences(self) -> None:
            page = self.pref_manager.add_page('Preferences')

            # Group 1: Template Source
            tpl_grp = page.add_group('Templates')
            tpl_grp.add_item(preferences_manager.TextEditPrefItem(
                name='template_source_path',
                label='template file or folder',
                value='',
                tool_tip='Path to a template file (.mseed/.npz/.pkl/.h5) or directory (stacks/, mf_templates/, redpy/).',
            ))
            tpl_grp.add_item(preferences_manager.ActionItem(
                name='browse_file',
                label='Browse File...',
                mode='button',
                action=self.on_browse_file,
                tool_tip='Select a single template file (.mseed, .npz, .pkl, .h5, or mf_templates_index.csv).',
            ))
            tpl_grp.add_item(preferences_manager.ActionItem(
                name='browse_folder',
                label='Browse Folder...',
                mode='button',
                action=self.on_browse_folder,
                tool_tip='Select a template folder (psysmon_redpy stacks/, mf_templates/, or REDPy dir).',
            ))
            tpl_grp.add_item(preferences_manager.TextEditPrefItem(
                name='family_filter',
                label='family / template filter',
                value='all',
            ))
            tpl_grp.add_item(preferences_manager.TextEditPrefItem(
                name='selected_template',
                label='active template ID (blank=first)',
                value='',
                tool_tip='Template ID to display curve for (blank selects first loaded template).',
            ))
            tpl_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='crop_pre_sec',
                label='crop pre-ref [s] (0=full)',
                value=0.0,
                limit=(0.0, 300.0),
                increment=0.10,
                digits=2,
            ))
            tpl_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='crop_post_sec',
                label='crop post-ref [s] (0=full)',
                value=0.0,
                limit=(0.0, 600.0),
                increment=0.10,
                digits=2,
            ))
            tpl_grp.add_item(preferences_manager.CheckBoxPrefItem(
                name='ignore_network_location',
                label='ignore net/loc (match sta.cha)',
                value=False,
            ))

            # Group 2: Detection & Threshold
            det_grp = page.add_group('Detection & Threshold')
            det_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='detection_mode',
                label='mode',
                value='mfd',
                limit=('mfd', 'subspace'),
            ))
            det_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='threshold_mode',
                label='threshold mode',
                value='mad_and_floor',
                limit=('mad_and_floor', 'mad', 'fixed'),
            ))
            det_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='mad_multiplier',
                label='MAD multiplier (alpha)',
                value=8.0,
                limit=(0.5, 100.0),
                increment=0.5,
                digits=2,
            ))
            det_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='min_score_floor',
                label='min score floor',
                value=0.35,
                limit=(0.01, 1.0),
                increment=0.05,
                digits=3,
            ))
            det_grp.add_item(preferences_manager.IntegerSpinPrefItem(
                name='min_chans_active',
                label='min active channels',
                value=2,
                limit=(1, 200),
            ))
            det_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='trig_int_sec',
                label='min peak spacing [s]',
                value=5.0,
                limit=(0.05, 600.0),
                increment=0.10,
                digits=2,
            ))
            det_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='known_event_tol_sec',
                label='known-event tol [s]',
                value=2.0,
                limit=(0.0, 60.0),
                increment=0.5,
                digits=2,
            ))
            det_grp.add_item(preferences_manager.CheckBoxPrefItem(
                name='use_1bit',
                label='1-bit sign normalization',
                value=False,
            ))

            # Group 3: Amplitude & Transient Limits (Optional)
            amp_grp = page.add_group('Amplitude & Transient Limits')
            amp_grp.add_item(preferences_manager.TextEditPrefItem(
                name='max_peak_amp',
                label='max peak amp (0/blank=off)',
                value='',
                tool_tip='Strategy A upper ceiling (raw counts like 800 or physical m/s like 5e-6).',
            ))
            amp_grp.add_item(preferences_manager.TextEditPrefItem(
                name='min_peak_amp',
                label='min peak amp (0/blank=off)',
                value='',
                tool_tip='Optional Strategy A lower floor in stream units.',
            ))
            amp_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='max_rel_amp_ratio',
                label='max rel amp ratio (0=off)',
                value=0.0,
                limit=(0.0, 10000.0),
                increment=0.5,
                digits=2,
            ))
            amp_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='amp_gate_stat',
                label='amp gate stat',
                value='median',
                limit=('median', 'max'),
            ))
            amp_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='pre_amp_mask_mode',
                label='pre-mask mode (Strategy B)',
                value='off',
                limit=('off', 'abs_amp', 'rel_template'),
            ))
            amp_grp.add_item(preferences_manager.TextEditPrefItem(
                name='pre_amp_mask_limit',
                label='pre-mask limit (amp/factor)',
                value='',
            ))
            amp_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='pre_amp_mask_pad_sec',
                label='pre-mask pad [s]',
                value=0.5,
                limit=(0.0, 60.0),
                increment=0.10,
                digits=2,
            ))

            # Group 4: Subspace, Pre-Filter & Workers
            sub_grp = page.add_group('Subspace, Pre-Filter & Workers')
            sub_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='subspace_aggregation',
                label='subspace aggregation',
                value='per_channel',
                limit=('per_channel', 'joint_network'),
            ))
            sub_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='subspace_energy_threshold',
                label='SVD energy threshold',
                value=0.90,
                limit=(0.10, 1.00),
                increment=0.05,
                digits=2,
            ))
            sub_grp.add_item(preferences_manager.IntegerSpinPrefItem(
                name='subspace_max_dim',
                label='SVD max rank k',
                value=5,
                limit=(1, 50),
            ))
            sub_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='pre_filter_mode',
                label='stream pre-filter',
                value='none',
                limit=('none', 'template_band', 'manual'),
            ))
            sub_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='fmin',
                label='fmin [Hz]',
                value=1.0,
                limit=(0.0, 500.0),
                increment=0.5,
                digits=2,
            ))
            sub_grp.add_item(preferences_manager.FloatSpinPrefItem(
                name='fmax',
                label='fmax [Hz]',
                value=10.0,
                limit=(0.0, 1000.0),
                increment=0.5,
                digits=2,
            ))
            sub_grp.add_item(preferences_manager.IntegerSpinPrefItem(
                name='n_workers',
                label='worker threads (0=auto, max 4)',
                value=0,
                limit=(0, 64),
                tool_tip='Cores occupied on long TraceDisplay windows (>43 min); short windows run inline.',
            ))

            # Group 5: Display & Actions
            disp_grp = page.add_group('Display & Actions')
            disp_grp.add_item(preferences_manager.SingleChoicePrefItem(
                name='display_mode',
                label='curve display mode',
                value='network_and_channel',
                limit=('network_and_channel', 'network_only', 'channel_only'),
                tool_tip=(
                    'network_and_channel (default): Bold network score overlaid on subtle per-channel score.\n'
                    'network_only: Network score only.\n'
                    'channel_only: Individual channel score only.'
                ),
            ))
            disp_grp.add_item(preferences_manager.CheckBoxPrefItem(
                name='show_all_template_markers',
                label='show markers from all loaded templates',
                value=False,
                tool_tip='Unchecked (default) scans only active template for instant pan/zoom.',
            ))
            disp_grp.add_item(preferences_manager.ActionItem(
                name='refresh_view',
                label='Compute / Refresh',
                mode='button',
                action=self.on_refresh,
            ))
            disp_grp.add_item(preferences_manager.ActionItem(
                name='export_preset',
                label='Export Preset JSON...',
                mode='button',
                action=self.on_export_preset,
                tool_tip='Save current tuned settings to JSON for MatchedFilterDetectorNode.',
            ))

        def buildFoldPanel(self, parent):
            ''' Return a vertically scrollable PrefEditPanel so dock never clips. '''
            return build_scrolled_pref_panel(parent, self.pref_manager)

        def getViewClass(self):
            return MatchedFilterViewNode

        # ------------------------------------------------------------------
        # ActionItem Callbacks
        # ------------------------------------------------------------------

        def on_browse_file(self, event=None):
            wildcard = (
                "Template files (*.mseed;*.npz;*.pkl;*.h5;*.csv;*.sac)|"
                "*.mseed;*.npz;*.pkl;*.h5;*.csv;*.sac|All files (*.*)|*.*"
            )
            dlg = wx.FileDialog(
                self.parent,
                message="Select Template File",
                wildcard=wildcard,
                style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
            )
            try:
                if dlg.ShowModal() == wx.ID_OK:
                    self.pref_manager.set_value('template_source_path', dlg.GetPath())
                    self._invalidate_caches()
                    self.on_refresh()
            finally:
                dlg.Destroy()

        def on_browse_folder(self, event=None):
            dlg = wx.DirDialog(
                self.parent,
                message="Select Template Folder (stacks/, mf_templates/, or REDPy dir)",
                style=wx.DD_DEFAULT_STYLE | wx.DD_DIR_MUST_EXIST,
            )
            try:
                if dlg.ShowModal() == wx.ID_OK:
                    self.pref_manager.set_value('template_source_path', dlg.GetPath())
                    self._invalidate_caches()
                    self.on_refresh()
            finally:
                dlg.Destroy()

        def on_refresh(self, event=None):
            self._scan_cache_key = None
            if self.parent is not None and hasattr(self.parent, 'updateDisplay'):
                self.parent.updateDisplay()

        def on_export_preset(self, event=None):
            dlg = wx.FileDialog(
                self.parent,
                message="Save Matched-Filter Preset JSON",
                defaultFile="mf_preset.json",
                wildcard="JSON files (*.json)|*.json|All files (*.*)|*.*",
                style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
            )
            try:
                if dlg.ShowModal() == wx.ID_OK:
                    params = self._collect_params()
                    save_mf_preset(dlg.GetPath(), params)
                    self.logger.info("Exported matched-filter preset -> %s", dlg.GetPath())
            finally:
                dlg.Destroy()

        def _invalidate_caches(self):
            self._tpl_cache_key = None
            self._tpl_bank = None
            self._scan_cache_key = None

        def _collect_params(self) -> Dict[str, Any]:
            get = self.pref_manager.get_value
            return {
                'template_source_path': str(get('template_source_path') or '').strip(),
                'family_filter': str(get('family_filter') or 'all'),
                'selected_template': str(get('selected_template') or '').strip(),
                'crop_pre_sec': float(get('crop_pre_sec') or 0.0),
                'crop_post_sec': float(get('crop_post_sec') or 0.0),
                'ignore_network_location': bool(get('ignore_network_location')),
                'detection_mode': str(get('detection_mode') or 'mfd'),
                'threshold_mode': str(get('threshold_mode') or 'mad_and_floor'),
                'mad_multiplier': float(get('mad_multiplier') or 8.0),
                'min_score_floor': float(get('min_score_floor') or 0.35),
                'min_chans_active': int(get('min_chans_active') or 2),
                'trig_int_sec': float(get('trig_int_sec') or 5.0),
                'known_event_tol_sec': float(get('known_event_tol_sec') or 2.0),
                'use_1bit': bool(get('use_1bit')),
                'max_peak_amp': str(get('max_peak_amp') or '').strip(),
                'min_peak_amp': str(get('min_peak_amp') or '').strip(),
                'max_rel_amp_ratio': float(get('max_rel_amp_ratio') or 0.0),
                'amp_gate_stat': str(get('amp_gate_stat') or 'median'),
                'pre_amp_mask_mode': str(get('pre_amp_mask_mode') or 'off'),
                'pre_amp_mask_limit': str(get('pre_amp_mask_limit') or '').strip(),
                'pre_amp_mask_pad_sec': float(get('pre_amp_mask_pad_sec') or 0.5),
                'subspace_aggregation': str(get('subspace_aggregation') or 'per_channel'),
                'subspace_energy_threshold': float(get('subspace_energy_threshold') or 0.90),
                'subspace_max_dim': int(get('subspace_max_dim') or 5),
                'pre_filter_mode': str(get('pre_filter_mode') or 'none'),
                'fmin': float(get('fmin') or 1.0),
                'fmax': float(get('fmax') or 10.0),
                'n_workers': int(get('n_workers') or 0),
                'display_mode': str(get('display_mode') or 'network_and_channel'),
                'show_all_template_markers': bool(get('show_all_template_markers')),
                'backend': 'scipy_fft',
                'fft_len': 8192,
            }

        def _get_cached_template_bank(self, params: Dict[str, Any]) -> Optional[TemplateBank]:
            src = params['template_source_path']
            if not src or not os.path.exists(os.path.expanduser(src)):
                return None
            abs_src = os.path.abspath(os.path.expanduser(src))
            mtime = path_content_mtime(abs_src)
            key = (
                abs_src, mtime, params['family_filter'],
                params['crop_pre_sec'], params['crop_post_sec'], params['use_1bit'],
            )
            if self._tpl_cache_key != key or self._tpl_bank is None:
                try:
                    self._tpl_bank = load_template_bank(
                        source_path=abs_src,
                        family_filter=params['family_filter'],
                        crop_pre_sec=params['crop_pre_sec'],
                        crop_post_sec=params['crop_post_sec'],
                        use_1bit=params['use_1bit'],
                        log=self.logger,
                    )
                    self._tpl_cache_key = key
                    self._scan_cache_key = None
                except Exception as exc:
                    self.logger.error("MatchedFilterView: Failed loading templates from %s: %s", abs_src, exc)
                    self._tpl_bank = None
                    return None
            return self._tpl_bank

        # ------------------------------------------------------------------
        # TraceDisplay Plotting Lifecycle (camelCase plotStation convention)
        # ------------------------------------------------------------------

        def plot(self, displayManager, dataManager):
            self.plotStation(displayManager, dataManager, displayManager.showStations)

        def plotStation(self, displayManager, dataManager, station):
            all_channels = []
            for curStation in station:
                all_channels.extend(curStation.channels)
            self.plotChannel(displayManager, dataManager, all_channels)

        def plotChannel(self, displayManager, dataManager, channels):
            stream = getattr(dataManager, 'procStream', None)
            params = self._collect_params()
            bank = self._get_cached_template_bank(params)

            primary_res: Optional[TemplateScanResult] = None
            other_dets: List[Dict[str, Any]] = []

            if bank is not None and len(bank) > 0 and stream is not None and len(stream) > 0:
                fp = compute_stream_fingerprint(stream)
                scan_key = (
                    fp, self._tpl_cache_key,
                    params['selected_template'], params['show_all_template_markers'],
                    params['detection_mode'], params['threshold_mode'],
                    params['mad_multiplier'], params['min_score_floor'],
                    params['min_chans_active'], params['trig_int_sec'],
                    params['known_event_tol_sec'], params['ignore_network_location'],
                    params['max_peak_amp'], params['min_peak_amp'],
                    params['max_rel_amp_ratio'], params['amp_gate_stat'],
                    params['pre_amp_mask_mode'], params['pre_amp_mask_limit'],
                    params['pre_amp_mask_pad_sec'],
                    params['subspace_aggregation'], params['subspace_energy_threshold'],
                    params['subspace_max_dim'], params['pre_filter_mode'],
                    params['fmin'], params['fmax'], params['n_workers'],
                )
                if self._scan_cache_key != scan_key:
                    primary_res, other_dets = run_view_scan(
                        stream=stream,
                        template_bank=bank,
                        params=params,
                        selected_template=params['selected_template'],
                        show_all_template_markers=params['show_all_template_markers'],
                    )
                    self._scan_cache_key = scan_key
                    self._scan_cache_val = (primary_res, other_dets)
                else:
                    primary_res, other_dets = self._scan_cache_val

            t_left = displayManager.startTime.timestamp
            t_right = displayManager.endTime.timestamp
            display_mode = params['display_mode']
            floor_val = float(params['min_score_floor'])

            for curChannel in channels:
                # pSysmon convention: parent.location for getViewContainer,
                # parent.obspy_location for ObsPy stream / SCNL lookup
                views = displayManager.getViewContainer(
                    station=curChannel.parent.name,
                    channel=curChannel.name,
                    network=curChannel.parent.network,
                    location=curChannel.parent.location,
                    name=self.rid,
                )
                ch_scnl = scnl_key(
                    curChannel.parent.network,
                    curChannel.parent.name,
                    getattr(curChannel.parent, 'obspy_location', curChannel.parent.location),
                    curChannel.name,
                )

                for curView in views:
                    curView.plot_mf_result(
                        scan_result=primary_res,
                        other_detections=other_dets,
                        channel_scnl=ch_scnl,
                        display_mode=display_mode,
                        min_score_floor=floor_val,
                        ignore_network_location=params['ignore_network_location'],
                        status_hint='' if bank is not None else 'Set template file/folder in ALT+M dock',
                    )
                    curView.setXLimits(left=t_left, right=t_right)
                    curView.draw()


    class MatchedFilterViewNode(psy_viewnode.ViewNode):
        ''' Single-channel ``TraceDisplay`` ``ViewNode`` rendering score curves &
        vectorized ``vlines`` detection markers.
        '''

        def __init__(self, parent=None, id=wx.ID_ANY, parent_viewport=None, name=None, **kwargs):
            psy_viewnode.ViewNode.__init__(
                self,
                parent=parent,
                id=id,
                parent_viewport=parent_viewport,
                name=name,
                **kwargs,
            )
            self.logger = psysmon.get_logger(self)
            self._net_line = None
            self._ch_line = None
            self._thr_line = None
            self._floor_line = None
            self._hud_text = None
            self._dynamic_artists: List[Any] = []
            # Full-resolution arrays + O(1) grid metadata for MeasurePoint ('M')
            self._measure_times: Optional[np.ndarray] = None
            self._measure_t0: Optional[float] = None
            self._measure_sr: Optional[float] = None
            self._measure_net: Optional[np.ndarray] = None
            self._measure_ch: Optional[np.ndarray] = None
            self._measure_mode: str = 'mfd'

        def _clear_dynamic_artists(self) -> None:
            for art in self._dynamic_artists:
                try:
                    art.remove()
                except Exception:
                    pass
            self._dynamic_artists = []

        def plot_mf_result(
            self,
            scan_result: Optional[TemplateScanResult],
            other_detections: List[Dict[str, Any]],
            channel_scnl: Tuple[str, str, str, str],
            display_mode: str = 'network_and_channel',
            min_score_floor: float = 0.35,
            ignore_network_location: bool = False,
            status_hint: str = '',
        ) -> None:
            self._clear_dynamic_artists()
            self._measure_times = None
            self._measure_t0 = None
            self._measure_sr = None
            self._measure_net = None
            self._measure_ch = None

            if scan_result is None or scan_result.network_score.size == 0:
                for line in (self._net_line, self._ch_line):
                    if line is not None:
                        line.set_xdata([])
                        line.set_ydata([])
                self._update_hud(status_hint or 'No matched channels / templates')
                self.axes.set_ylim(-0.1, 1.05)
                return

            self._measure_mode = scan_result.detection_mode
            n = int(scan_result.network_score.size)
            t0_f = float(scan_result.grid_starttime.timestamp)
            sr_f = float(scan_result.grid_sr)
            times = t0_f + np.arange(n, dtype=np.float64) / sr_f
            net_arr = scan_result.network_score

            # Resolve per-channel curve (exact SCNL first, optional (sta, cha) fallback)
            ch_arr = scan_result.per_channel_scores.get(channel_scnl)
            if ch_arr is None and ignore_network_location:
                for k, arr in scan_result.per_channel_scores.items():
                    if k[1] == channel_scnl[1] and k[3] == channel_scnl[3]:
                        ch_arr = arr
                        break

            self._measure_times = times
            self._measure_t0 = t0_f
            self._measure_sr = sr_f
            self._measure_net = net_arr
            self._measure_ch = ch_arr

            mode_disp = str(display_mode or 'network_and_channel').strip().lower()
            show_net = mode_disp in ('network_and_channel', 'network_only')
            show_ch = mode_disp in ('network_and_channel', 'channel_only')

            # Subtle per-channel curve underneath
            if show_ch and ch_arr is not None and ch_arr.size == n:
                pt, pv = decimate_minmax_for_plot(times, ch_arr)
                if self._ch_line is None:
                    self._ch_line = self.axes.plot(
                        pt, pv, color='#7fa6c9', linewidth=0.75, alpha=0.65, zorder=2
                    )[0]
                else:
                    self._ch_line.set_xdata(pt)
                    self._ch_line.set_ydata(pv)
                    self._ch_line.set_visible(True)
            elif self._ch_line is not None:
                self._ch_line.set_visible(False)

            # Bold network-stacked score curve on top
            if show_net:
                pt, pv = decimate_minmax_for_plot(times, net_arr)
                if self._net_line is None:
                    self._net_line = self.axes.plot(
                        pt, pv, color='#1b3b6f', linewidth=1.25, zorder=3
                    )[0]
                else:
                    self._net_line.set_xdata(pt)
                    self._net_line.set_ydata(pv)
                    self._net_line.set_visible(True)
            elif self._net_line is not None:
                self._net_line.set_visible(False)

            # Horizontal threshold lines (effective threshold + floor)
            thr = scan_result.threshold_used
            if np.isfinite(thr):
                if self._thr_line is None:
                    self._thr_line = self.axes.axhline(
                        y=thr, color='#d62728', linestyle='--', linewidth=1.0, alpha=0.9, zorder=4
                    )
                else:
                    self._thr_line.set_ydata([thr, thr])
                    self._thr_line.set_visible(True)
            elif self._thr_line is not None:
                self._thr_line.set_visible(False)

            if self._floor_line is None:
                self._floor_line = self.axes.axhline(
                    y=min_score_floor, color='#ff7f0e', linestyle=':', linewidth=0.85, alpha=0.75, zorder=4
                )
            else:
                self._floor_line.set_ydata([min_score_floor, min_score_floor])
                self._floor_line.set_visible(True)

            # Vectorized vertical detection markers (<= 3 LineCollection artists total!
            # Using get_xaxis_transform() spans y in [0, 1] across full axes height.)
            new_xs: List[float] = []
            known_xs: List[float] = []
            for det in scan_result.detections:
                ts = (
                    float(det['detection_timestamp'])
                    if 'detection_timestamp' in det
                    else float(UTCDateTime(det['detection_time_utc']).timestamp)
                )
                if bool(det.get('is_known_event', False)):
                    known_xs.append(ts)
                else:
                    new_xs.append(ts)

            xtrans = self.axes.get_xaxis_transform()
            if known_xs:
                lc_k = self.axes.vlines(
                    known_xs, 0.0, 1.0, transform=xtrans,
                    colors='#1f77b4', linestyles='--', linewidths=1.05, alpha=0.80, zorder=5,
                )
                self._dynamic_artists.append(lc_k)
            if new_xs:
                lc_n = self.axes.vlines(
                    new_xs, 0.0, 1.0, transform=xtrans,
                    colors='#d62728', linestyles='-', linewidths=1.35, alpha=0.90, zorder=5,
                )
                self._dynamic_artists.append(lc_n)

            if other_detections:
                other_xs = [
                    float(det['detection_timestamp'])
                    if 'detection_timestamp' in det
                    else float(UTCDateTime(det['detection_time_utc']).timestamp)
                    for det in other_detections
                ]
                lc_o = self.axes.vlines(
                    other_xs, 0.0, 1.0, transform=xtrans,
                    colors='#2ca02c', linestyles=':', linewidths=0.9, alpha=0.55, zorder=4,
                )
                self._dynamic_artists.append(lc_o)

            # Y-axis bounds (subspace in [0, 1.05], MFD in [-0.35, 1.05] or full range)
            if scan_result.detection_mode == 'subspace':
                self.axes.set_ylim(-0.02, 1.05)
            else:
                finite_vals = net_arr[np.isfinite(net_arr)]
                ymin = min(-0.25, float(np.min(finite_vals)) - 0.05) if finite_vals.size else -0.25
                self.axes.set_ylim(max(-1.05, ymin), 1.05)

            med_s = f'{scan_result.median_score:.3f}' if np.isfinite(scan_result.median_score) else 'nan'
            mad_s = f'{scan_result.mad_score:.3f}' if np.isfinite(scan_result.mad_score) else 'nan'
            thr_s = f'{thr:.3f}' if np.isfinite(thr) else 'nan'
            n_new = len(new_xs)
            n_known = len(known_xs)
            n_rej = int(getattr(scan_result, 'n_amp_rejected', 0) or 0)
            rej_part = f" | amp-rej={n_rej}" if n_rej > 0 else ""
            hud = (
                f"{scan_result.template_id} [{scan_result.detection_mode}] "
                f"med={med_s} MAD={mad_s} thr={thr_s} | hits={n_new + n_known} ({n_new} new){rej_part}"
            )
            self._update_hud(hud)

        def _update_hud(self, text: str) -> None:
            if self._hud_text is None:
                self._hud_text = self.axes.text(
                    0.005, 0.96, text,
                    transform=self.axes.transAxes,
                    fontsize=7.5,
                    verticalalignment='top',
                    horizontalalignment='left',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='0.75', alpha=0.82),
                    zorder=10,
                )
            else:
                self._hud_text.set_text(text)

        # Native pSysmon MeasurePoint ('M') tool support (O(1) arithmetic lookup)
        def measure(self, event):
            ''' Return exact UTC time, network score, and per-channel score on click. '''
            if event is None or event.xdata is None or self._measure_times is None or self._measure_times.size == 0:
                return None
            x_val = float(event.xdata)
            t0_f = getattr(self, '_measure_t0', None)
            sr_f = getattr(self, '_measure_sr', None)
            if t0_f is not None and sr_f is not None and sr_f > 0.0:
                idx = int(np.clip(round((x_val - t0_f) * sr_f), 0, self._measure_times.size - 1))
            else:
                idx = int(np.argmin(np.abs(self._measure_times - x_val)))
            snap_x = float(self._measure_times[idx])
            metric = 'z' if self._measure_mode == 'subspace' else 'CC'
            out = []
            if self._measure_net is not None and idx < self._measure_net.size and np.isfinite(self._measure_net[idx]):
                out.append({
                    'label': f'network {metric}',
                    'xy': (snap_x, float(self._measure_net[idx])),
                    'units': '',
                    'axes': self.axes,
                })
            if self._measure_ch is not None and idx < self._measure_ch.size and np.isfinite(self._measure_ch[idx]):
                out.append({
                    'label': f'channel {metric}',
                    'xy': (snap_x, float(self._measure_ch[idx])),
                    'units': '',
                    'axes': self.axes,
                })
            return out if out else None

        # Matplotlib-3.10-safe annotation overrides for show events / pick / measure
        def plot_annotation_vline(self, x, parent_rid, key, **kwargs):
            existing = self.get_annotation_artist(mode='vline', parent_rid=parent_rid, key=key)
            if existing:
                ann = existing[0]
                if ann.line_artist and ann.line_artist[0] is not None:
                    ann.line_artist[0].set_xdata([x, x])
                if ann.text_artist and ann.text_artist[0] is not None:
                    ann.text_artist[0].set_position((x, 0))
            else:
                line_artist = self.axes.axvline(x=x, **kwargs)
                label_artist = (
                    self.axes.text(x=x, y=0, s=kwargs['label'])
                    if 'label' in kwargs else None
                )
                ann = psy_plotpanel.AnnotationArtist(mode='vline', parent_rid=parent_rid, key=key)
                artists = [line_artist] + ([label_artist] if label_artist is not None else [])
                ann.add_artist(artists)
                self.annotation_artists.append(ann)

        def plot_annotation_vspan(self, x_start, x_end, parent_rid, key, **kwargs):
            existing = self.get_annotation_artist(mode='vspan', parent_rid=parent_rid, key=key)
            if existing:
                self.clear_annotation_artist(mode='vspan', parent_rid=parent_rid, key=key)
            patch_artist = self.axes.axvspan(x_start, x_end, **kwargs)
            ann = psy_plotpanel.AnnotationArtist(mode='vspan', parent_rid=parent_rid, key=key)
            ann.add_artist([patch_artist])
            self.annotation_artists.append(ann)

        def clear_annotation_artist(self, mode=None, parent_rid=None, key=None):
            artists_to_remove = self.get_annotation_artist(mode=mode, parent_rid=parent_rid, key=key)
            for cur_artist in list(artists_to_remove):
                for group in (cur_artist.line_artist, cur_artist.patch_artist, cur_artist.text_artist):
                    for artist in group:
                        if artist is not None:
                            try:
                                artist.remove()
                            except Exception:
                                pass
                if cur_artist in self.annotation_artists:
                    self.annotation_artists.remove(cur_artist)

        def setYLimits(self, bottom, top):
            self.axes.set_ylim(bottom=bottom, top=top)

        def setXLimits(self, left, right):
            self.axes.set_xlim(left=left, right=right)
