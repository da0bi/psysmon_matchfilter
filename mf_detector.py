# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
MatchedFilterDetectorNode — TimeWindowLooper child node for continuous
Matched-Filter Detection (MFD) and Harris (2006) SVD Subspace Detection.

Features & Safeguards:
  - Supports both vectorized overlap-save ``scipy_fft`` (default) and lazy-imported
    live ``eqcorrscan`` (PR #615) benchmark backend.
  - Supports MFD and SVD Subspace (``per_channel`` and exact ``joint_network``).
  - Option A template source UI: ``template_source_dir`` (DirBrowsePrefItem) +
    ``template_source_file`` (FileBrowsePrefItem, overrides dir if set), plus
    optional TraceDisplay ``preset_file`` JSON import.
  - Fast cached ``pre_stream_length`` / ``post_stream_length`` properties (< 1 ms).
  - TimeWindowLooper ``chunked=True`` guard (checks both 'chunked' & 'process_chunked').
  - Bounded top-K min-heap of new-detection waveform snippets captured during
    ``execute()`` (< 5 MB RAM even on 1-year runs) for headless overlay plots.
  - Global cross-window & cross-template deduplication in ``cleanup()``.
  - Native pSysmon ResultBag CSVs, headless OO plots, and dedicated bulk SQL
    EventCatalog (``mf_<run>``, ``author_uri='matchfilter'``, ``min_event_length>=1.01s``,
    zero-padded ``fam_00001`` tag interop with ``RedpyFamilyStackNode``).
  - Zero ActionItem in pref_manager (100% CollectionFileEncoder JSON-safe).
'''

from __future__ import annotations

import csv
import heapq
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from obspy import Stream, UTCDateTime

import psysmon.core.packageNodes as package_nodes
from psysmon.core.preferences_manager import (
    CheckBoxPrefItem,
    DirBrowsePrefItem,
    FileBrowsePrefItem,
    FloatSpinPrefItem,
    IntegerSpinPrefItem,
    SingleChoicePrefItem,
    TextEditPrefItem,
)

from .mf_core import (
    TemplateScanResult,
    annotate_best_template,
    deduplicate_detections_per_template,
    scan_mfd_scipy,
)
from .mf_plots import (
    plot_detection_timeline,
    plot_score_histogram,
    plot_templates_summary,
    plot_top_detection_overlays,
)
from .mf_subspace import SubspaceBasis, scan_subspace_scipy
from .mf_templates import TemplateBank, TemplateBankEntry, load_template_bank
from .mf_utils import (
    check_stream_filter_mismatch,
    export_detections_to_psysmon_catalog,
    load_mf_preset,
    match_template_channels_to_stream,
    peek_template_padding,
    prepare_continuous_trace,
    publish_mf_results,
    resolve_template_source_path,
    show_node_preferences,
)


class MatchedFilterDetectorNode(package_nodes.LooperCollectionChildNode):
    ''' TimeWindowLooper child node running MFD or SVD Subspace detection. '''

    name = 'matched filter detector'
    mode = 'looper child'
    category = 'Matched Filter Detection'
    tags = ['matched filter', 'subspace', 'template', 'detection', 'looper']

    def __init__(self, **args):
        package_nodes.LooperCollectionChildNode.__init__(self, **args)
        self._create_preferences()
        self._reset_runtime_state()

    def _reset_runtime_state(self) -> None:
        self._template_bank: Optional[TemplateBank] = None
        self._basis_cache: Dict[str, SubspaceBasis] = {}
        self._all_detections: List[Dict[str, Any]] = []
        self._top_snippets: Dict[str, List[Tuple[float, int, Dict[str, Any], Dict[Tuple[str, str, str, str], np.ndarray]]]] = {}
        self._snippet_seq: int = 0
        self._window_count: int = 0
        self._last_output_dir: Optional[str] = None
        self._chunked_checked: bool = False
        self._filter_mismatch_warned: bool = False
        self._effective_params: Dict[str, Any] = {}

    def _create_preferences(self) -> None:
        # === TAB 1: Templates ===
        tpl_page = self.pref_manager.add_page('Templates')

        src_grp = tpl_page.add_group('Template Source & Preset')
        src_grp.add_item(DirBrowsePrefItem(
            name='template_source_dir',
            label='template directory',
            value='',
            tool_tip=(
                'Directory containing psysmon_redpy stacks/, aligned streams, REDPy run dir, '
                'mf_templates/ (with mf_templates_index.csv), or custom .mseed files.'
            ),
        ))
        src_grp.add_item(FileBrowsePrefItem(
            name='template_source_file',
            label='template file (overrides dir)',
            value='',
            tool_tip=(
                'Optional single template file (.mseed, .npz, .pkl, .h5, or mf_templates_index.csv). '
                'Overrides template directory when set.'
            ),
        ))
        src_grp.add_item(FileBrowsePrefItem(
            name='preset_file',
            label='TraceDisplay preset JSON (optional)',
            value='',
            tool_tip='Optional JSON preset exported from TraceDisplay MatchedFilterView.',
        ))

        flt_grp = tpl_page.add_group('Template Selection, Crop & Pre-Filter')
        flt_grp.add_item(TextEditPrefItem(
            name='family_filter',
            label='family / template filter',
            value='all',
            tool_tip="Filter templates by ID, family number, range, or glob (e.g. 'all', '0,2-5', 'fam00001').",
        ))
        flt_grp.add_item(TextEditPrefItem(
            name='station_filter',
            label='station filter (blank=all)',
            value='',
        ))
        flt_grp.add_item(TextEditPrefItem(
            name='channel_filter',
            label='channel filter (blank=all)',
            value='',
        ))
        flt_grp.add_item(FloatSpinPrefItem(
            name='crop_pre_sec',
            label='crop pre-ref [s] (0=full)',
            value=0.0,
            limit=(0.0, 300.0),
            increment=0.5,
            digits=2,
        ))
        flt_grp.add_item(FloatSpinPrefItem(
            name='crop_post_sec',
            label='crop post-ref [s] (0=full)',
            value=0.0,
            limit=(0.0, 600.0),
            increment=0.5,
            digits=2,
        ))
        flt_grp.add_item(CheckBoxPrefItem(
            name='ignore_network_location',
            label='match by (station, channel) ignoring net/loc',
            value=False,
            tool_tip=(
                'Useful for ArrayStackingNode beams (where location codes differ); '
                'automatically deduplicates replicated beams.'
            ),
        ))
        flt_grp.add_item(SingleChoicePrefItem(
            name='pre_filter_mode',
            label='continuous stream pre-filter',
            value='none',
            limit=('none', 'template_band', 'manual'),
            tool_tip=(
                'none (default): Trust upstream ProcessingStack (prevents double-filtering).\n'
                'template_band: Apply each template stored fmin/fmax bandpass on a working copy.\n'
                'manual: Apply fmin/fmax specified below.'
            ),
        ))
        flt_grp.add_item(FloatSpinPrefItem(
            name='fmin',
            label='manual bandpass fmin [Hz]',
            value=1.0,
            limit=(0.0, 500.0),
            increment=0.5,
            digits=2,
        ))
        flt_grp.add_item(FloatSpinPrefItem(
            name='fmax',
            label='manual bandpass fmax [Hz]',
            value=10.0,
            limit=(0.0, 1000.0),
            increment=0.5,
            digits=2,
        ))

        # === TAB 2: Detection & Threshold ===
        det_page = self.pref_manager.add_page('Detection & Threshold')

        d_grp = det_page.add_group('Detection Method & Thresholding')
        d_grp.add_item(SingleChoicePrefItem(
            name='detection_mode',
            label='detection mode',
            value='mfd',
            limit=('mfd', 'subspace'),
            tool_tip='mfd: Standard multi-channel normalized cross-correlation.\nsubspace: Harris (2006) rank-k SVD subspace detector.',
        ))
        d_grp.add_item(SingleChoicePrefItem(
            name='threshold_mode',
            label='threshold mode',
            value='mad_and_floor',
            limit=('mad_and_floor', 'mad', 'fixed'),
            tool_tip='mad_and_floor (recommended): max(median + alpha*MAD, min_score_floor).',
        ))
        d_grp.add_item(FloatSpinPrefItem(
            name='mad_multiplier',
            label='MAD multiplier (alpha)',
            value=8.0,
            limit=(0.5, 100.0),
            increment=0.5,
            digits=2,
        ))
        d_grp.add_item(FloatSpinPrefItem(
            name='min_score_floor',
            label='minimum absolute score floor',
            value=0.35,
            limit=(0.01, 1.0),
            increment=0.05,
            digits=3,
        ))
        d_grp.add_item(IntegerSpinPrefItem(
            name='min_chans_active',
            label='minimum active channels',
            value=2,
            limit=(1, 200),
            tool_tip='Partial station outages are tolerated down to this minimum active channel count.',
        ))
        d_grp.add_item(FloatSpinPrefItem(
            name='trig_int_sec',
            label='minimum inter-detection spacing [s]',
            value=5.0,
            limit=(0.1, 600.0),
            increment=0.5,
            digits=2,
        ))
        d_grp.add_item(FloatSpinPrefItem(
            name='known_event_tol_sec',
            label='known-event matching tolerance [s]',
            value=2.0,
            limit=(0.0, 60.0),
            increment=0.5,
            digits=2,
        ))
        d_grp.add_item(CheckBoxPrefItem(
            name='use_1bit',
            label='1-bit sign normalization (clip-resistant)',
            value=False,
        ))

        # === TAB 3: Subspace SVD ===
        sub_page = self.pref_manager.add_page('Subspace SVD')

        s_grp = sub_page.add_group('Harris (2006) SVD Subspace Parameters')
        s_grp.add_item(SingleChoicePrefItem(
            name='subspace_aggregation',
            label='subspace aggregation mode',
            value='per_channel',
            limit=('per_channel', 'joint_network'),
            tool_tip=(
                'per_channel (default): Independent SVD basis per channel (outage-resilient).\n'
                'joint_network: Multiplexed joint SVD basis (exact Harris 2006 / EQcorrscan parity).'
            ),
        ))
        s_grp.add_item(FloatSpinPrefItem(
            name='subspace_energy_threshold',
            label='cumulative energy threshold',
            value=0.90,
            limit=(0.10, 1.00),
            increment=0.05,
            digits=2,
        ))
        s_grp.add_item(IntegerSpinPrefItem(
            name='subspace_max_dim',
            label='maximum subspace rank k',
            value=5,
            limit=(1, 50),
        ))

        # === TAB 4: Backend & Output ===
        out_page = self.pref_manager.add_page('Backend & Output')

        b_grp = out_page.add_group('Compute Backend')
        b_grp.add_item(SingleChoicePrefItem(
            name='backend',
            label='correlation backend',
            value='scipy_fft',
            limit=('scipy_fft', 'eqcorrscan'),
            tool_tip=(
                'scipy_fft (default): Overlap-save FFT with bounded RAM & mixed-rate support.\n'
                'eqcorrscan: Live EQcorrscan (PR #615) benchmark adapter (lazy-imported).'
            ),
        ))
        b_grp.add_item(IntegerSpinPrefItem(
            name='fft_len',
            label='overlap-save FFT block length',
            value=8192,
            limit=(256, 1048576),
        ))
        b_grp.add_item(FloatSpinPrefItem(
            name='eqcorrscan_subspace_chunk_sec',
            label='EQcorrscan subspace chunk [s]',
            value=3600.0,
            limit=(60.0, 86400.0),
            increment=300.0,
            digits=1,
            tool_tip='Sub-chunk duration for EQcorrscan subspace mode to avoid multi-GB full-day FFT spikes.',
        ))

        o_grp = out_page.add_group('Outputs, Plots & SQL EventCatalog')
        o_grp.add_item(DirBrowsePrefItem(
            name='output_dir',
            label='output directory (blank=looper dir)',
            value='',
            tool_tip='Leave blank to save inside <looper_dir>/matchfilter/.',
        ))
        o_grp.add_item(CheckBoxPrefItem(
            name='generate_plots',
            label='generate headless diagnostic PNG plots',
            value=True,
        ))
        o_grp.add_item(IntegerSpinPrefItem(
            name='top_k_plot_snippets',
            label='top-K new-detection overlays per template',
            value=6,
            limit=(0, 30),
        ))
        o_grp.add_item(CheckBoxPrefItem(
            name='export_result_bag',
            label='publish ResultBag tables (mf_detections, mf_summary)',
            value=True,
        ))
        o_grp.add_item(CheckBoxPrefItem(
            name='export_psysmon_event_catalog',
            label='export detections to SQL EventCatalog',
            value=True,
        ))
        o_grp.add_item(TextEditPrefItem(
            name='psysmon_output_catalog_name',
            label='SQL catalog name (blank=auto mf_<run>)',
            value='',
        ))
        o_grp.add_item(SingleChoicePrefItem(
            name='psysmon_export_mode',
            label='SQL catalog export mode',
            value='replace_catalog',
            limit=('replace_catalog', 'append_new'),
        ))
        o_grp.add_item(SingleChoicePrefItem(
            name='catalog_dedup_mode',
            label='SQL catalog cross-template dedup',
            value='best_template',
            limit=('best_template', 'per_template'),
            tool_tip='best_template (default): Write only highest-scoring template hit per event to SQL catalog; mf_detections.csv keeps all hits.',
        ))
        o_grp.add_item(CheckBoxPrefItem(
            name='catalog_new_only',
            label='export newly discovered detections only to SQL',
            value=False,
        ))

    def edit(self) -> None:
        show_node_preferences(self.pref_manager, title='Matched-Filter Detector Preferences')

    # ------------------------------------------------------------------
    # Effective Parameter Resolution (GUI + Optional JSON Preset)
    # ------------------------------------------------------------------

    def _collect_effective_params(self) -> Dict[str, Any]:
        get = self.pref_manager.get_value
        params: Dict[str, Any] = {
            'template_source_dir': str(get('template_source_dir') or '').strip(),
            'template_source_file': str(get('template_source_file') or '').strip(),
            'family_filter': str(get('family_filter') or 'all'),
            'station_filter': str(get('station_filter') or ''),
            'channel_filter': str(get('channel_filter') or ''),
            'crop_pre_sec': float(get('crop_pre_sec') or 0.0),
            'crop_post_sec': float(get('crop_post_sec') or 0.0),
            'ignore_network_location': bool(get('ignore_network_location')),
            'pre_filter_mode': str(get('pre_filter_mode') or 'none'),
            'fmin': float(get('fmin') or 1.0),
            'fmax': float(get('fmax') or 10.0),
            'detection_mode': str(get('detection_mode') or 'mfd'),
            'threshold_mode': str(get('threshold_mode') or 'mad_and_floor'),
            'mad_multiplier': float(get('mad_multiplier') or 8.0),
            'min_score_floor': float(get('min_score_floor') or 0.35),
            'min_chans_active': int(get('min_chans_active') or 2),
            'trig_int_sec': float(get('trig_int_sec') or 5.0),
            'known_event_tol_sec': float(get('known_event_tol_sec') or 2.0),
            'use_1bit': bool(get('use_1bit')),
            'subspace_aggregation': str(get('subspace_aggregation') or 'per_channel'),
            'subspace_energy_threshold': float(get('subspace_energy_threshold') or 0.90),
            'subspace_max_dim': int(get('subspace_max_dim') or 5),
            'backend': str(get('backend') or 'scipy_fft'),
            'fft_len': int(get('fft_len') or 8192),
            'eqcorrscan_subspace_chunk_sec': float(get('eqcorrscan_subspace_chunk_sec') or 3600.0),
        }

        preset_path = str(get('preset_file') or '').strip()
        if preset_path and os.path.isfile(preset_path):
            preset = load_mf_preset(preset_path)
            for k, v in preset.items():
                if k == 'template_source_path':
                    if v and not params['template_source_file'] and not params['template_source_dir']:
                        if os.path.isfile(str(v)):
                            params['template_source_file'] = str(v)
                        else:
                            params['template_source_dir'] = str(v)
                else:
                    params[k] = v
            self.logger.info("Loaded matched-filter preset overrides from %s", preset_path)

        params['template_source_path'] = resolve_template_source_path(
            template_source_file=params['template_source_file'],
            template_source_dir=params['template_source_dir'],
        )
        return params

    # ------------------------------------------------------------------
    # Fast Cached TimeWindowLooper Padding Properties (< 1 ms)
    # ------------------------------------------------------------------

    @property
    def pre_stream_length(self) -> float:
        src = resolve_template_source_path(
            template_source_file=str(self.pref_manager.get_value('template_source_file') or ''),
            template_source_dir=str(self.pref_manager.get_value('template_source_dir') or ''),
        )
        pre, _ = peek_template_padding(
            src,
            crop_pre_sec=float(self.pref_manager.get_value('crop_pre_sec') or 0.0),
            crop_post_sec=float(self.pref_manager.get_value('crop_post_sec') or 0.0),
        )
        return pre

    @property
    def post_stream_length(self) -> float:
        src = resolve_template_source_path(
            template_source_file=str(self.pref_manager.get_value('template_source_file') or ''),
            template_source_dir=str(self.pref_manager.get_value('template_source_dir') or ''),
        )
        _, post = peek_template_padding(
            src,
            crop_pre_sec=float(self.pref_manager.get_value('crop_pre_sec') or 0.0),
            crop_post_sec=float(self.pref_manager.get_value('crop_post_sec') or 0.0),
        )
        return post

    # ------------------------------------------------------------------
    # TimeWindowLooper Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, **kwargs) -> None:
        package_nodes.LooperCollectionChildNode.initialize(self, **kwargs)
        self._reset_runtime_state()
        self._effective_params = self._collect_effective_params()

        src_path = self._effective_params['template_source_path']
        if not src_path:
            raise ValueError(
                "MatchedFilterDetectorNode: Neither template_source_file nor "
                "template_source_dir is configured."
            )

        self._template_bank = load_template_bank(
            source_path=src_path,
            family_filter=self._effective_params['family_filter'],
            station_filter=self._effective_params['station_filter'],
            channel_filter=self._effective_params['channel_filter'],
            crop_pre_sec=self._effective_params['crop_pre_sec'],
            crop_post_sec=self._effective_params['crop_post_sec'],
            use_1bit=self._effective_params['use_1bit'],
            log=self.logger,
        )
        if len(self._template_bank) == 0:
            raise RuntimeError(
                f"MatchedFilterDetectorNode: Zero templates loaded from {src_path} "
                f"(filter='{self._effective_params['family_filter']}')."
            )
        self.logger.info(
            "MatchedFilterDetectorNode initialized: %d templates loaded from %s "
            "(mode=%s, backend=%s, threshold=%s).",
            len(self._template_bank), src_path,
            self._effective_params['detection_mode'],
            self._effective_params['backend'],
            self._effective_params['threshold_mode'],
        )

    def _check_looper_chunked_guard(self, channels: Any) -> None:
        if self._chunked_checked:
            return
        self._chunked_checked = True
        parent = getattr(self, 'parent', None)
        if parent is not None and hasattr(parent, 'pref_manager'):
            for key in ('chunked', 'process_chunked'):
                try:
                    val = parent.pref_manager.get_value(key)
                    if bool(val):
                        self.logger.warning(
                            "MatchedFilterDetectorNode: Parent TimeWindowLooper has '%s=True' "
                            "(single-channel chunking). Network multi-channel stacking requires "
                            "'chunked=False' so all stations arrive in the same stream!",
                            key,
                        )
                        return
                except Exception:
                    continue
        if channels is not None and len(channels) == 1 and int(self._effective_params.get('min_chans_active', 2)) > 1:
            self.logger.warning(
                "MatchedFilterDetectorNode: Received only 1 channel while min_chans_active=%d. "
                "Check that TimeWindowLooper has 'chunked=False' and multiple channels selected.",
                int(self._effective_params['min_chans_active']),
            )

    def _capture_top_k_snippets(
        self,
        stream: Stream,
        scan_results: Dict[str, TemplateScanResult],
        top_k: int,
    ) -> None:
        ''' Keep a bounded top-K min-heap of newly discovered waveform snippets per template. '''
        if top_k <= 0 or self._template_bank is None:
            return
        p = self._effective_params
        for tid, res in scan_results.items():
            entry = self._template_bank.by_id(tid)
            if entry is None or not res.detections:
                continue
            # Prefer newly discovered events; fall back to all if none new yet
            candidates = [d for d in res.detections if not bool(d.get('is_known_event', False))]
            if not candidates:
                candidates = res.detections

            heap = self._top_snippets.setdefault(tid, [])
            matched = None
            prepared_map: Dict[Tuple[str, str, str, str], Tuple[np.ndarray, UTCDateTime, float]] = {}

            for det in candidates:
                sc = float(det['score'])
                if len(heap) >= top_k and sc <= heap[0][0]:
                    continue
                if matched is None:
                    matched = match_template_channels_to_stream(
                        entry.channels, stream,
                        ignore_network_location=p['ignore_network_location'],
                        log=self.logger,
                    )
                    efmin, efmax = float(p['fmin']), float(p['fmax'])
                    if p['pre_filter_mode'] == 'template_band' and entry.fmin > 0 and entry.fmax > entry.fmin:
                        efmin, efmax = float(entry.fmin), float(entry.fmax)
                    for tch, tr in matched:
                        arr, _v, t0, sr = prepare_continuous_trace(
                            tr, target_sr=tch.sampling_rate,
                            pre_filter_mode=p['pre_filter_mode'], fmin=efmin, fmax=efmax,
                            use_1bit=False,
                        )
                        prepared_map[tch.scnl] = (arr, t0, sr)

                t_det = UTCDateTime(det['detection_time_utc'])
                snip_map: Dict[Tuple[str, str, str, str], np.ndarray] = {}
                for tch in entry.channels[:6]:
                    if tch.scnl not in prepared_map:
                        continue
                    arr, t0, sr = prepared_map[tch.scnl]
                    idx0 = int(round(float((t_det + tch.moveout_sec - tch.pre_sec) - t0) * sr))
                    idx1 = idx0 + tch.npts
                    if 0 <= idx0 and idx1 <= arr.size:
                        snip_map[tch.scnl] = arr[idx0:idx1].astype(np.float32, copy=True)

                self._snippet_seq += 1
                item = (sc, self._snippet_seq, dict(det), snip_map)
                if len(heap) < top_k:
                    heapq.heappush(heap, item)
                else:
                    heapq.heapreplace(heap, item)

    def execute(
        self,
        stream: Stream,
        process_limits=None,
        origin_resource=None,
        channels=None,
        event=None,
        output_dir=None,
        **kwargs,
    ) -> None:
        if output_dir:
            self._last_output_dir = output_dir
        if not self.initialized or self._template_bank is None:
            self.initialize()
        assert self._template_bank is not None

        if stream is None or len(stream) == 0:
            return

        self._check_looper_chunked_guard(channels)
        if not self._filter_mismatch_warned:
            self._filter_mismatch_warned = check_stream_filter_mismatch(
                stream,
                self._template_bank,
                pre_filter_mode=self._effective_params['pre_filter_mode'],
                log=self.logger,
            )

        ownership = None
        if process_limits is not None and len(process_limits) == 2:
            ownership = (UTCDateTime(process_limits[0]), UTCDateTime(process_limits[1]))

        p = self._effective_params
        t_wall = time.time()
        mode = str(p['detection_mode']).strip().lower()
        backend = str(p['backend']).strip().lower()

        if backend == 'eqcorrscan':
            from .mf_eqcorrscan import scan_mfd_eqcorrscan, scan_subspace_eqcorrscan
            if mode == 'subspace':
                scan_res = scan_subspace_eqcorrscan(
                    stream=stream,
                    template_bank=self._template_bank,
                    subspace_energy_threshold=p['subspace_energy_threshold'],
                    subspace_max_dim=p['subspace_max_dim'],
                    threshold_mode=p['threshold_mode'],
                    mad_multiplier=p['mad_multiplier'],
                    min_score_floor=p['min_score_floor'],
                    min_chans_active=p['min_chans_active'],
                    trig_int_sec=p['trig_int_sec'],
                    known_event_tol_sec=p['known_event_tol_sec'],
                    ignore_network_location=p['ignore_network_location'],
                    pre_filter_mode=p['pre_filter_mode'],
                    fmin=p['fmin'],
                    fmax=p['fmax'],
                    use_1bit=p['use_1bit'],
                    eqcorrscan_subspace_chunk_sec=p['eqcorrscan_subspace_chunk_sec'],
                    ownership_limits=ownership,
                    basis_cache=self._basis_cache,
                    log=self.logger,
                )
            else:
                scan_res = scan_mfd_eqcorrscan(
                    stream=stream,
                    template_bank=self._template_bank,
                    threshold_mode=p['threshold_mode'],
                    mad_multiplier=p['mad_multiplier'],
                    min_score_floor=p['min_score_floor'],
                    min_chans_active=p['min_chans_active'],
                    trig_int_sec=p['trig_int_sec'],
                    known_event_tol_sec=p['known_event_tol_sec'],
                    ignore_network_location=p['ignore_network_location'],
                    pre_filter_mode=p['pre_filter_mode'],
                    fmin=p['fmin'],
                    fmax=p['fmax'],
                    use_1bit=p['use_1bit'],
                    ownership_limits=ownership,
                    log=self.logger,
                )
        else:
            if mode == 'subspace':
                scan_res = scan_subspace_scipy(
                    stream=stream,
                    template_bank=self._template_bank,
                    subspace_aggregation=p['subspace_aggregation'],
                    subspace_energy_threshold=p['subspace_energy_threshold'],
                    subspace_max_dim=p['subspace_max_dim'],
                    threshold_mode=p['threshold_mode'],
                    mad_multiplier=p['mad_multiplier'],
                    min_score_floor=p['min_score_floor'],
                    min_chans_active=p['min_chans_active'],
                    trig_int_sec=p['trig_int_sec'],
                    known_event_tol_sec=p['known_event_tol_sec'],
                    ignore_network_location=p['ignore_network_location'],
                    pre_filter_mode=p['pre_filter_mode'],
                    fmin=p['fmin'],
                    fmax=p['fmax'],
                    use_1bit=p['use_1bit'],
                    fft_len=p['fft_len'],
                    ownership_limits=ownership,
                    return_per_channel=True,
                    basis_cache=self._basis_cache,
                    log=self.logger,
                )
            else:
                scan_res = scan_mfd_scipy(
                    stream=stream,
                    template_bank=self._template_bank,
                    threshold_mode=p['threshold_mode'],
                    mad_multiplier=p['mad_multiplier'],
                    min_score_floor=p['min_score_floor'],
                    min_chans_active=p['min_chans_active'],
                    trig_int_sec=p['trig_int_sec'],
                    known_event_tol_sec=p['known_event_tol_sec'],
                    ignore_network_location=p['ignore_network_location'],
                    pre_filter_mode=p['pre_filter_mode'],
                    fmin=p['fmin'],
                    fmax=p['fmax'],
                    use_1bit=p['use_1bit'],
                    fft_len=p['fft_len'],
                    ownership_limits=ownership,
                    return_per_channel=True,
                    log=self.logger,
                )

        n_win_hits = 0
        for res in scan_res.values():
            if res.detections:
                self._all_detections.extend(res.detections)
                n_win_hits += len(res.detections)

        if bool(self.pref_manager.get_value('generate_plots')):
            top_k = int(self.pref_manager.get_value('top_k_plot_snippets') or 0)
            self._capture_top_k_snippets(stream, scan_res, top_k=top_k)

        self._window_count += 1
        win_label = (
            f"{ownership[0].isoformat()} -> {ownership[1].isoformat()}"
            if ownership is not None
            else f"window #{self._window_count}"
        )
        self.logger.info(
            "[MatchFilter] %s | +%d hits (total raw=%d) | %.2f s",
            win_label, n_win_hits, len(self._all_detections), time.time() - t_wall,
        )

    def _resolve_output_dir(self) -> str:
        pref_dir = str(self.pref_manager.get_value('output_dir') or '').strip()
        if pref_dir:
            return os.path.abspath(os.path.expanduser(pref_dir))
        base = self._last_output_dir or getattr(self, 'outputDir', None)
        if not base and self.parent is not None:
            base = getattr(self.parent, 'outputDir', None)
        if not base:
            base = os.getcwd()
        return os.path.join(os.path.abspath(base), 'matchfilter')

    def _build_summary_rows(self, dedup_dets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        assert self._template_bank is not None
        rows: List[Dict[str, Any]] = []
        for entry in self._template_bank.entries:
            sub = [d for d in dedup_dets if d['template_id'] == entry.template_id]
            n_tot = len(sub)
            n_known = sum(1 for d in sub if bool(d.get('is_known_event', False)))
            n_new = n_tot - n_known
            scores = [float(d['score']) for d in sub]
            dmls = [float(d['delta_ml']) for d in sub if np.isfinite(d.get('delta_ml', np.nan))]
            b = self._basis_cache.get(entry.template_id)
            rows.append({
                'template_id': entry.template_id,
                'source_format': entry.source_format,
                'n_chans': len(entry.channels),
                'duration_sec': round(entry.duration_sec, 3),
                'subspace_dim': int(b.dimension) if b is not None else 1,
                'energy_captured': round(float(b.energy_captured), 4) if b is not None else 1.0,
                'n_total_detections': n_tot,
                'n_known_detections': n_known,
                'n_new_detections': n_new,
                'max_score': round(float(max(scores)), 4) if scores else float('nan'),
                'median_score': round(float(np.median(scores)), 4) if scores else float('nan'),
                'min_delta_ml': round(float(min(dmls)), 3) if dmls else float('nan'),
                'max_delta_ml': round(float(max(dmls)), 3) if dmls else float('nan'),
            })
        return rows

    def cleanup(self, origin_resource=None) -> None:
        if self._template_bank is None:
            self.initialized = False
            return

        out_dir = self._resolve_output_dir()
        os.makedirs(out_dir, exist_ok=True)
        p = self._effective_params

        # Global cross-window & cross-template deduplication
        dedup_dets = deduplicate_detections_per_template(
            self._all_detections, trig_int_sec=float(p.get('trig_int_sec', 5.0))
        )
        annotate_best_template(dedup_dets, trig_int_sec=float(p.get('trig_int_sec', 5.0)))
        summary_rows = self._build_summary_rows(dedup_dets)

        # Write CSVs & run config JSON
        det_cols = [
            'detection_time_utc', 'template_id', 'detection_mode', 'backend',
            'score', 'mad_ratio', 'threshold_used', 'n_chans_active',
            'n_chans_template', 'rel_amp_ratio', 'delta_ml',
            'is_known_event', 'is_best_template', 'best_template_id',
            'sub_sample_shift_s', 'per_channel_scores',
        ]
        det_csv = os.path.join(out_dir, 'mf_detections.csv')
        with open(det_csv, 'w', encoding='utf-8', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=det_cols, extrasaction='ignore')
            w.writeheader()
            for row in dedup_dets:
                w.writerow(row)

        sum_csv = os.path.join(out_dir, 'mf_template_summary.csv')
        if summary_rows:
            with open(sum_csv, 'w', encoding='utf-8', newline='') as fp:
                w = csv.DictWriter(fp, fieldnames=list(summary_rows[0].keys()))
                w.writeheader()
                for row in summary_rows:
                    w.writerow(row)

        cfg_json = os.path.join(out_dir, 'mf_run_config.json')
        with open(cfg_json, 'w', encoding='utf-8') as fp:
            json.dump(
                {
                    'params': p,
                    'n_windows': self._window_count,
                    'n_templates': len(self._template_bank),
                    'n_detections_total': len(dedup_dets),
                    'n_detections_new': sum(1 for d in dedup_dets if not d.get('is_known_event')),
                },
                fp,
                indent=2,
                sort_keys=True,
            )

        # Headless OO diagnostic PNGs
        if bool(self.pref_manager.get_value('generate_plots')):
            plots_dir = os.path.join(out_dir, 'plots')
            os.makedirs(plots_dir, exist_ok=True)
            plot_templates_summary(
                self._template_bank,
                os.path.join(plots_dir, 'mf_templates_summary.png'),
                basis_map=self._basis_cache,
                energy_threshold=float(p.get('subspace_energy_threshold', 0.90)),
            )
            if dedup_dets:
                plot_detection_timeline(
                    dedup_dets,
                    os.path.join(plots_dir, 'mf_timeline.png'),
                    title=f"Matched-Filter Timeline ({p['detection_mode']} / {p['backend']})",
                )
                plot_score_histogram(
                    dedup_dets,
                    os.path.join(plots_dir, 'mf_score_hist.png'),
                )
                for entry in self._template_bank.entries:
                    heap = self._top_snippets.get(entry.template_id, [])
                    if heap:
                        snips = [(it[0], it[2], it[3]) for it in heap]
                        plot_top_detection_overlays(entry, snips, plots_dir)

        # Native pSysmon ResultBag
        if bool(self.pref_manager.get_value('export_result_bag')):
            publish_mf_results(
                detections=dedup_dets,
                summary_rows=summary_rows,
                result_bag=self.result_bag,
                origin_name=self.name,
                origin_resource=origin_resource,
            )

        # Dedicated SQL EventCatalog export
        if bool(self.pref_manager.get_value('export_psysmon_event_catalog')) and dedup_dets:
            cat_name = str(self.pref_manager.get_value('psysmon_output_catalog_name') or '').strip()
            if not cat_name:
                src_base = os.path.basename(p['template_source_path'].rstrip(os.sep)) or 'run'
                safe_base = re.sub(r'[^A-Za-z0-9_]+', '_', os.path.splitext(src_base)[0]).strip('_') or 'run'
                cat_name = f'mf_{safe_base}'
            durs = {e.template_id: e.duration_sec for e in self._template_bank.entries}
            fnums = {e.template_id: e.family_num for e in self._template_bank.entries}
            export_detections_to_psysmon_catalog(
                detections=dedup_dets,
                project=self.project,
                catalog_name=cat_name,
                export_mode=str(self.pref_manager.get_value('psysmon_export_mode') or 'replace_catalog'),
                catalog_dedup_mode=str(self.pref_manager.get_value('catalog_dedup_mode') or 'best_template'),
                catalog_new_only=bool(self.pref_manager.get_value('catalog_new_only')),
                template_durations=durs,
                template_family_nums=fnums,
                log=self.logger,
            )

        self.logger.info(
            "MatchedFilterDetectorNode finished: %d deduplicated detections (%d new) -> %s",
            len(dedup_dets),
            sum(1 for d in dedup_dets if not d.get('is_known_event')),
            out_dir,
        )
        self._reset_runtime_state()
        self.initialized = False
