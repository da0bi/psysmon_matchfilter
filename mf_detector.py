# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
MatchedFilterDetectorNode — ``TimeWindowLooper`` child node for continuous
Matched-Filter Detection (MFD) and Harris (2006) SVD Subspace Detection.

Architecture & v0.2.0 Upgrades
------------------------------
1. **Multi-Core Time-Tiled Scanning (``n_workers``)**:
   - User-configurable ``n_workers`` (``0 = auto -> min(4, cpu_count)``, or
     explicit core count ``1..64``) controlling ``scipy_fft``, ``subspace``,
     and ``eqcorrscan`` (``cores``).
   - ``keep_continuous_curves=False`` frees continuous network/per-channel grids
     immediately after each RAM-capped micro-batch (eliminating multi-GB RAM
     growth while still computing on-peak ``per_channel_scores`` strings).
   - Top-K new-detection overlay snippets (``float32``) are captured directly
     during peak extraction while ``raw_amp_cache`` is hot (zero redundant 24 h
     merges or bandpass re-filtering).
2. **Physical Amplitude Limits (Strategies A & B)**:
   - Strategy A (post-detection gates): ``max_peak_amp``, ``min_peak_amp``
     (``TextEditPrefItem`` supporting both raw counts like ``'800'`` and
     scientific-notation ``m/s`` like ``'5e-6'``), ``max_rel_amp_ratio``,
     ``amp_gate_stat`` (``'median'`` default or ``'max'``).
   - Strategy B (optional pre-correlation masking): ``pre_amp_mask_mode``
     (``'off'`` default, ``'abs_amp'``, ``'rel_template'``),
     ``pre_amp_mask_limit``, and ``pre_amp_mask_pad_sec``.
3. **Opt-In Episode / Burst Clustering (``mf_burst_episodes.csv``)**:
   - Default ``export_burst_episodes=False`` keeps general template-matching runs
     identical to v0.1.0; when enabled, clusters temporally grouped detections
     into episodes (``cv_iet``, ``mad_iet_sec``, ``iet_trend_ratio``,
     ``amp_trend_ratio``), stamps ``episode_id`` (``ep_0001``) onto
     ``mf_detections.csv``, shades episode spans on ``mf_timeline.png``,
     publishes ``mf_burst_episodes`` to ``ResultBag``, and attaches ``ep_0001``
     tags to exported SQL ``EventCatalog`` events.
4. **pSysmon Integration Safeguards**:
   - Fast cached ``pre_stream_length`` / ``post_stream_length`` (< 1 ms).
   - ``TimeWindowLooper`` ``chunked=True`` guard & once-per-run filter/scale warnings.
   - Zero ``ActionItem`` in ``pref_manager`` (100% ``CollectionFileEncoder`` JSON-safe).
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
    summarize_detection_episodes,
)
from .mf_plots import (
    plot_detection_timeline,
    plot_score_histogram,
    plot_templates_summary,
    plot_top_detection_overlays,
)
from .mf_subspace import SubspaceBasis, scan_subspace_scipy
from .mf_templates import TemplateBank, load_template_bank
from .mf_utils import (
    MF_DETECTION_CSV_COLS,
    MF_EPISODE_CSV_COLS,
    MF_SUMMARY_CSV_COLS,
    check_stream_filter_mismatch,
    export_detections_to_psysmon_catalog,
    load_mf_preset,
    parse_optional_float,
    peek_template_padding,
    publish_mf_results,
    resolve_template_source_path,
    show_node_preferences,
)


class MatchedFilterDetectorNode(package_nodes.LooperCollectionChildNode):
    ''' ``TimeWindowLooper`` child node running MFD or SVD Subspace detection. '''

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
        self._amp_rejected_by_tpl: Dict[str, int] = {}
        self._top_snippets: Dict[str, List[Tuple[float, int, Dict[str, Any], Dict[Tuple[str, str, str, str], np.ndarray]]]] = {}
        self._snippet_seq: int = 0
        self._window_count: int = 0
        self._last_output_dir: Optional[str] = None
        self._chunked_checked: bool = False
        self._filter_mismatch_warned: bool = False
        self._scale_mismatch_checked: bool = False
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
            increment=0.10,
            digits=2,
            tool_tip='Trim template start to this many seconds before reference (0=keep full; e.g. 0.1–0.2 s for stick-slip).',
        ))
        flt_grp.add_item(FloatSpinPrefItem(
            name='crop_post_sec',
            label='crop post-ref [s] (0=full)',
            value=0.0,
            limit=(0.0, 600.0),
            increment=0.10,
            digits=2,
            tool_tip='Trim template end to this many seconds after reference (0=keep full; e.g. 0.5–1.2 s for stick-slip).',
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
            limit=(0.05, 600.0),
            increment=0.10,
            digits=2,
            tool_tip='Minimum separation between adjacent peaks of the same template (down to 0.05 s for rapid stick-slip bursts).',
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

        amp_grp = det_page.add_group('Amplitude & Transient Limits (Optional)')
        amp_grp.add_item(TextEditPrefItem(
            name='max_peak_amp',
            label='max peak amp (blank/0=off; e.g. 800 or 5e-6)',
            value='',
            tool_tip=(
                'Strategy A post-detection upper amplitude ceiling in stream units '
                '(raw counts or restituted m/s; scientific notation supported). Blank or 0 disables.'
            ),
        ))
        amp_grp.add_item(TextEditPrefItem(
            name='min_peak_amp',
            label='min peak amp (blank/0=off)',
            value='',
            tool_tip='Optional Strategy A lower amplitude floor in stream units. Blank or 0 disables.',
        ))
        amp_grp.add_item(FloatSpinPrefItem(
            name='max_rel_amp_ratio',
            label='max relative amp ratio (0=off)',
            value=0.0,
            limit=(0.0, 10000.0),
            increment=0.5,
            digits=2,
            tool_tip='Optional Strategy A ceiling on coherent rel_amp_ratio = A_coh / A_ref (e.g. 3.0 rejects events > 3x template).',
        ))
        amp_grp.add_item(SingleChoicePrefItem(
            name='amp_gate_stat',
            label='amplitude gate statistic',
            value='median',
            limit=('median', 'max'),
            tool_tip=(
                'median (default): Gate against median demeaned peak across unmasked channels (robust to single-station spikes).\n'
                'max: Strict gate rejecting if ANY active channel exceeds max_peak_amp.'
            ),
        ))
        amp_grp.add_item(SingleChoicePrefItem(
            name='pre_amp_mask_mode',
            label='Strategy B pre-correlation masking',
            value='off',
            limit=('off', 'abs_amp', 'rel_template'),
            tool_tip=(
                'off (default): No pre-correlation masking.\n'
                'abs_amp: Mask samples exceeding pre_amp_mask_limit (same units as stream) before NCC.\n'
                'rel_template: Mask samples exceeding pre_amp_mask_limit * template ref_amp before NCC.'
            ),
        ))
        amp_grp.add_item(TextEditPrefItem(
            name='pre_amp_mask_limit',
            label='pre-mask ceiling (counts/m/s or factor)',
            value='',
            tool_tip='Threshold for Strategy B masking (absolute units for abs_amp; multiplier for rel_template).',
        ))
        amp_grp.add_item(FloatSpinPrefItem(
            name='pre_amp_mask_pad_sec',
            label='pre-mask symmetric pad [s]',
            value=0.5,
            limit=(0.0, 60.0),
            increment=0.10,
            digits=2,
            tool_tip='Symmetric buffer dilated around masked giant transients before correlation.',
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
                'per_channel (default): Independent SVD basis per channel (outage- & Strategy-B-resilient).\n'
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
                'scipy_fft (default): Multi-core time-tiled overlap-save FFT with bounded RAM & mixed-rate support.\n'
                'eqcorrscan: Live EQcorrscan (PR #615) benchmark adapter (lazy-imported).'
            ),
        ))
        b_grp.add_item(IntegerSpinPrefItem(
            name='n_workers',
            label='worker threads / cores (0=auto, max 4)',
            value=0,
            limit=(0, 64),
            tool_tip=(
                'Number of CPU worker threads/cores to occupy.\n'
                '0 = auto (min(4, CPU cores), optimal before memory-bandwidth saturation).\n'
                '1 = strictly single-threaded; >1 = exact user core budget (also sets EQcorrscan cores).'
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

        ep_grp = out_page.add_group('Episode / Burst Clustering (Optional)')
        ep_grp.add_item(CheckBoxPrefItem(
            name='export_burst_episodes',
            label='export burst/swarm episodes (mf_burst_episodes.csv + ep_NNNN SQL tag)',
            value=False,
            tool_tip=(
                'Opt-in post-processing clustering detections by inter-event time (IET).\n'
                'Writes mf_burst_episodes.csv (cv_iet, mad_iet_sec, trend ratios), stamps\n'
                'episode_id onto mf_detections.csv, shades episodes on mf_timeline.png,\n'
                'and adds ep_0001 tags to exported SQL EventCatalog events.'
            ),
        ))
        ep_grp.add_item(SingleChoicePrefItem(
            name='episode_grouping',
            label='episode grouping scope',
            value='per_template',
            limit=('per_template', 'network_all'),
            tool_tip=(
                'per_template (default): Cluster each template independently.\n'
                'network_all: Cluster best-template detections across all templates combined.'
            ),
        ))
        ep_grp.add_item(FloatSpinPrefItem(
            name='episode_max_gap_sec',
            label='max inter-event gap in episode [s]',
            value=120.0,
            limit=(1.0, 86400.0),
            increment=10.0,
            digits=1,
            tool_tip='Split episodes whenever consecutive detections are separated by more than this gap (e.g. 30–120 s for stick-slip bursts; 600–3600 s for swarms).',
        ))
        ep_grp.add_item(IntegerSpinPrefItem(
            name='episode_min_events',
            label='minimum events per episode',
            value=5,
            limit=(2, 10000),
            tool_tip='Minimum event count to record an episode in mf_burst_episodes.csv.',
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
            'backend': str(get('backend') or 'scipy_fft'),
            'n_workers': int(get('n_workers') or 0),
            'fft_len': int(get('fft_len') or 8192),
            'eqcorrscan_subspace_chunk_sec': float(get('eqcorrscan_subspace_chunk_sec') or 3600.0),
            'export_burst_episodes': bool(get('export_burst_episodes')),
            'episode_grouping': str(get('episode_grouping') or 'per_template'),
            'episode_max_gap_sec': float(get('episode_max_gap_sec') or 120.0),
            'episode_min_events': int(get('episode_min_events') or 5),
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
            "(mode=%s, backend=%s, threshold=%s, n_workers=%s).",
            len(self._template_bank), src_path,
            self._effective_params['detection_mode'],
            self._effective_params['backend'],
            self._effective_params['threshold_mode'],
            self._effective_params['n_workers'],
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

    def _merge_window_snippets_into_heap(
        self,
        win_snippets: Dict[str, List[Tuple[float, Dict[str, Any], Dict[Tuple[str, str, str, str], np.ndarray]]]],
        top_k: int,
    ) -> None:
        ''' Merge directly captured per-window ``float32`` snippets into the
        bounded top-K min-heap per template (preferring newly discovered events).

        Eliminates the v0.1.0 bottleneck where ``_capture_top_k_snippets``
        re-merged and re-filtered the entire 24 h stream per template.
        '''
        if top_k <= 0 or not win_snippets:
            return
        for tid, cand_list in win_snippets.items():
            if not cand_list:
                continue
            new_cands = [item for item in cand_list if not bool(item[1].get('is_known_event', False))]
            use_cands = new_cands if new_cands else cand_list
            heap = self._top_snippets.setdefault(tid, [])
            for sc, det, snip_map in use_cands:
                sc_f = float(sc)
                if len(heap) >= top_k and sc_f <= heap[0][0]:
                    continue
                self._snippet_seq += 1
                entry_item = (sc_f, self._snippet_seq, dict(det), snip_map)
                if len(heap) < top_k:
                    heapq.heappush(heap, entry_item)
                else:
                    heapq.heapreplace(heap, entry_item)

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

        p = self._effective_params
        self._check_looper_chunked_guard(channels)
        if not self._filter_mismatch_warned:
            self._filter_mismatch_warned = check_stream_filter_mismatch(
                stream,
                self._template_bank,
                pre_filter_mode=p['pre_filter_mode'],
                manual_fmin=float(p.get('fmin', 0.0)),
                manual_fmax=float(p.get('fmax', 0.0)),
                log=self.logger,
            )

        ownership = None
        if process_limits is not None and len(process_limits) == 2:
            ownership = (UTCDateTime(process_limits[0]), UTCDateTime(process_limits[1]))

        want_plots = bool(self.pref_manager.get_value('generate_plots'))
        top_k = int(self.pref_manager.get_value('top_k_plot_snippets') or 0) if want_plots else 0
        win_snippets: Optional[Dict[str, List[Any]]] = {} if top_k > 0 else None

        min_amp = parse_optional_float(p.get('min_peak_amp'), field_name='min_peak_amp')
        max_amp = parse_optional_float(p.get('max_peak_amp'), field_name='max_peak_amp')
        max_rel = parse_optional_float(p.get('max_rel_amp_ratio'), field_name='max_rel_amp_ratio')
        mask_lim = parse_optional_float(p.get('pre_amp_mask_limit'), field_name='pre_amp_mask_limit')

        common_v02_kwargs = dict(
            n_workers=int(p.get('n_workers', 0)),
            min_peak_amp=min_amp,
            max_peak_amp=max_amp,
            max_rel_amp_ratio=max_rel,
            amp_gate_stat=str(p.get('amp_gate_stat', 'median')),
            pre_amp_mask_mode=str(p.get('pre_amp_mask_mode', 'off')),
            pre_amp_mask_limit=mask_lim,
            pre_amp_mask_pad_sec=float(p.get('pre_amp_mask_pad_sec', 0.5)),
            keep_continuous_curves=False,  # Headless looper: 0 B continuous grid retention!
            snippet_out_by_tid=win_snippets,
            skip_scale_check=self._scale_mismatch_checked,
        )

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
                    **common_v02_kwargs,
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
                    **common_v02_kwargs,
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
                    return_per_channel=False,
                    basis_cache=self._basis_cache,
                    log=self.logger,
                    **common_v02_kwargs,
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
                    return_per_channel=False,
                    log=self.logger,
                    **common_v02_kwargs,
                )

        # Units-scale check runs once per looper execution (avoiding daily log spam)
        self._scale_mismatch_checked = True

        n_win_hits = 0
        n_win_rej = 0
        for tid, res in scan_res.items():
            if res.detections:
                self._all_detections.extend(res.detections)
                n_win_hits += len(res.detections)
            if res.n_amp_rejected:
                self._amp_rejected_by_tpl[tid] = self._amp_rejected_by_tpl.get(tid, 0) + int(res.n_amp_rejected)
                n_win_rej += int(res.n_amp_rejected)

        if win_snippets:
            self._merge_window_snippets_into_heap(win_snippets, top_k=top_k)

        self._window_count += 1
        win_label = (
            f"{ownership[0].isoformat()} -> {ownership[1].isoformat()}"
            if ownership is not None
            else f"window #{self._window_count}"
        )
        rej_str = f", amp-rej={n_win_rej}" if n_win_rej > 0 else ""
        self.logger.info(
            "[MatchFilter] %s | +%d hits%s (total raw=%d) | %.2f s",
            win_label, n_win_hits, rej_str, len(self._all_detections), time.time() - t_wall,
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
        ''' Build O(M) single-pass per-template summary rows matching ``MF_SUMMARY_CSV_COLS``. '''
        assert self._template_bank is not None
        by_tid: Dict[str, List[Dict[str, Any]]] = {}
        for d in dedup_dets:
            by_tid.setdefault(str(d['template_id']), []).append(d)

        rows: List[Dict[str, Any]] = []
        for entry in self._template_bank.entries:
            sub = by_tid.get(entry.template_id, [])
            n_tot = len(sub)
            n_known = sum(1 for d in sub if bool(d.get('is_known_event', False)))
            n_new = n_tot - n_known
            scores = [float(d['score']) for d in sub]
            amps = [float(d['median_peak_amp']) for d in sub if np.isfinite(d.get('median_peak_amp', np.nan))]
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
                'n_amp_rejected': int(self._amp_rejected_by_tpl.get(entry.template_id, 0)),
                'max_score': round(float(max(scores)), 4) if scores else float('nan'),
                'median_score': round(float(np.median(scores)), 4) if scores else float('nan'),
                'median_peak_amp': float(np.median(amps)) if amps else float('nan'),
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

        # 1. Global O(N log N) cross-window & cross-template deduplication
        dedup_dets = deduplicate_detections_per_template(
            self._all_detections, trig_int_sec=float(p.get('trig_int_sec', 5.0))
        )
        annotate_best_template(dedup_dets, trig_int_sec=float(p.get('trig_int_sec', 5.0)))

        # 2. Optional Episode / Burst clustering (stamps episode_id onto dedup_dets
        #    BEFORE CSV, plots, ResultBag, and SQL EventCatalog export!)
        export_episodes = bool(p.get('export_burst_episodes', False))
        episodes: List[Dict[str, Any]] = []
        if export_episodes and dedup_dets:
            episodes = summarize_detection_episodes(
                dedup_dets,
                grouping=str(p.get('episode_grouping', 'per_template')),
                max_gap_sec=float(p.get('episode_max_gap_sec', 120.0)),
                min_events=int(p.get('episode_min_events', 5)),
                stamp_detections=True,
            )

        summary_rows = self._build_summary_rows(dedup_dets)

        # 3. Write CSVs & run config JSON
        det_csv = os.path.join(out_dir, 'mf_detections.csv')
        with open(det_csv, 'w', encoding='utf-8', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=list(MF_DETECTION_CSV_COLS), extrasaction='ignore')
            w.writeheader()
            for row in dedup_dets:
                w.writerow(row)

        sum_csv = os.path.join(out_dir, 'mf_template_summary.csv')
        if summary_rows:
            with open(sum_csv, 'w', encoding='utf-8', newline='') as fp:
                w = csv.DictWriter(fp, fieldnames=list(MF_SUMMARY_CSV_COLS), extrasaction='ignore')
                w.writeheader()
                for row in summary_rows:
                    w.writerow(row)

        if export_episodes:
            ep_csv = os.path.join(out_dir, 'mf_burst_episodes.csv')
            with open(ep_csv, 'w', encoding='utf-8', newline='') as fp:
                w = csv.DictWriter(fp, fieldnames=list(MF_EPISODE_CSV_COLS), extrasaction='ignore')
                w.writeheader()
                for row in episodes:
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
                    'n_amp_rejected_total': int(sum(self._amp_rejected_by_tpl.values())),
                    'n_episodes': len(episodes),
                },
                fp,
                indent=2,
                sort_keys=True,
            )

        # 4. Headless OO diagnostic PNGs (main thread only)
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
                    episodes=episodes if export_episodes else None,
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

        # 5. Native pSysmon ResultBag
        if bool(self.pref_manager.get_value('export_result_bag')):
            publish_mf_results(
                detections=dedup_dets,
                summary_rows=summary_rows,
                result_bag=self.result_bag,
                origin_name=self.name,
                origin_resource=origin_resource,
                episodes=episodes if (export_episodes and episodes) else None,
            )

        # 6. Dedicated SQL EventCatalog export (carries ep_0001 tag when episodes enabled)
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
            "MatchedFilterDetectorNode finished: %d deduplicated detections (%d new, %d amp-rej%s) -> %s",
            len(dedup_dets),
            sum(1 for d in dedup_dets if not d.get('is_known_event')),
            int(sum(self._amp_rejected_by_tpl.values())),
            f", {len(episodes)} episodes" if export_episodes else "",
            out_dir,
        )
        self._reset_runtime_state()
        self.initialized = False
