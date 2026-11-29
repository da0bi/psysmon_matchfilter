# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
MatchedFilterTemplateBuilderNode — ``EventLooper`` child node for building
moveout-aware multi-channel waveform templates from pSysmon SQL event catalogs
and phase picks.

Timing & Moveout Formulation
----------------------------
For each catalog event with onset ``ev_t0 = event.start_time``:
  - ``time_reference_mode == 'event_start'``:
        ``t_ref = ev_t0``, ``moveout_sec = 0.0`` on every channel.
  - ``time_reference_mode == 'per_station_picks'``:
        Queries pSysmon SQL ``pick`` table via ``mf_utils.load_event_picks_from_sql``
        (bypassing upstream ``pick/core.py`` SQLAlchemy bugs, matching both
        ``ev_id == event.db_id`` AND manual TraceDisplay picks with ``ev_id IS NULL``,
        and inheriting Z-component picks across 3C E/N/Z channels of the same sensor):
            ``t_ref = t_pick``,   ``moveout_sec = t_pick - ev_t0``.

Each valid channel is cut over ``[t_ref - pre_sec, t_ref + post_sec]``, storing:
  - Lossless ``FLOAT64`` MiniSEED (``tpl_<id>.mseed``) preserving exact physical units
    (raw counts or restituted ``m/s`` from an upstream ``ProcessingStack``).
  - Sibling NumPy metadata archive (``tpl_<id>.npz``) storing ``channels``,
    ``moveout_sec``, ``ref_amp_by_ch`` (exact demeaned peak amplitude per channel),
    ``pre_sec``, ``post_sec``, ``known_event_times_utc``, ``fmin``, ``fmax``.
  - Directory manifest (``mf_templates_index.csv``) and ``ResultBag`` table.

Design Notes
------------
- Supports sub-second stick-slip templates (``post_sec`` down to ``0.10 s`` with
  ``0.10 s`` spin increments) and nanometric physical traces (``NORM_ZERO_FLOOR = 1e-18``).
- ``n_workers`` is intentionally omitted on this node because ``EventLooper``
  feeds short single-event windows (1–30 s) sequentially (~2 ms/event, SQL & disk I/O bound).
- Zero ``ActionItem`` in ``pref_manager`` (100% ``CollectionFileEncoder`` JSON-safe).
'''

from __future__ import annotations

import csv
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from obspy import Stream, Trace, UTCDateTime

import psysmon.core.packageNodes as package_nodes
import psysmon.core.result as ps_result
from psysmon.core.preferences_manager import (
    CheckBoxPrefItem,
    DirBrowsePrefItem,
    FloatSpinPrefItem,
    IntegerSpinPrefItem,
    SingleChoicePrefItem,
    TextEditPrefItem,
)

from .mf_utils import (
    NORM_ZERO_FLOOR,
    format_scnl,
    load_event_picks_from_sql,
    match_station_channel,
    merge_continuous_stream,
    normalize_location,
    prepare_continuous_trace,
    scnl_key,
    show_node_preferences,
)


class MatchedFilterTemplateBuilderNode(package_nodes.LooperCollectionChildNode):
    ''' ``EventLooper`` child node that cuts & indexes moveout-aware templates. '''

    name = 'build matched-filter templates'
    mode = 'looper child'
    category = 'Matched Filter Detection'
    tags = ['matched filter', 'template', 'event', 'looper', 'picks']

    def __init__(self, **args):
        package_nodes.LooperCollectionChildNode.__init__(self, **args)
        self._create_preferences()
        self._reset_runtime_state()

    def _reset_runtime_state(self) -> None:
        self._wrong_looper_aborted: bool = False
        self._last_output_dir: Optional[str] = None
        self._index_rows: List[Dict[str, Any]] = []
        self._template_counter: int = 0

    def _create_preferences(self) -> None:
        # === TAB 1: Timing & Picks ===
        t_page = self.pref_manager.add_page('Timing & Picks')

        ref_grp = t_page.add_group('Template Timing Reference')
        ref_grp.add_item(SingleChoicePrefItem(
            name='time_reference_mode',
            label='time reference mode',
            value='event_start',
            limit=('event_start', 'per_station_picks'),
            tool_tip=(
                'event_start: Cut all channels symmetrically around event.start_time (moveout = 0).\n'
                'per_station_picks: Query SQL picks per sensor (inherited across E/N/Z) and record\n'
                'exact inter-station moveout = t_pick - event.start_time.'
            ),
        ))
        ref_grp.add_item(TextEditPrefItem(
            name='pick_label_filter',
            label='pick label filter (blank=all)',
            value='P',
            tool_tip='Comma/space-separated SQL pick labels to accept (e.g. P or P,Pg,Pn).',
        ))
        ref_grp.add_item(CheckBoxPrefItem(
            name='require_station_pick',
            label='require SQL pick per station (skip unpicked)',
            value=False,
            tool_tip=(
                'Unchecked (default): Stations without a SQL pick fall back to event.start_time\n'
                'with a warning so full network templates are preserved.\n'
                'Checked: Skip stations that lack a matching SQL pick.'
            ),
        ))
        ref_grp.add_item(FloatSpinPrefItem(
            name='pick_time_tol_sec',
            label='unlinked pick search tolerance [s]',
            value=2.0,
            limit=(0.0, 60.0),
            increment=0.5,
            digits=2,
            tool_tip='Margin around [event.start, event.end] when matching TraceDisplay picks with ev_id=NULL.',
        ))

        win_grp = t_page.add_group('Cut Window & EventLooper Margins')
        win_grp.add_item(FloatSpinPrefItem(
            name='pre_sec',
            label='pre-reference time [s]',
            value=2.0,
            limit=(0.0, 300.0),
            increment=0.10,
            digits=2,
            tool_tip='Seconds kept before channel reference time (t_pick or event.start_time; e.g. 0.1–0.2 s for stick-slip bursts).',
        ))
        win_grp.add_item(FloatSpinPrefItem(
            name='post_sec',
            label='post-reference time [s]',
            value=8.0,
            limit=(0.10, 600.0),
            increment=0.10,
            digits=2,
            tool_tip='Seconds kept after channel reference time (down to 0.10 s for short HF stick-slip pulses).',
        ))
        win_grp.add_item(FloatSpinPrefItem(
            name='edge_buffer_sec',
            label='upstream filter edge buffer [s]',
            value=5.0,
            limit=(0.0, 120.0),
            increment=1.0,
            digits=1,
            tool_tip='Extra margin requested from EventLooper to shield upstream ProcessingStack filtering.',
        ))
        win_grp.add_item(FloatSpinPrefItem(
            name='max_pick_offset_sec',
            label='max expected pick moveout [s]',
            value=10.0,
            limit=(0.0, 120.0),
            increment=1.0,
            digits=1,
            tool_tip='Added to post_stream_length in per_station_picks mode so late arrivals are never truncated.',
        ))
        win_grp.add_item(IntegerSpinPrefItem(
            name='min_chans_per_template',
            label='min valid channels per template',
            value=1,
            limit=(1, 200),
            tool_tip='Skip events with fewer valid cut channels than this minimum.',
        ))

        # === TAB 2: Filtering & Output ===
        f_page = self.pref_manager.add_page('Filtering & Output')

        sel_grp = f_page.add_group('Channel Selection & Optional Pre-Filter')
        sel_grp.add_item(TextEditPrefItem(
            name='station_filter',
            label='station filter (blank=all)',
            value='',
            tool_tip='Optional comma/space-separated station codes or globs (e.g. STA1,STA2).',
        ))
        sel_grp.add_item(TextEditPrefItem(
            name='channel_filter',
            label='channel filter (blank=all)',
            value='',
            tool_tip='Optional comma/space-separated channel codes or globs (e.g. HHZ,HHN,HHE or *Z).',
        ))
        sel_grp.add_item(SingleChoicePrefItem(
            name='pre_filter_mode',
            label='pre-filter mode',
            value='none',
            limit=('none', 'manual'),
            tool_tip='none (default): Trust upstream ProcessingStack. manual: Apply bandpass below.',
        ))
        sel_grp.add_item(FloatSpinPrefItem(
            name='fmin',
            label='bandpass fmin [Hz]',
            value=1.0,
            limit=(0.0, 500.0),
            increment=0.5,
            digits=2,
        ))
        sel_grp.add_item(FloatSpinPrefItem(
            name='fmax',
            label='bandpass fmax [Hz]',
            value=10.0,
            limit=(0.0, 1000.0),
            increment=0.5,
            digits=2,
        ))
        sel_grp.add_item(FloatSpinPrefItem(
            name='target_samprate',
            label='resample target [Hz] (0=keep native)',
            value=0.0,
            limit=(0.0, 1000.0),
            increment=10.0,
            digits=1,
        ))

        out_grp = f_page.add_group('Template Archive Output')
        out_grp.add_item(TextEditPrefItem(
            name='template_prefix',
            label='template filename prefix',
            value='tpl',
            tool_tip='Prefix used when naming exported template files (e.g. tpl_ev00042.mseed).',
        ))
        out_grp.add_item(DirBrowsePrefItem(
            name='output_dir',
            label='output directory (blank=looper dir)',
            value='',
            tool_tip='Leave blank to write into <event_looper_dir>/mf_templates/.',
        ))
        out_grp.add_item(CheckBoxPrefItem(
            name='export_result_bag',
            label='publish mf_templates ResultBag CSV',
            value=True,
        ))

    def edit(self) -> None:
        show_node_preferences(self.pref_manager, title='Matched-Filter Template Builder Preferences')

    # ------------------------------------------------------------------
    # Dynamic EventLooper Stream Margin Properties
    # ------------------------------------------------------------------

    @property
    def pre_stream_length(self) -> float:
        pre = float(self.pref_manager.get_value('pre_sec') or 2.0)
        buf = float(self.pref_manager.get_value('edge_buffer_sec') or 5.0)
        return max(0.0, pre + buf)

    @property
    def post_stream_length(self) -> float:
        post = float(self.pref_manager.get_value('post_sec') or 8.0)
        buf = float(self.pref_manager.get_value('edge_buffer_sec') or 5.0)
        mode = str(self.pref_manager.get_value('time_reference_mode') or 'event_start').strip().lower()
        mv_pad = float(self.pref_manager.get_value('max_pick_offset_sec') or 10.0) if mode == 'per_station_picks' else 0.0
        return max(0.10, post + buf + mv_pad)

    # ------------------------------------------------------------------
    # EventLooper Lifecycle
    # ------------------------------------------------------------------

    def initialize(self, **kwargs) -> None:
        package_nodes.LooperCollectionChildNode.initialize(self, **kwargs)
        self._reset_runtime_state()

    def _resolve_output_dir(self, output_dir: Optional[str] = None) -> str:
        pref_dir = str(self.pref_manager.get_value('output_dir') or '').strip()
        if pref_dir:
            return os.path.abspath(os.path.expanduser(pref_dir))
        base = output_dir or self._last_output_dir or getattr(self, 'outputDir', None)
        if not base and self.parent is not None:
            base = getattr(self.parent, 'outputDir', None)
        if not base:
            base = os.getcwd()
        return os.path.join(os.path.abspath(base), 'mf_templates')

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
        if self._wrong_looper_aborted:
            return
        if event is None:
            self.logger.error(
                "MatchedFilterTemplateBuilderNode: Received event=None. "
                "This node must run inside EventLooper (not TimeWindowLooper)."
            )
            self._wrong_looper_aborted = True
            return

        if output_dir:
            self._last_output_dir = output_dir
        if stream is None or len(stream) == 0:
            return

        out_dir = self._resolve_output_dir(output_dir)
        os.makedirs(out_dir, exist_ok=True)

        mode = str(self.pref_manager.get_value('time_reference_mode') or 'event_start').strip().lower()
        pick_labels = str(self.pref_manager.get_value('pick_label_filter') or '')
        require_pick = bool(self.pref_manager.get_value('require_station_pick'))
        pick_tol = float(self.pref_manager.get_value('pick_time_tol_sec') or 2.0)
        pre_sec = float(self.pref_manager.get_value('pre_sec') or 2.0)
        post_sec = float(self.pref_manager.get_value('post_sec') or 8.0)
        min_ch = max(1, int(self.pref_manager.get_value('min_chans_per_template') or 1))
        sta_filter = str(self.pref_manager.get_value('station_filter') or '')
        cha_filter = str(self.pref_manager.get_value('channel_filter') or '')
        pf_mode = str(self.pref_manager.get_value('pre_filter_mode') or 'none').strip().lower()
        fmin = float(self.pref_manager.get_value('fmin') or 0.0) if pf_mode == 'manual' else 0.0
        fmax = float(self.pref_manager.get_value('fmax') or 0.0) if pf_mode == 'manual' else 0.0
        target_sr = float(self.pref_manager.get_value('target_samprate') or 0.0)
        prefix = re.sub(r'[^A-Za-z0-9_\-]+', '_', str(self.pref_manager.get_value('template_prefix') or 'tpl')).strip('_') or 'tpl'

        ev_t0 = UTCDateTime(event.start_time)
        ev_db_id = getattr(event, 'db_id', None)
        picks = {'by_sensor': {}, 'by_station': {}, 'by_scnl': {}}
        if mode == 'per_station_picks':
            picks = load_event_picks_from_sql(
                project=self.project,
                event=event,
                pick_label_filter=pick_labels,
                pick_time_tol_sec=pick_tol,
                log=self.logger,
            )

        merged = merge_continuous_stream(stream)
        tpl_stream = Stream()
        ch_strs: List[str] = []
        moveouts: List[float] = []
        ref_amps: List[float] = []
        samprates: List[float] = []
        picked_stations = 0
        fallback_stations = 0

        for tr in merged:
            k = scnl_key(tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel)
            if not match_station_channel(k[1], k[3], station_filter=sta_filter, channel_filter=cha_filter):
                continue

            sensor_key = (k[0], k[1], k[2])
            if mode == 'per_station_picks':
                t_pick = picks['by_sensor'].get(sensor_key) or picks['by_station'].get(k[1])
                if t_pick is not None:
                    t_ref = t_pick
                    mv = float(t_pick - ev_t0)
                    picked_stations += 1
                elif require_pick:
                    continue
                else:
                    t_ref = ev_t0
                    mv = 0.0
                    fallback_stations += 1
                    self.logger.warning(
                        "Event %s: No SQL pick for sensor %s.%s.%s (cha=%s); "
                        "falling back to event.start_time (moveout=0.0).",
                        ev_db_id, k[0], k[1], k[2], k[3],
                    )
            else:
                t_ref = ev_t0
                mv = 0.0

            data, valid, tr_t0, sr = prepare_continuous_trace(
                tr,
                target_sr=target_sr if target_sr > 0.0 else None,
                pre_filter_mode=pf_mode,
                fmin=fmin,
                fmax=fmax,
                use_1bit=False,
            )
            npts_req = int(round((pre_sec + post_sec) * sr))
            if npts_req < 4:
                continue

            cut_t0 = t_ref - pre_sec
            idx0 = int(round(float(cut_t0 - tr_t0) * sr))
            idx1 = idx0 + npts_req
            if idx0 < 0 or idx1 > data.size:
                self.logger.warning(
                    "Event %s: Channel %s window [%.2f, %.2f] exceeds fetched trace bounds; skipping.",
                    ev_db_id, format_scnl(*k), float(cut_t0 - tr_t0), float(cut_t0 + pre_sec + post_sec - tr_t0),
                )
                continue

            seg_valid = valid[idx0:idx1]
            if not np.all(seg_valid):
                self.logger.warning(
                    "Event %s: Channel %s contains gap/NaN inside template window; skipping.",
                    ev_db_id, format_scnl(*k),
                )
                continue

            seg = np.asarray(data[idx0:idx1], dtype=np.float64).copy()
            seg_demean = seg - np.mean(seg)
            peak_amp = float(np.max(np.abs(seg_demean)))
            if not np.isfinite(peak_amp) or peak_amp <= NORM_ZERO_FLOOR:
                continue

            out_tr = Trace(data=seg)
            out_tr.stats.network = k[0] or 'XX'
            out_tr.stats.station = k[1]
            out_tr.stats.location = normalize_location(k[2])
            out_tr.stats.channel = k[3]
            out_tr.stats.sampling_rate = sr
            out_tr.stats.starttime = tr_t0 + float(idx0) / sr
            tpl_stream.append(out_tr)

            ch_strs.append(format_scnl(out_tr.stats.network, k[1], k[2], k[3]))
            moveouts.append(float(mv))
            ref_amps.append(float(peak_amp))
            samprates.append(float(sr))

        if len(tpl_stream) < min_ch:
            self.logger.info(
                "Event %s (%s): Only %d valid channels (< min_chans=%d); skipping template.",
                ev_db_id, ev_t0.isoformat(), len(tpl_stream), min_ch,
            )
            return

        self._template_counter += 1
        ev_label = f'ev{int(ev_db_id):05d}' if ev_db_id is not None else f'n{self._template_counter:05d}'
        tid = f'{prefix}_{ev_label}'
        mseed_name = f'{tid}.mseed'
        npz_name = f'{tid}.npz'
        mseed_path = os.path.join(out_dir, mseed_name)
        npz_path = os.path.join(out_dir, npz_name)

        tpl_stream.write(mseed_path, format='MSEED', encoding='FLOAT64')
        np.savez(
            npz_path,
            template_id=np.array(tid),
            channels=np.array(ch_strs, dtype=object),
            moveout_sec=np.asarray(moveouts, dtype=np.float64),
            ref_amp_by_ch=np.asarray(ref_amps, dtype=np.float64),
            samprates=np.asarray(samprates, dtype=np.float64),
            pre_sec=np.float64(pre_sec),
            post_sec=np.float64(post_sec),
            event_db_id=np.int64(ev_db_id if ev_db_id is not None else -1),
            event_start_utc=np.array(ev_t0.isoformat()),
            known_event_times_utc=np.asarray([float(ev_t0.timestamp)], dtype=np.float64),
            time_reference_mode=np.array(mode),
            fmin=np.float64(fmin),
            fmax=np.float64(fmax),
        )

        self._index_rows.append({
            'template_id': tid,
            'event_db_id': int(ev_db_id) if ev_db_id is not None else -1,
            'event_start_utc': ev_t0.isoformat(),
            'time_reference_mode': mode,
            'n_chans': len(tpl_stream),
            'n_picked_chans': picked_stations,
            'n_fallback_chans': fallback_stations,
            'pre_sec': float(pre_sec),
            'post_sec': float(post_sec),
            'max_moveout_sec': float(max(abs(m) for m in moveouts)) if moveouts else 0.0,
            'fmin': float(fmin),
            'fmax': float(fmax),
            'mseed_file': mseed_name,
            'npz_file': npz_name,
        })
        self.logger.info(
            "Built template %s (%d ch, mode=%s, max_moveout=%.2f s) -> %s",
            tid, len(tpl_stream), mode,
            max((abs(m) for m in moveouts), default=0.0), mseed_path,
        )

    def cleanup(self, origin_resource=None) -> None:
        if not self._index_rows:
            self.initialized = False
            return

        out_dir = self._resolve_output_dir()
        os.makedirs(out_dir, exist_ok=True)
        idx_csv = os.path.join(out_dir, 'mf_templates_index.csv')

        fieldnames = list(self._index_rows[0].keys())
        with open(idx_csv, 'w', encoding='utf-8', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._index_rows:
                writer.writerow(row)

        if bool(self.pref_manager.get_value('export_result_bag')) and self.result_bag is not None:
            res = ps_result.TableResult(
                name='mf_templates',
                key_name='template_id',
                origin_name=self.name,
                origin_resource=origin_resource or '',
                column_names=fieldnames,
            )
            for row in self._index_rows:
                res.add_row(key=str(row['template_id']), **row)
            self.result_bag.add(res)

        self.logger.info(
            "MatchedFilterTemplateBuilderNode: Exported %d templates + index -> %s",
            len(self._index_rows), idx_csv,
        )
        self._reset_runtime_state()
        self.initialized = False
