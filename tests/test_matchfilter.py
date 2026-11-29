# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Comprehensive 25-test verification suite for psysmon_matchfilter v0.2.0.

Covers:
  - Package discovery & strict import isolation (zero redpy/eqcorrscan/pyplot on load)
  - Overlap-save FFT NCC exactness vs brute-force float64, long templates, gaps
  - Moveout alignment, mixed 100/200 Hz networks, sub-sample refinement
  - Partial station outage (min_chans_active), dead-window MAD=0 guard
  - Relative amplitude & delta-ML accuracy (-1, 0, +1)
  - Harris (2006) SVD Subspace (per_channel & exact joint_network)
  - All 5 template input formats including direct PyTables REDPy .h5 (zero redpy import)
  - ArrayStackingNode(output_mode='replicate') deduplication
  - MatchedFilterTemplateBuilderNode (SQL picks with ev_id & ev_id=None, 3C inheritance)
  - MatchedFilterDetectorNode end-to-end (dedup, SQL EventCatalog, interop tags, plots)
  - pSysmon CollectionFileEncoder JSON round-trip (zero MISSING CONVERTER)
  - TimeWindowLooper chunked=True guard & fast cached padding
  - TraceDisplay MatchedFilterView (CTRL+M/ALT+M, measure(), Matplotlib 3.10 cleanup)
  - pre_filter_mode & DC/band mismatch warning
  - Live EQcorrscan PR #615 MFD & Subspace head-to-head parity + sub-chunking
  - 24-hour x 10-channel x 5-template CPU & RAM performance benchmark
  - Strategy A post-detection amplitude gates, unbiased coherent low-SNR / 1-bit / 0.5-smp HF dML, & preset/encoder round-trip
  - Strategy B pre-correlation masking (DC-safe abs_amp & rel_template), single-station glitch survival in MFD/Subspace(k x k lstsq)/EQcorrscan, over-mask & scale warnings
  - psysmon_redpy normalize_mode ('none'/'rms') ref_amp & proportional crop ref_amp scaling
  - Dense 0.5 s HF stick-slip burst recovery (15/15, 0 FP) & O(N log N) 20,000-event dedup
  - Multi-core Disjoint Time-Tile (n_workers=4 vs 1) MFD & Subspace equivalence, single merge, keep_continuous_curves=False, & in-place partition MAD
  - +1e6 DC cancellation, gap-edge bandpass ringing immunity, & 5e-9 m/s nanometric precision
  - Opt-in burst episode clustering (mf_burst_episodes.csv, ep_0001 SQL tag) & 3-artist vlines TraceDisplay rendering
'''

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np
from obspy import Stream, Trace, UTCDateTime

# Ensure /home/db/Software/psysmon is on sys.path so psysmon_matchfilter imports cleanly
_PARENT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)


# ---------------------------------------------------------------------------
# Synthetic Seismogram Helpers
# ---------------------------------------------------------------------------

def _ricker_wavelet(npts: int, sr: float, f0: float = 4.0, t_peak: float = 1.5, phase: float = 0.0) -> np.ndarray:
    t = np.arange(npts, dtype=np.float64) / sr - t_peak
    env = np.exp(-((np.pi * f0 * t) ** 2))
    sig = env * np.cos(2.0 * np.pi * f0 * t + phase)
    # Taper edges smoothly
    w = np.hanning(npts)
    return (sig * w).astype(np.float64)


def _make_synthetic_event_waveforms(
    n_chans: int = 3,
    srs: list[float] | None = None,
    duration: float = 4.0,
    seed: int = 42,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    srs = srs or [100.0] * n_chans
    waves = []
    for i, sr in enumerate(srs):
        npts = int(round(duration * sr))
        w = (
            _ricker_wavelet(npts, sr, f0=3.5 + 0.7 * i, t_peak=1.0 + 0.15 * i, phase=0.3 * i)
            + 0.45 * _ricker_wavelet(npts, sr, f0=6.0 + 0.5 * i, t_peak=2.1, phase=1.1 + 0.2 * i)
            + 0.05 * rng.standard_normal(npts)
        )
        w = w - np.mean(w)
        w = w / np.max(np.abs(w)) * (1000.0 * (1.0 + 0.2 * i))
        waves.append(w)
    return waves


def _build_continuous_with_events(
    event_waves: list[np.ndarray],
    scnls: list[tuple[str, str, str, str]],
    srs: list[float],
    moveouts: list[float],
    pre_sec: float,
    t_start: UTCDateTime,
    total_dur: float,
    injections: list[tuple[float, float]],  # (t_onset_offset_sec, amp_scale)
    noise_level: float = 25.0,
    seed: int = 123,
) -> Stream:
    rng = np.random.default_rng(seed)
    st = Stream()
    for ch_i, (scnl, sr, mv, wf) in enumerate(zip(scnls, srs, moveouts, event_waves)):
        npts = int(round(total_dur * sr))
        data = rng.standard_normal(npts) * noise_level
        for ev_offset, scale in injections:
            t_seg = ev_offset + mv - pre_sec
            idx_f = t_seg * sr
            idx0 = int(np.floor(idx_f))
            frac = idx_f - idx0
            # Sub-sample fractional delay via Fourier shift when non-integer
            if abs(frac) > 1e-6:
                freqs = np.fft.rfftfreq(len(wf), d=1.0)
                wf_shift = np.fft.irfft(np.fft.rfft(wf) * np.exp(-2j * np.pi * freqs * frac), n=len(wf))
            else:
                wf_shift = wf
            idx1 = idx0 + len(wf_shift)
            if 0 <= idx0 and idx1 <= npts:
                data[idx0:idx1] += scale * wf_shift
        tr = Trace(data=data.astype(np.float64))
        tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel = scnl
        tr.stats.sampling_rate = sr
        tr.stats.starttime = t_start
        st.append(tr)
    return st


# ---------------------------------------------------------------------------
# In-Memory SQLite Mock pSysmon Project for SQL Pick & EventCatalog Tests
# ---------------------------------------------------------------------------

def _make_sqlite_psysmon_project():
    ''' Create a real SQLAlchemy 1.4 in-memory SQLite project using pSysmon's
    real event_catalog, event, detection, detection_to_event, and pick ORMs.
    '''
    from sqlalchemy import Column, Float, ForeignKey, Integer, String, create_engine
    from sqlalchemy.orm import declarative_base, relationship, sessionmaker

    Base = declarative_base()

    class EventCatalogORM(Base):
        __tablename__ = 'event_catalog'
        id = Column(Integer, primary_key=True, autoincrement=True)
        name = Column(String(191), unique=True)
        description = Column(String(255))
        agency_uri = Column(String(255))
        author_uri = Column(String(255))
        creation_time = Column(String(30))

    class EventORM(Base):
        __tablename__ = 'event'
        id = Column(Integer, primary_key=True, autoincrement=True)
        ev_catalog_id = Column(Integer, ForeignKey('event_catalog.id'))
        start_time = Column(Float)
        end_time = Column(Float)
        public_id = Column(String(255))
        pref_origin_id = Column(Integer)
        pref_magnitude_id = Column(Integer)
        pref_focmec_id = Column(Integer)
        tags = Column(String(255))
        ev_type_id = Column(Integer)
        ev_type_certainty = Column(String(50))
        description = Column(String(255))
        comment = Column(String(255))
        agency_uri = Column(String(255))
        author_uri = Column(String(255))
        creation_time = Column(String(30))
        detections = relationship('DetectionToEventORM', lazy='select')

    class DetectionORM(Base):
        __tablename__ = 'detection'
        id = Column(Integer, primary_key=True, autoincrement=True)
        rec_stream_id = Column(Integer)
        start_time = Column(Float)
        end_time = Column(Float)

    class DetectionToEventORM(Base):
        __tablename__ = 'detection_to_event'
        ev_id = Column(Integer, ForeignKey('event.id'), primary_key=True)
        det_id = Column(Integer, ForeignKey('detection.id'), primary_key=True)

    class PickORM(Base):
        __tablename__ = 'pick'
        id = Column(Integer, primary_key=True, autoincrement=True)
        catalog_id = Column(Integer)
        stream_id = Column(Integer)
        ev_id = Column(Integer, nullable=True)
        label = Column(String(50))
        time = Column(Float)
        amp1 = Column(Float)
        amp2 = Column(Float)

    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    # Minimal geometry inventory resolving stream_id -> Channel(scnl=(sta, cha, net, loc))
    stream_map = {
        1: SimpleNamespace(scnl=('STA1', 'HHZ', 'XX', '')),
        2: SimpleNamespace(scnl=('STA2', 'HHZ', 'XX', '')),
        3: SimpleNamespace(scnl=('STA3', 'HHZ', 'XX', '')),
    }

    class FakeInventory:
        def get_channel_from_stream(self, id=None):
            ch = stream_map.get(id)
            return [ch] if ch is not None else []

    project = SimpleNamespace(
        dbTables={
            'event_catalog': EventCatalogORM,
            'event': EventORM,
            'detection': DetectionORM,
            'detection_to_event': DetectionToEventORM,
            'pick': PickORM,
        },
        getDbSession=lambda: Session(),
        geometry_inventory=FakeInventory(),
        activeUser=SimpleNamespace(agency_uri='test_agency', author_uri='tester'),
        _engine=engine,
    )
    return project


# ---------------------------------------------------------------------------
# Test Suite (18 Comprehensive Tests)
# ---------------------------------------------------------------------------

class TestPsysmonMatchFilter(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='mf_test_')
        self._engines = []

    def _new_project(self):
        proj = _make_sqlite_psysmon_project()
        self._engines.append(proj._engine)
        return proj

    def tearDown(self):
        for eng in self._engines:
            try:
                eng.dispose()
            except Exception:
                pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Test 01: Package Discovery & Import Isolation
    # ------------------------------------------------------------------
    def test_01_package_discovery_and_isolation(self):
        # Run clean subprocess verifying zero eqcorrscan/redpy/pyplot imports on load
        code = (
            "import sys; "
            f"sys.path.insert(0, {repr(_PARENT_DIR)}); "
            "import psysmon_matchfilter, psysmon_matchfilter.mf_detector, "
            "psysmon_matchfilter.mf_template_builder, psysmon_matchfilter.plugins_mf_view; "
            "bad = [m for m in ('eqcorrscan', 'redpy', 'matplotlib.pyplot') if m in sys.modules]; "
            "assert not bad, f'Forbidden top-level imports: {bad}'; "
            "print('ISOLATION_OK')"
        )
        res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
        self.assertIn('ISOLATION_OK', res.stdout)

        # Verify pSysmon PackageManager discovers psysmon_matchfilter cleanly
        import psysmon.core.packageSystem as pkg_sys
        pm = pkg_sys.PackageManager(parent=None, packageDirectories=[_PARENT_DIR])
        pm.scan4Package()
        pkg = pm.packages.get('Matched Filter Detection')
        self.assertIsNotNone(pkg, "PackageManager did not discover 'Matched Filter Detection'")
        self.assertIn('matched filter detector', pkg.collectionNodeTemplates)
        self.assertIn('build matched-filter templates', pkg.collectionNodeTemplates)
        plugin_names = [p.__name__ for p in pm.plugins.get('TraceDisplay', [])]
        self.assertIn('MatchedFilterView', plugin_names)

    # ------------------------------------------------------------------
    # Test 02: Overlap-Save NCC Exactness, Auto fft_len, N<L, Gaps
    # ------------------------------------------------------------------
    def test_02_overlap_save_ncc_exactness(self):
        from psysmon_matchfilter.mf_core import overlap_save_ncc_batch

        rng = np.random.default_rng(7)
        N, L = 2000, 600  # Deliberately L > fft_len // 2 when fft_len=512!
        x = rng.standard_normal(N)
        t1 = rng.standard_normal(L)
        t2 = rng.standard_normal(L)
        valid = np.ones(N, dtype=bool)
        # Insert gap and zero-variance flat section inside valid lag range [0..1400]
        valid[900:910] = False
        x[1200:1200 + L + 10] = 5.0  # constant section -> variance == 0

        ncc, v_out = overlap_save_ncc_batch(x, valid, np.vstack([t1, t2]), fft_len=512)
        self.assertEqual(ncc.shape, (2, N - L + 1))

        # Brute-force reference at selected valid & invalid lags
        t1z = (t1 - np.mean(t1)) / np.linalg.norm(t1 - np.mean(t1))
        t2z = (t2 - np.mean(t2)) / np.linalg.norm(t2 - np.mean(t2))
        for j in (0, 50, 299, 1000, 1199):
            if v_out[j]:
                seg = x[j : j + L]
                segz = (seg - np.mean(seg)) / np.linalg.norm(seg - np.mean(seg))
                self.assertAlmostEqual(ncc[0, j], float(np.dot(segz, t1z)), places=6)
                self.assertAlmostEqual(ncc[1, j], float(np.dot(segz, t2z)), places=6)

        # Gap overlap lags must be masked NaN
        self.assertFalse(v_out[900])
        self.assertTrue(np.isnan(ncc[0, 900]))
        # Zero-variance lags must be masked NaN
        self.assertFalse(v_out[1202])
        self.assertTrue(np.isnan(ncc[0, 1202]))

        # N < L guard returns empty cleanly
        ncc_short, v_short = overlap_save_ncc_batch(x[:100], valid[:100], t1[np.newaxis, :])
        self.assertEqual(ncc_short.shape, (1, 0))
        self.assertEqual(v_short.size, 0)

    # ------------------------------------------------------------------
    # Test 03: Moveout Alignment, Mixed 100/200 Hz Rates & Sub-Sample Refinement
    # ------------------------------------------------------------------
    def test_03_moveout_mixed_rates_and_subsample(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        scnls = [('XX', 'STA1', '', 'HHZ'), ('XX', 'STA2', '', 'HHZ'), ('XX', 'STA3', '', 'HHZ')]
        srs = [100.0, 200.0, 100.0]
        moveouts = [0.0, 0.75, 1.40]
        pre_sec = 0.5
        waves = _make_synthetic_event_waveforms(3, srs=srs, duration=4.0, seed=11)

        t0 = UTCDateTime('2025-06-01T00:00:00')
        # Inject event at fractional sub-sample offset: 40.00175 s (= 0.35 sample @ 200 Hz)
        true_offset = 40.00175
        st = _build_continuous_with_events(
            waves, scnls, srs, moveouts, pre_sec, t0, total_dur=120.0,
            injections=[(true_offset, 1.0)], noise_level=15.0, seed=12,
        )

        chs = [
            TemplateChannel(n, s, l, c, sr, wf, moveout_sec=mv, pre_sec=pre_sec)
            for (n, s, l, c), sr, mv, wf in zip(scnls, srs, moveouts, waves)
        ]
        bank = TemplateBank(
            entries=[TemplateBankEntry('tpl_mv', chs, pre_sec=pre_sec, post_sec=3.5, source_format='test', source_path='')],
            source_path='',
        )

        res = scan_mfd_scipy(st, bank, threshold_mode='mad_and_floor', mad_multiplier=6.0, min_score_floor=0.5, min_chans_active=3)
        dets = res['tpl_mv'].detections
        self.assertEqual(len(dets), 1)
        det_t = UTCDateTime(dets[0]['detection_time_utc'])
        err_sec = abs(float(det_t - (t0 + true_offset)))
        self.assertLess(err_sec, 0.003, f"Onset error too large: {err_sec} s")
        self.assertGreater(dets[0]['score'], 0.92)

    # ------------------------------------------------------------------
    # Test 04: Partial Station Outage (min_chans_active)
    # ------------------------------------------------------------------
    def test_04_partial_outage_min_chans_active(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        scnls = [('XX', f'S{i}', '', 'HHZ') for i in range(3)]
        srs = [100.0, 100.0, 100.0]
        waves = _make_synthetic_event_waveforms(3, srs=srs, duration=3.0, seed=21)
        t0 = UTCDateTime('2025-06-01T00:00:00')
        st = _build_continuous_with_events(
            waves, scnls, srs, [0.0, 0.0, 0.0], 0.5, t0, total_dur=90.0,
            injections=[(25.0, 1.0), (60.0, 1.0)], noise_level=15.0, seed=22,
        )
        # Drop 1 channel around t=25s (2 active -> detected), drop 2 channels around t=60s (1 active -> masked)
        st[0].data = np.ma.masked_array(st[0].data, mask=np.zeros(st[0].stats.npts, dtype=bool))
        st[0].data.mask[2000:3200] = True
        st[0].data.mask[5500:6700] = True
        st[1].data = np.ma.masked_array(st[1].data, mask=np.zeros(st[1].stats.npts, dtype=bool))
        st[1].data.mask[5500:6700] = True

        chs = [TemplateChannel(n, s, l, c, 100.0, wf, pre_sec=0.5) for (n, s, l, c), wf in zip(scnls, waves)]
        bank = TemplateBank(entries=[TemplateBankEntry('t1', chs, 0.5, 2.5, 'test', '')], source_path='')

        res = scan_mfd_scipy(st, bank, threshold_mode='fixed', min_score_floor=0.6, min_chans_active=2)
        dets = res['t1'].detections
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]['n_chans_active'], 2)
        self.assertGreater(dets[0]['score'], 0.90)
        self.assertLess(abs(float(UTCDateTime(dets[0]['detection_time_utc']) - (t0 + 25.0))), 0.02)

    # ------------------------------------------------------------------
    # Test 05: Threshold Modes & Dead-Window (MAD == 0) Guard
    # ------------------------------------------------------------------
    def test_05_threshold_modes_and_dead_window_guard(self):
        from psysmon_matchfilter.mf_core import compute_score_threshold, scan_mfd_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        # Constant score array (MAD == 0)
        flat = np.full(1000, 0.05, dtype=np.float64)
        _m, mad, thr_mad = compute_score_threshold(flat, threshold_mode='mad', mad_multiplier=8.0, min_score_floor=0.35)
        self.assertEqual(mad, 0.0)
        self.assertTrue(np.isinf(thr_mad))
        _, _, thr_both = compute_score_threshold(flat, threshold_mode='mad_and_floor', mad_multiplier=8.0, min_score_floor=0.35)
        self.assertAlmostEqual(thr_both, 0.35, places=6)

        # All-zero continuous stream produces 0 detections under all 3 modes
        t0 = UTCDateTime('2025-06-01T00:00:00')
        waves = _make_synthetic_event_waveforms(2, [100.0, 100.0], duration=3.0, seed=31)
        st = Stream()
        chs = []
        for i, wf in enumerate(waves):
            tr = Trace(data=np.zeros(3000, dtype=np.float64))
            tr.stats.network, tr.stats.station, tr.stats.channel, tr.stats.sampling_rate = 'XX', f'Z{i}', 'HHZ', 100.0
            tr.stats.starttime = t0
            st.append(tr)
            chs.append(TemplateChannel('XX', f'Z{i}', '', 'HHZ', 100.0, wf, pre_sec=0.5))
        bank = TemplateBank(entries=[TemplateBankEntry('tz', chs, 0.5, 2.5, 'test', '')], source_path='')
        for mode in ('mad_and_floor', 'mad', 'fixed'):
            res = scan_mfd_scipy(st, bank, threshold_mode=mode, min_chans_active=2)
            self.assertEqual(len(res['tz'].detections), 0)

    # ------------------------------------------------------------------
    # Test 06: Relative Amplitude Ratio & delta-ML Accuracy
    # ------------------------------------------------------------------
    def test_06_relative_amplitude_and_delta_ml(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        scnls = [('XX', f'M{i}', '', 'HHZ') for i in range(3)]
        srs = [100.0, 100.0, 100.0]
        waves = _make_synthetic_event_waveforms(3, srs=srs, duration=3.0, seed=41)
        t0 = UTCDateTime('2025-06-01T00:00:00')
        st = _build_continuous_with_events(
            waves, scnls, srs, [0.0, 0.0, 0.0], 0.5, t0, total_dur=150.0,
            injections=[(25.0, 0.1), (75.0, 1.0), (125.0, 10.0)], noise_level=2.0, seed=42,
        )
        chs = [TemplateChannel(n, s, l, c, 100.0, wf, pre_sec=0.5) for (n, s, l, c), wf in zip(scnls, waves)]
        bank = TemplateBank(entries=[TemplateBankEntry('tml', chs, 0.5, 2.5, 'test', '')], source_path='')

        res = scan_mfd_scipy(st, bank, threshold_mode='fixed', min_score_floor=0.7, min_chans_active=3)
        dets = sorted(res['tml'].detections, key=lambda d: d['detection_timestamp'])
        self.assertEqual(len(dets), 3)
        for det, expected_dml in zip(dets, (-1.0, 0.0, 1.0)):
            self.assertAlmostEqual(det['delta_ml'], expected_dml, delta=0.05)

    # ------------------------------------------------------------------
    # Test 07: Harris (2006) SVD Subspace (per_channel & joint_network)
    # ------------------------------------------------------------------
    def test_07_subspace_svd_per_channel_and_joint_network(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_subspace import build_subspace_basis, scan_subspace_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        scnls = [('XX', 'SUB1', '', 'HHZ'), ('XX', 'SUB2', '', 'HHZ')]
        sr = 100.0
        npts = 300
        # Build two broadband lag-orthogonal waveform modes per channel
        rng_m = np.random.default_rng(707)
        win_taper = np.hanning(npts)
        modes_a = []
        modes_b = []
        for _ in range(2):
            ma = rng_m.standard_normal(npts) * win_taper
            mb = rng_m.standard_normal(npts) * win_taper
            ma -= np.mean(ma)
            ma /= np.linalg.norm(ma)
            mb -= np.mean(mb)
            mb -= np.dot(mb, ma) * ma
            mb /= np.linalg.norm(mb)
            modes_a.append(ma)
            modes_b.append(mb)

        # Family members: weighted mostly toward mode_a (+0.9) with +/-0.45 mode_b variation
        # -> Mean stack cancels mode_b completely!
        aligned_mats = {}
        stack_chs = []
        coeffs = [(0.9, 0.45), (0.9, -0.45), (0.85, 0.50), (0.85, -0.50), (0.95, 0.30), (0.95, -0.30)]
        for i, scnl in enumerate(scnls):
            rows = [ca * modes_a[i] + cb * modes_b[i] for ca, cb in coeffs]
            aligned_mats[scnl] = np.vstack(rows)
            stack_chs.append(TemplateChannel(*scnl, sr, np.mean(rows, axis=0), pre_sec=0.5))

        entry = TemplateBankEntry(
            'fam_sub', stack_chs, 0.5, 2.5, 'redpy_aligned', '',
            aligned_events=aligned_mats,
        )
        bank = TemplateBank(entries=[entry], source_path='')

        # Inject a pure mode_b event (orthogonal to rank-1 stack, 100% inside rank-2 subspace!)
        t0 = UTCDateTime('2025-06-01T00:00:00')
        st = _build_continuous_with_events(
            [m * 500.0 for m in modes_b], scnls, [sr, sr], [0.0, 0.0], 0.5, t0, total_dur=80.0,
            injections=[(35.0, 1.0)], noise_level=5.0, seed=55,
        )

        # Rank-1 MFD fails to see pure mode_b
        mfd_res = scan_mfd_scipy(st, bank, threshold_mode='fixed', min_score_floor=0.5, min_chans_active=2)
        self.assertEqual(len(mfd_res['fam_sub'].detections), 0)

        # Both per_channel and joint_network rank-2 subspace detect it cleanly with z > 0.85!
        for agg in ('per_channel', 'joint_network'):
            bcache = {}
            sub_res = scan_subspace_scipy(
                st, bank,
                subspace_aggregation=agg,
                subspace_energy_threshold=0.95,
                subspace_max_dim=3,
                threshold_mode='fixed',
                min_score_floor=0.6,
                min_chans_active=2,
                basis_cache=bcache,
            )
            b = bcache['fam_sub']
            self.assertEqual(b.dimension, 2)
            self.assertGreaterEqual(b.energy_captured, 0.95)
            # Check orthonormality
            if agg == 'per_channel':
                for U in b.basis_by_ch.values():
                    np.testing.assert_allclose(U @ U.T, np.eye(U.shape[0]), atol=1e-6)
            dets = sub_res['fam_sub'].detections
            self.assertEqual(len(dets), 1, f"Subspace ({agg}) missed mode_b event")
            self.assertGreater(dets[0]['score'], 0.85)
            self.assertLess(abs(float(UTCDateTime(dets[0]['detection_time_utc']) - (t0 + 35.0))), 0.02)

    # ------------------------------------------------------------------
    # Test 08: All 5 Template Formats + Direct PyTables .h5 (Zero redpy Import)
    # ------------------------------------------------------------------
    def test_08_template_ingestion_all_5_formats_and_zero_redpy_h5(self):
        import tables
        from psysmon_matchfilter.mf_templates import load_template_bank

        waves = _make_synthetic_event_waveforms(2, [100.0, 100.0], duration=4.0, seed=61)
        t_ref = UTCDateTime('2025-05-01T12:00:00')

        # 1) psysmon_redpy family stack (.mseed + .npz with '--' location + sibling _meta.csv)
        d_stack = os.path.join(self.tmpdir, 'redpy_stacks')
        os.makedirs(d_stack)
        st1 = Stream([
            Trace(waves[0] / np.max(np.abs(waves[0])), {'network': 'XX', 'station': 'ST1', 'location': '', 'channel': 'HHZ', 'sampling_rate': 100.0, 'starttime': t_ref}),
            Trace(waves[1] / np.max(np.abs(waves[1])), {'network': 'XX', 'station': 'ST2', 'location': '', 'channel': 'HHZ', 'sampling_rate': 100.0, 'starttime': t_ref}),
        ])
        st1.write(os.path.join(d_stack, 'fam00001_stack.mseed'), format='MSEED', encoding='FLOAT64')
        np.savez(
            os.path.join(d_stack, 'fam00001_stack.npz'),
            pre_sec=np.float64(1.0), post_sec=np.float64(3.0),
            channels=np.array(['XX.ST1.--.HHZ', 'XX.ST2.--.HHZ'], dtype=object),
            samprates=np.array([100.0, 100.0]),
            align_mode=np.array('per_channel'),
            stack_operator=np.array('linear'),
            fmin=np.float64(1.0), fmax=np.float64(10.0),
        )
        with open(os.path.join(d_stack, 'fam00001_aligned_events_meta.csv'), 'w', encoding='utf-8', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=['aligned_time_utc', 'scnl', 'scale_factor'])
            w.writeheader()
            w.writerow({'aligned_time_utc': '2025-05-01T12:00:00', 'scnl': 'XX.ST1.--.HHZ', 'scale_factor': '1250.0'})
            w.writerow({'aligned_time_utc': '2025-05-01T12:00:00', 'scnl': 'XX.ST2.--.HHZ', 'scale_factor': '1500.0'})
            w.writerow({'aligned_time_utc': '2025-05-01T12:05:00', 'scnl': 'XX.ST1.--.HHZ', 'scale_factor': '1350.0'})

        b_stack = load_template_bank(d_stack, crop_pre_sec=0.5, crop_post_sec=2.0)
        self.assertEqual(len(b_stack), 1)
        e1 = b_stack.entries[0]
        self.assertEqual(e1.source_format, 'redpy_stack')
        self.assertEqual(e1.channels[0].location, '')
        self.assertAlmostEqual(e1.channels[0].ref_amp, 1300.0, places=1)
        self.assertEqual(len(e1.known_event_times_utc), 2)
        self.assertEqual(e1.channels[0].npts, 250)  # cropped 0.5 + 2.0 s @ 100 Hz
        self.assertTrue(any('per_channel' in msg for msg in b_stack.warnings))

        # 2) psysmon_redpy aligned stream (.pkl)
        d_al = os.path.join(self.tmpdir, 'redpy_aligned')
        os.makedirs(d_al)
        st_al = Stream()
        for k_ev in range(3):
            for idx, sta in enumerate(('ST1', 'ST2')):
                tr = Trace(waves[idx] * (1.0 + 0.1 * k_ev), {'network': 'XX', 'station': sta, 'location': '', 'channel': 'HHZ', 'sampling_rate': 100.0, 'starttime': t_ref + k_ev * 60})
                tr.stats.redpy = {'aligned_time_utc': (t_ref + k_ev * 60).isoformat(), 'scale_factor': 900.0}
                st_al.append(tr)
        st_al.write(os.path.join(d_al, 'fam00002_aligned.pkl'), format='PICKLE')
        b_al = load_template_bank(d_al)
        self.assertEqual(len(b_al), 1)
        self.assertEqual(b_al.entries[0].source_format, 'redpy_aligned')
        self.assertEqual(b_al.entries[0].n_aligned_events, 3)

        # 3) Direct PyTables REDPy .h5 (ZERO redpy import!)
        h5_path = os.path.join(self.tmpdir, 'synthetic_redpy.h5')
        wshape, winlen, nsta = 600, 300, 2
        with tables.open_file(h5_path, mode='w') as h5:
            grp = h5.create_group('/', 'volcano', 'REDPy Group')
            rdef = {
                'id': tables.Int32Col(pos=0),
                'startTime': tables.StringCol(itemsize=32, pos=1),
                'startTimeMPL': tables.Float64Col(pos=2),
                'waveform': tables.Float32Col(shape=(wshape * nsta,), pos=3),
                'windowStart': tables.Int32Col(pos=4),
                'windowAmp': tables.Float64Col(shape=(nsta,), pos=5),
            }
            rtable = h5.create_table(grp, 'repeaters', rdef)
            rtable.attrs.scnl = [['ST1', 'ST2'], ['HHZ', 'HHZ'], ['XX', 'XX'], ['--', '--']]
            rtable.attrs.samprate = 100.0
            rtable.attrs.winlen = winlen
            rtable.attrs.ptrig = 1.0
            rtable.attrs.fmin = 1.0
            rtable.attrs.fmax = 10.0
            for rid in range(3):
                row = rtable.row
                row['id'] = rid
                row['startTime'] = (t_ref + rid * 120).isoformat()
                row['startTimeMPL'] = 0.0
                buf = np.zeros((nsta, wshape), dtype=np.float32)
                buf[0, 100:100 + winlen] = waves[0][:winlen]
                buf[1, 100:100 + winlen] = waves[1][:winlen]
                row['waveform'] = buf.ravel()
                row['windowStart'] = 100
                row['windowAmp'] = np.array([1100.0, 1300.0])
                row.append()
            rtable.flush()

            fdef = {'members': tables.StringCol(itemsize=64, pos=0), 'core': tables.Int32Col(pos=1)}
            ftable = h5.create_table(grp, 'families', fdef)
            frow = ftable.row
            frow['members'] = '0 1 2'
            frow['core'] = 0
            frow.append()
            ftable.flush()

        # Verify direct .h5 load NEVER imports redpy (subprocess check + in-process check)
        sub_code = (
            "import sys; "
            f"sys.path.insert(0, {repr(_PARENT_DIR)}); "
            "from psysmon_matchfilter.mf_templates import load_template_bank; "
            f"b = load_template_bank({repr(h5_path)}); "
            "assert 'redpy' not in sys.modules, 'redpy was imported!'; "
            "assert len(b) == 1 and b.entries[0].n_aligned_events == 3; "
            "print('H5_ZERO_REDPY_OK')"
        )
        sub_res = subprocess.run([sys.executable, '-c', sub_code], capture_output=True, text=True, check=True)
        self.assertIn('H5_ZERO_REDPY_OK', sub_res.stdout)

        b_h5 = load_template_bank(h5_path)
        self.assertEqual(b_h5.entries[0].source_format, 'redpy_h5')
        self.assertEqual(b_h5.entries[0].channels[0].location, '')
        self.assertAlmostEqual(b_h5.entries[0].channels[0].ref_amp, 1100.0, places=1)

        # 4) Generic .mseed
        gen_path = os.path.join(self.tmpdir, 'custom_tpl.mseed')
        st1.write(gen_path, format='MSEED', encoding='FLOAT64')
        b_gen = load_template_bank(gen_path)
        self.assertEqual(len(b_gen), 1)
        self.assertEqual(b_gen.entries[0].source_format, 'generic_stream')

    # ------------------------------------------------------------------
    # Test 09: ArrayStackingNode(output_mode='replicate') Deduplication
    # ------------------------------------------------------------------
    def test_09_array_stacking_replicate_deduplication(self):
        from psysmon_matchfilter.mf_templates import TemplateChannel
        from psysmon_matchfilter.mf_utils import match_template_channels_to_stream

        rng = np.random.default_rng(99)
        beam = rng.standard_normal(1000)
        sta2 = rng.standard_normal(1000)
        t0 = UTCDateTime('2025-06-01T00:00:00')

        # Replicate AP231 beam across locations A, B, C (mimicking ArrayStackingNode replicate)
        st = Stream([
            Trace(beam.copy(), {'network': 'XX', 'station': 'AP231', 'location': 'A', 'channel': 'DPZ', 'sampling_rate': 100.0, 'starttime': t0}),
            Trace(beam.copy(), {'network': 'XX', 'station': 'AP231', 'location': 'B', 'channel': 'DPZ', 'sampling_rate': 100.0, 'starttime': t0}),
            Trace(beam.copy(), {'network': 'XX', 'station': 'AP231', 'location': 'C', 'channel': 'DPZ', 'sampling_rate': 100.0, 'starttime': t0}),
            Trace(sta2.copy(), {'network': 'XX', 'station': 'STA2', 'location': '', 'channel': 'DPZ', 'sampling_rate': 100.0, 'starttime': t0}),
        ])
        # Template built with replace mode (empty location) + duplicate template channel guard
        tchs = [
            TemplateChannel('XX', 'AP231', '', 'DPZ', 100.0, beam[:200]),
            TemplateChannel('XX', 'AP231', 'X', 'DPZ', 100.0, beam[:200]),
            TemplateChannel('XX', 'STA2', '', 'DPZ', 100.0, sta2[:200]),
        ]
        matched = match_template_channels_to_stream(tchs, st, ignore_network_location=True)
        # AP231.B and AP231.C are identical duplicates of AP231.A -> skipped! Exactly 2 unique traces!
        self.assertEqual(len(matched), 2)
        self.assertEqual({tr.stats.station for _, tr in matched}, {'AP231', 'STA2'})

    # ------------------------------------------------------------------
    # Test 10: MatchedFilterTemplateBuilderNode (SQL Picks, ev_id=None, 3C)
    # ------------------------------------------------------------------
    def test_10_template_builder_node_event_start_and_picks(self):
        from psysmon_matchfilter.mf_template_builder import MatchedFilterTemplateBuilderNode
        from psysmon_matchfilter.mf_templates import load_template_bank
        import psysmon.core.result as ps_result

        project = self._new_project()
        ev_t0 = UTCDateTime('2025-06-01T01:00:00')

        # Insert 1 linked pick (ev_id=7 on STA1.HHZ at +0.5s) and 1 unlinked TraceDisplay pick
        # (ev_id=None on STA2.HHZ at +1.2s); leave STA3 unpicked!
        sess = project.getDbSession()
        PickORM = project.dbTables['pick']
        sess.add(PickORM(catalog_id=1, stream_id=1, ev_id=7, label='P', time=float((ev_t0 + 0.5).timestamp)))
        sess.add(PickORM(catalog_id=1, stream_id=2, ev_id=None, label='P', time=float((ev_t0 + 1.2).timestamp)))
        sess.commit()
        sess.close()

        # Synthetic 3C traces on STA1 (HHZ, HHN, HHE), 1C on STA2 (HHZ), 1C on STA3 (HHZ)
        t_st = ev_t0 - 15.0
        rng = np.random.default_rng(77)
        st = Stream()
        for sta, cha in (('STA1', 'HHZ'), ('STA1', 'HHN'), ('STA1', 'HHE'), ('STA2', 'HHZ'), ('STA3', 'HHZ')):
            tr = Trace(rng.standard_normal(4000) * 500.0, {
                'network': 'XX', 'station': sta, 'location': '', 'channel': cha,
                'sampling_rate': 100.0, 'starttime': t_st,
            })
            st.append(tr)

        fake_event = SimpleNamespace(
            db_id=7,
            start_time=ev_t0,
            end_time=ev_t0 + 5.0,
            detections=[SimpleNamespace(rec_stream_id=1, channel=None)],
            assign_channel_to_detections=lambda inv: setattr(fake_event.detections[0], 'channel', inv.get_channel_from_stream(id=1)[0]),
        )

        # Case A: require_station_pick=False (default) -> all 5 channels kept, 3C inherits STA1 pick, STA3 falls back
        out_a = os.path.join(self.tmpdir, 'tpl_out_a')
        node = MatchedFilterTemplateBuilderNode(project=project)
        node.pref_manager.set_value('time_reference_mode', 'per_station_picks')
        node.pref_manager.set_value('require_station_pick', False)
        node.pref_manager.set_value('pre_sec', 1.0)
        node.pref_manager.set_value('post_sec', 4.0)
        node.pref_manager.set_value('output_dir', out_a)
        node.result_bag = ps_result.ResultBag()

        # Verify late-pick padding margin on EventLooper properties
        self.assertGreaterEqual(node.post_stream_length, 4.0 + 5.0 + 10.0)
        self.assertGreaterEqual(node.pre_stream_length, 1.0 + 5.0)

        node.initialize()
        node.execute(st, event=fake_event, output_dir=out_a)
        node.cleanup()

        # Verify detection channel was assigned via assign_channel_to_detections
        self.assertIsNotNone(fake_event.detections[0].channel)

        # Reload built templates via mf_templates (Format 1: mf_builder)
        bank_a = load_template_bank(out_a)
        self.assertEqual(len(bank_a), 1)
        ch_mv = {(c.station, c.channel): c.moveout_sec for c in bank_a.entries[0].channels}
        self.assertEqual(len(ch_mv), 5)
        # 3C moveout inheritance on STA1 (HHZ, HHN, HHE all == 0.5 s!)
        self.assertAlmostEqual(ch_mv[('STA1', 'HHZ')], 0.5, places=4)
        self.assertAlmostEqual(ch_mv[('STA1', 'HHN')], 0.5, places=4)
        self.assertAlmostEqual(ch_mv[('STA1', 'HHE')], 0.5, places=4)
        # Manual ev_id=None pick matched on STA2 (== 1.2 s!)
        self.assertAlmostEqual(ch_mv[('STA2', 'HHZ')], 1.2, places=4)
        # Fallback on STA3 (== 0.0 s!)
        self.assertAlmostEqual(ch_mv[('STA3', 'HHZ')], 0.0, places=4)

        # Case B: require_station_pick=True -> unpicked STA3 skipped (4 channels kept)
        out_b = os.path.join(self.tmpdir, 'tpl_out_b')
        node_b = MatchedFilterTemplateBuilderNode(project=project)
        node_b.pref_manager.set_value('time_reference_mode', 'per_station_picks')
        node_b.pref_manager.set_value('require_station_pick', True)
        node_b.pref_manager.set_value('pre_sec', 1.0)
        node_b.pref_manager.set_value('post_sec', 4.0)
        node_b.pref_manager.set_value('output_dir', out_b)
        node_b.initialize()
        node_b.execute(st, event=fake_event, output_dir=out_b)
        node_b.cleanup()
        bank_b = load_template_bank(out_b)
        self.assertEqual(len(bank_b.entries[0].channels), 4)
        self.assertNotIn('STA3', {c.station for c in bank_b.entries[0].channels})

    # ------------------------------------------------------------------
    # Test 11: MatchedFilterDetectorNode End-to-End (Dedup, SQL, Plots, Interop)
    # ------------------------------------------------------------------
    def test_11_detector_node_end_to_end_sql_and_interop(self):
        from psysmon_matchfilter.mf_detector import MatchedFilterDetectorNode
        import psysmon.core.result as ps_result

        project = self._new_project()
        t0 = UTCDateTime('2025-06-01T00:00:00')
        scnls = [('XX', 'D1', '', 'HHZ'), ('XX', 'D2', '', 'HHZ')]
        waves1 = _make_synthetic_event_waveforms(2, [100.0, 100.0], duration=3.0, seed=101)
        # Second correlated template (0.75 * waves1 + small diff) to trigger cross-template dedup
        waves2 = [0.75 * w + 0.25 * np.roll(w, 3) for w in waves1]

        tpl_dir = os.path.join(self.tmpdir, 'tpls')
        os.makedirs(tpl_dir)
        for fam_i, wset in ((1, waves1), (2, waves2)):
            st_t = Stream([
                Trace(wset[0], {'network': 'XX', 'station': 'D1', 'location': '', 'channel': 'HHZ', 'sampling_rate': 100.0, 'starttime': t0}),
                Trace(wset[1], {'network': 'XX', 'station': 'D2', 'location': '', 'channel': 'HHZ', 'sampling_rate': 100.0, 'starttime': t0}),
            ])
            st_t.write(os.path.join(tpl_dir, f'fam{fam_i:05d}_stack.mseed'), format='MSEED', encoding='FLOAT64')
            np.savez(
                os.path.join(tpl_dir, f'fam{fam_i:05d}_stack.npz'),
                pre_sec=np.float64(0.5), post_sec=np.float64(2.5),
                channels=np.array(['XX.D1.--.HHZ', 'XX.D2.--.HHZ'], dtype=object),
                samprates=np.array([100.0, 100.0]),
            )
            with open(os.path.join(tpl_dir, f'fam{fam_i:05d}_aligned_events_meta.csv'), 'w', encoding='utf-8', newline='') as fp:
                w = csv.DictWriter(fp, fieldnames=['aligned_time_utc', 'scnl', 'scale_factor'])
                w.writeheader()
                w.writerow({'aligned_time_utc': (t0 + 25.0).isoformat(), 'scnl': 'XX.D1.--.HHZ', 'scale_factor': '1000.0'})

        # Build 120s stream with 1 known event (t=25s) + 1 boundary event (t=60.002s straddling 60s window split!)
        full_st = _build_continuous_with_events(
            waves1, scnls, [100.0, 100.0], [0.0, 0.0], 0.5, t0, total_dur=130.0,
            injections=[(25.0, 1.0), (60.002, 1.2)], noise_level=15.0, seed=102,
        )

        out_dir = os.path.join(self.tmpdir, 'det_out')
        node = MatchedFilterDetectorNode(project=project)
        node.pref_manager.set_value('template_source_dir', tpl_dir)
        node.pref_manager.set_value('threshold_mode', 'fixed')
        node.pref_manager.set_value('min_score_floor', 0.50)
        node.pref_manager.set_value('min_chans_active', 2)
        node.pref_manager.set_value('output_dir', out_dir)
        node.pref_manager.set_value('psysmon_output_catalog_name', 'mf_test_cat')
        node.pref_manager.set_value('catalog_dedup_mode', 'best_template')
        node.result_bag = ps_result.ResultBag()

        node.initialize()
        # Simulate 2 consecutive overlapping TimeWindowLooper windows split at t0 + 60.0
        win1 = full_st.slice(t0, t0 + 70.0)
        win2 = full_st.slice(t0 + 50.0, t0 + 130.0)
        node.execute(win1, process_limits=(t0, t0 + 60.0))
        node.execute(win2, process_limits=(t0 + 60.0, t0 + 120.0))
        node.cleanup()

        # Verify CSVs, plots, and ResultBag
        det_csv = os.path.join(out_dir, 'mf_detections.csv')
        self.assertTrue(os.path.isfile(det_csv))
        with open(det_csv, 'r', encoding='utf-8') as fp:
            rows = list(csv.DictReader(fp))
        # Both templates detect both events -> 4 rows total, exactly 2 marked is_best_template=True (fam00001 wins!)
        self.assertEqual(len(rows), 4)
        best_rows = [r for r in rows if r['is_best_template'] == 'True']
        self.assertEqual(len(best_rows), 2)
        self.assertTrue(all(r['template_id'] == 'fam00001' for r in best_rows))
        self.assertEqual(sum(1 for r in best_rows if r['is_known_event'] == 'True'), 1)
        self.assertEqual(sum(1 for r in best_rows if r['is_known_event'] == 'False'), 1)

        # Verify headless plots created
        plots_dir = os.path.join(out_dir, 'plots')
        for pname in ('mf_timeline.png', 'mf_score_hist.png', 'mf_templates_summary.png', 'mf_top_detections_fam00001.png'):
            pp = os.path.join(plots_dir, pname)
            self.assertTrue(os.path.isfile(pp) and os.path.getsize(pp) > 1000, f"Missing/empty plot: {pname}")

        # Verify SQL EventCatalog contents, min_event_length >= 1.01 s, and zero-padded fam_00001 tag
        sess = project.getDbSession()
        cat_row = sess.query(project.dbTables['event_catalog']).filter_by(name='mf_test_cat').first()
        self.assertIsNotNone(cat_row)
        self.assertEqual(cat_row.author_uri, 'matchfilter')
        ev_rows = sess.query(project.dbTables['event']).filter_by(ev_catalog_id=cat_row.id).all()
        self.assertEqual(len(ev_rows), 2)  # best_template dedup avoided 4 overlapping boxes!
        for er in ev_rows:
            self.assertGreaterEqual(er.end_time - er.start_time, 1.01)
            self.assertIn('fam_00001', er.tags)
            self.assertIn('matchfilter', er.tags)

        # Verify non-matchfilter SQL catalog overwrite guard
        sess.add(project.dbTables['event_catalog'](name='analyst_cat', author_uri='analyst', description='Manual catalog'))
        sess.commit()
        sess.close()

        from psysmon_matchfilter.mf_utils import export_detections_to_psysmon_catalog
        n_written = export_detections_to_psysmon_catalog(
            rows, project, catalog_name='analyst_cat', export_mode='replace_catalog'
        )
        self.assertEqual(n_written, 0)

    # ------------------------------------------------------------------
    # Test 12: CollectionFileEncoder JSON Round-Trip (Zero MISSING CONVERTER)
    # ------------------------------------------------------------------
    def test_12_collection_file_encoder_roundtrip(self):
        from psysmon.core.json_util import CollectionFileEncoder
        from psysmon_matchfilter.mf_detector import MatchedFilterDetectorNode
        from psysmon_matchfilter.mf_template_builder import MatchedFilterTemplateBuilderNode

        for cls in (MatchedFilterDetectorNode, MatchedFilterTemplateBuilderNode):
            node = cls()
            encoded = json.dumps(node.pref_manager, cls=CollectionFileEncoder)
            self.assertNotIn('MISSING CONVERTER', encoded, f"{cls.__name__} failed CollectionFileEncoder serialization!")

    # ------------------------------------------------------------------
    # Test 13: TimeWindowLooper chunked=True Guard & Fast Cached Padding
    # ------------------------------------------------------------------
    def test_13_chunked_looper_guard_and_cached_padding(self):
        from psysmon_matchfilter.mf_detector import MatchedFilterDetectorNode

        # Create dummy .npz template to exercise cached padding
        npz_path = os.path.join(self.tmpdir, 'fam00001_stack.npz')
        np.savez(npz_path, pre_sec=np.float64(3.0), post_sec=np.float64(12.0), moveout_sec=np.array([0.0, 2.0]))

        fake_parent = SimpleNamespace(
            pref_manager=SimpleNamespace(get_value=lambda k: True if k == 'chunked' else False)
        )
        node = MatchedFilterDetectorNode()
        node.parent = fake_parent
        node.pref_manager.set_value('template_source_file', npz_path)

        # First call populates cache; subsequent calls must be < 5 ms
        pre1, post1 = node.pre_stream_length, node.post_stream_length
        self.assertGreaterEqual(pre1, 10.0)   # 3 + 2 + 5
        self.assertGreaterEqual(post1, 19.0)  # 12 + 2 + 5
        t_start = time.perf_counter()
        for _ in range(50):
            _ = node.pre_stream_length
            _ = node.post_stream_length
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.assertLess(elapsed_ms, 25.0, f"50 cached padding lookups took {elapsed_ms:.1f} ms")

        # Verify chunked=True emits warning
        with self.assertLogs(node.logger.name, level='WARNING') as cm:
            node._check_looper_chunked_guard(channels=None)
        self.assertTrue(any('chunked=True' in m for m in cm.output))

    # ------------------------------------------------------------------
    # Test 14: TraceDisplay MatchedFilterView Plugin & MeasurePoint ('M')
    # ------------------------------------------------------------------
    def test_14_tracedisplay_view_plugin_headless(self):
        from matplotlib.figure import Figure
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
        from psysmon_matchfilter.mf_utils import load_mf_preset, save_mf_preset
        from psysmon_matchfilter.plugins_mf_view import (
            MatchedFilterView,
            MatchedFilterViewNode,
            decimate_minmax_for_plot,
            run_view_scan,
        )

        # Verify plugin shortcuts, defaults & preset JSON round-trip
        plugin = MatchedFilterView()
        self.assertEqual(plugin.accelerator_string, 'CTRL+M')
        self.assertEqual(plugin.pref_accelerator_string, 'ALT+M')
        self.assertEqual(plugin.pref_manager.get_value('display_mode'), 'network_and_channel')
        self.assertIs(plugin.getViewClass(), MatchedFilterViewNode)

        preset_path = os.path.join(self.tmpdir, 'mf_preset.json')
        save_mf_preset(preset_path, plugin._collect_params())
        loaded_preset = load_mf_preset(preset_path)
        self.assertEqual(loaded_preset['detection_mode'], 'mfd')
        self.assertEqual(loaded_preset['threshold_mode'], 'mad_and_floor')

        # Decimation preserves peaks cleanly
        tx = np.arange(250000, dtype=np.float64)
        vx = np.zeros(250000, dtype=np.float64)
        vx[123456] = 0.99
        dt, dv = decimate_minmax_for_plot(tx, vx, max_points=10000)
        self.assertLessEqual(dv.size, 10000)
        self.assertAlmostEqual(float(np.max(dv)), 0.99, places=6)

        # Headless ViewNode plot_mf_result + measure(event) + Matplotlib 3.10 annotation cleanup
        scnls = [('XX', 'V1', '', 'HHZ'), ('XX', 'V2', '', 'HHZ')]
        waves = _make_synthetic_event_waveforms(2, [100.0, 100.0], duration=3.0, seed=141)
        t0 = UTCDateTime('2025-06-01T00:00:00')
        st = _build_continuous_with_events(
            waves, scnls, [100.0, 100.0], [0.0, 0.0], 0.5, t0, total_dur=60.0,
            injections=[(30.0, 1.0)], noise_level=15.0, seed=142,
        )
        chs = [TemplateChannel(*sc, 100.0, wf, pre_sec=0.5) for sc, wf in zip(scnls, waves)]
        bank = TemplateBank(entries=[TemplateBankEntry('tv', chs, 0.5, 2.5, 'test', '')], source_path='')
        primary_res, other_dets = run_view_scan(st, bank, {'threshold_mode': 'fixed', 'min_score_floor': 0.5, 'min_chans_active': 2})
        self.assertIsNotNone(primary_res)

        # Verify ViewNode.__init__ accepts snake_case parent_viewport matching psysmon ViewNode
        import inspect
        sig = inspect.signature(MatchedFilterViewNode.__init__)
        self.assertIn('parent_viewport', sig.parameters)

        # Lightweight unbound instance exercising Matplotlib 3.10 methods without X11 window
        fig = Figure(figsize=(6, 2))
        ax = fig.add_subplot(1, 1, 1)
        vn = MatchedFilterViewNode.__new__(MatchedFilterViewNode)
        vn.plot_panel = SimpleNamespace(axes=ax)
        vn.annotation_artists = []
        vn._net_line = None
        vn._ch_line = None
        vn._thr_line = None
        vn._floor_line = None
        vn._hud_text = None
        vn._dynamic_artists = []
        vn._measure_times = None
        vn._measure_net = None
        vn._measure_ch = None
        vn._measure_mode = 'mfd'

        vn.plot_mf_result(primary_res, other_dets, scnls[0], display_mode='network_and_channel')
        meas = vn.measure(SimpleNamespace(xdata=(t0 + 30.0).timestamp))
        self.assertIsNotNone(meas)
        self.assertEqual(len(meas), 2)
        self.assertGreater(meas[0]['xy'][1], 0.85)  # network CC near peak

        # Matplotlib 3.10 annotation add & clear without ArtistList.remove() error
        vn.plot_annotation_vline((t0 + 30.0).timestamp, parent_rid='test', key='ev1', label='E1')
        vn.plot_annotation_vspan((t0 + 29.0).timestamp, (t0 + 31.0).timestamp, parent_rid='test', key='ev1')
        self.assertEqual(len(vn.annotation_artists), 2)
        vn.clear_annotation_artist(parent_rid='test')
        self.assertEqual(len(vn.annotation_artists), 0)

    # ------------------------------------------------------------------
    # Test 15: pre_filter_mode & DC/Bandpass Mismatch Warning
    # ------------------------------------------------------------------
    def test_15_prefilter_mode_and_dc_mismatch_warning(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
        from psysmon_matchfilter.mf_utils import check_stream_filter_mismatch

        scnls = [('XX', 'PF1', '', 'HHZ'), ('XX', 'PF2', '', 'HHZ')]
        waves = _make_synthetic_event_waveforms(2, [100.0, 100.0], duration=3.0, seed=151)
        t0 = UTCDateTime('2025-06-01T00:00:00')
        st = _build_continuous_with_events(
            waves, scnls, [100.0, 100.0], [0.0, 0.0], 0.5, t0, total_dur=60.0,
            injections=[(30.0, 1.0)], noise_level=10.0, seed=152,
        )
        # Add huge DC offset + low-freq drift mimicking unfiltered raw data
        for tr in st:
            t = np.arange(tr.stats.npts) / 100.0
            tr.data = tr.data + 1e5 + 3000.0 * np.sin(2.0 * np.pi * 0.05 * t)

        chs = [TemplateChannel(*sc, 100.0, wf, pre_sec=0.5) for sc, wf in zip(scnls, waves)]
        bank = TemplateBank(
            entries=[TemplateBankEntry('tpf', chs, 0.5, 2.5, 'test', '', fmin=1.0, fmax=15.0)],
            source_path='',
        )

        # pre_filter_mode='none' warns on DC mismatch
        warned = check_stream_filter_mismatch(st, bank, pre_filter_mode='none')
        self.assertTrue(warned)

        # pre_filter_mode='template_band' removes drift & recovers event cleanly
        res = scan_mfd_scipy(st, bank, threshold_mode='fixed', min_score_floor=0.6, min_chans_active=2, pre_filter_mode='template_band')
        self.assertEqual(len(res['tpf'].detections), 1)
        self.assertGreater(res['tpf'].detections[0]['score'], 0.85)

    # ------------------------------------------------------------------
    # Test 16: Live EQcorrscan PR #615 MFD Head-to-Head Parity
    # ------------------------------------------------------------------
    def test_16_live_eqcorrscan_mfd_parity(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_eqcorrscan import scan_mfd_eqcorrscan
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        # Test with moveouts AND mixed sampling rates (100 Hz + 200 Hz -> EQcorrscan auto-harmonizes!)
        scnls = [('XX', 'EQ1', '', 'HHZ'), ('XX', 'EQ2', '', 'HHZ'), ('XX', 'EQ3', '', 'HHZ')]
        srs = [100.0, 200.0, 100.0]
        moveouts = [0.20, 0.85, 1.30]
        pre_sec = 0.5
        waves = _make_synthetic_event_waveforms(3, srs=srs, duration=3.5, seed=161)

        t0 = UTCDateTime('2025-06-01T00:00:00')
        st = _build_continuous_with_events(
            waves, scnls, srs, moveouts, pre_sec, t0, total_dur=120.0,
            injections=[(35.0, 1.0), (85.0, 0.6)], noise_level=20.0, seed=162,
        )
        chs = [
            TemplateChannel(*sc, sr, wf, moveout_sec=mv, pre_sec=pre_sec)
            for sc, sr, mv, wf in zip(scnls, srs, moveouts, waves)
        ]
        bank = TemplateBank(entries=[TemplateBankEntry('teq', chs, pre_sec, 3.0, 'test', '')], source_path='')

        res_sci = scan_mfd_scipy(st, bank, threshold_mode='mad_and_floor', mad_multiplier=6.0, min_score_floor=0.45, min_chans_active=3)
        res_eqc = scan_mfd_eqcorrscan(st, bank, threshold_mode='mad_and_floor', mad_multiplier=6.0, min_score_floor=0.45, min_chans_active=3)

        d_sci = sorted(res_sci['teq'].detections, key=lambda d: d['detection_timestamp'])
        d_eqc = sorted(res_eqc['teq'].detections, key=lambda d: d['detection_timestamp'])
        self.assertEqual(len(d_sci), 2)
        self.assertEqual(len(d_eqc), 2)

        for ds, de, expected_off in zip(d_sci, d_eqc, (35.0, 85.0)):
            dt = abs(ds['detection_timestamp'] - de['detection_timestamp'])
            dscore = abs(ds['score'] - de['score'])
            self.assertLess(dt, 0.02, f"MFD timing mismatch: {dt} s")
            self.assertLess(dscore, 0.015, f"MFD score mismatch: {ds['score']:.4f} vs {de['score']:.4f}")
            self.assertLess(abs(de['detection_timestamp'] - (t0 + expected_off).timestamp), 0.02)

    # ------------------------------------------------------------------
    # Test 17: Live EQcorrscan SVD Subspace Head-to-Head Parity + Sub-Chunking
    # ------------------------------------------------------------------
    def test_17_live_eqcorrscan_subspace_parity_and_subchunk(self):
        from psysmon_matchfilter.mf_eqcorrscan import scan_subspace_eqcorrscan
        from psysmon_matchfilter.mf_subspace import scan_subspace_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        scnls = [('XX', 'SS1', '', 'HHZ'), ('XX', 'SS2', '', 'HHZ')]
        sr = 100.0
        npts = 300
        modes_a = [_ricker_wavelet(npts, sr, f0=3.5, t_peak=0.9), _ricker_wavelet(npts, sr, f0=4.0, t_peak=1.0)]
        modes_b = [_ricker_wavelet(npts, sr, f0=7.0, t_peak=1.9), _ricker_wavelet(npts, sr, f0=7.5, t_peak=2.0)]
        for i in range(2):
            modes_a[i] -= np.mean(modes_a[i])
            modes_a[i] /= np.linalg.norm(modes_a[i])
            modes_b[i] -= np.mean(modes_b[i])
            modes_b[i] -= np.dot(modes_b[i], modes_a[i]) * modes_a[i]
            modes_b[i] /= np.linalg.norm(modes_b[i])

        aligned_mats = {}
        chs = []
        coeffs = [(0.9, 0.4), (0.9, -0.4), (0.8, 0.6), (0.8, -0.6)]
        moveouts = [0.0, 0.5]
        for i, (scnl, mv) in enumerate(zip(scnls, moveouts)):
            rows = [ca * modes_a[i] + cb * modes_b[i] for ca, cb in coeffs]
            aligned_mats[scnl] = np.vstack(rows)
            chs.append(TemplateChannel(*scnl, sr, np.mean(rows, axis=0), moveout_sec=mv, pre_sec=0.5))

        entry = TemplateBankEntry('tsub_eq', chs, 0.5, 2.5, 'redpy_aligned', '', aligned_events=aligned_mats)
        bank = TemplateBank(entries=[entry], source_path='')

        t0 = UTCDateTime('2025-06-01T00:00:00')
        # 180s stream tested with 60s sub-chunking (exercises chunk stitching!)
        ev1 = [0.6 * modes_a[i] + 0.8 * modes_b[i] for i in range(2)]
        st = _build_continuous_with_events(
            [w * 500.0 for w in ev1], scnls, [sr, sr], moveouts, 0.5, t0, total_dur=180.0,
            injections=[(40.0, 1.0), (130.0, 1.0)], noise_level=8.0, seed=172,
        )

        res_sci = scan_subspace_scipy(
            st, bank,
            subspace_aggregation='joint_network',
            subspace_energy_threshold=0.95,
            subspace_max_dim=3,
            threshold_mode='fixed',
            min_score_floor=0.5,
            min_chans_active=2,
        )
        res_eqc = scan_subspace_eqcorrscan(
            st, bank,
            subspace_energy_threshold=0.95,
            subspace_max_dim=3,
            threshold_mode='fixed',
            min_score_floor=0.5,
            min_chans_active=2,
            eqcorrscan_subspace_chunk_sec=60.0,
        )

        d_sci = sorted(res_sci['tsub_eq'].detections, key=lambda d: d['detection_timestamp'])
        d_eqc = sorted(res_eqc['tsub_eq'].detections, key=lambda d: d['detection_timestamp'])
        self.assertEqual(len(d_sci), 2)
        self.assertEqual(len(d_eqc), 2)
        for ds, de, expected_off in zip(d_sci, d_eqc, (40.0, 130.0)):
            dt = abs(ds['detection_timestamp'] - de['detection_timestamp'])
            dscore = abs(ds['score'] - de['score'])
            self.assertLess(dt, 0.02, f"Subspace timing mismatch: {dt} s")
            self.assertLess(dscore, 0.02, f"Subspace score mismatch: {ds['score']:.4f} vs {de['score']:.4f}")
            self.assertLess(abs(de['detection_timestamp'] - (t0 + expected_off).timestamp), 0.02)

    # ------------------------------------------------------------------
    # Test 18: Performance Sanity Benchmark (10 ch x 24h @ 100 Hz x 5 templates)
    # ------------------------------------------------------------------
    def test_18_performance_24h_10ch_5tpl(self):
        import psutil
        from psysmon_matchfilter.mf_core import overlap_save_ncc_batch

        proc = psutil.Process(os.getpid())
        rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

        rng = np.random.default_rng(181)
        n_day = 86400 * 100  # 8.64M samples = 24h @ 100 Hz
        L = 500              # 5 s template @ 100 Hz
        n_tpl = 5
        n_ch = 10

        templates = rng.standard_normal((n_tpl, L))
        # Generate one 24h trace + reuse across 10 channel passes (measures exact FFT + prefix-sum throughput)
        x = rng.standard_normal(n_day).astype(np.float64)
        valid = np.ones(n_day, dtype=bool)

        t_wall0 = time.perf_counter()
        peak_rss_mb = rss_before_mb
        for _ in range(n_ch):
            ncc, _v = overlap_save_ncc_batch(x, valid, templates, fft_len=8192)
            self.assertEqual(ncc.shape[0], n_tpl)
            cur_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            peak_rss_mb = max(peak_rss_mb, cur_mb)
            del ncc
        wall_sec = time.perf_counter() - t_wall0
        rss_delta_mb = peak_rss_mb - rss_before_mb

        print(f"\n[Benchmark] 10 ch x 24h @ 100 Hz x 5 templates: {wall_sec:.2f} s, RSS delta={rss_delta_mb:.1f} MB")
        self.assertLess(wall_sec, 45.0, f"24h benchmark too slow: {wall_sec:.2f} s")
        self.assertLess(rss_delta_mb, 900.0, f"RSS delta too high: {rss_delta_mb:.1f} MB")

    # ------------------------------------------------------------------
    # Test 19: Strategy A Gates, Unbiased Low-SNR / 1-Bit / HF-0.5smp dML & Preset Round-Trip
    # ------------------------------------------------------------------
    def test_19_post_detection_amplitude_gates_and_low_snr_dml(self):
        import math
        from psysmon.core.json_util import CollectionFileEncoder
        from psysmon_matchfilter.mf_core import (
            estimate_relative_amplitude_and_dml,
            scan_mfd_scipy,
        )
        from psysmon_matchfilter.mf_detector import MatchedFilterDetectorNode
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
        from psysmon_matchfilter.mf_utils import (
            load_mf_preset,
            parse_optional_float,
            prepare_continuous_trace,
            save_mf_preset,
        )

        # 1. parse_optional_float supports counts, scientific notation m/s, and disabled sentinels
        self.assertAlmostEqual(parse_optional_float('5e-6'), 5e-6, places=12)
        self.assertAlmostEqual(parse_optional_float('800'), 800.0, places=6)
        self.assertIsNone(parse_optional_float(''))
        self.assertIsNone(parse_optional_float('0'))
        self.assertIsNone(parse_optional_float('off'))
        self.assertIsNone(parse_optional_float(None))
        self.assertIsNone(parse_optional_float('not_a_number', field_name='max_peak_amp'))

        # 2. Unbiased coherent least-squares delta_ml at low SNR (SNR ~ 2.5 on 6 channels)
        scnls6 = [('XX', f'LS{i}', '', 'HHZ') for i in range(6)]
        srs6 = [100.0] * 6
        waves6 = _make_synthetic_event_waveforms(6, srs=srs6, duration=2.5, seed=191)
        # Normalize every channel template to exact peak 1000.0 so expected amplitudes are exact
        waves6 = [(w - np.mean(w)) / np.max(np.abs(w - np.mean(w))) * 1000.0 for w in waves6]
        t0 = UTCDateTime('2025-06-01T00:00:00')
        true_scale = 0.08  # peak = 80 vs noise std = 30 -> SNR ~ 2.67 (raw peak biased upward!)
        st_low = _build_continuous_with_events(
            waves6, scnls6, srs6, [0.0] * 6, 0.4, t0, total_dur=80.0,
            injections=[(40.0, true_scale)], noise_level=30.0, seed=192,
        )
        chs6 = [TemplateChannel(*sc, 100.0, wf, pre_sec=0.4) for sc, wf in zip(scnls6, waves6)]
        bank6 = TemplateBank(entries=[TemplateBankEntry('tlow', chs6, 0.4, 2.1, 'test', '')], source_path='')

        res_low = scan_mfd_scipy(
            st_low, bank6, threshold_mode='fixed', min_score_floor=0.28, min_chans_active=6,
        )
        self.assertEqual(len(res_low['tlow'].detections), 1)
        d_low = res_low['tlow'].detections[0]
        true_dml = math.log10(true_scale)
        self.assertLess(abs(d_low['delta_ml'] - true_dml), 0.15, f"Low-SNR coherent dML biased: {d_low['delta_ml']:.3f} vs {true_dml:.3f}")
        self.assertLess(d_low['coh_peak_amp'], d_low['median_peak_amp'])  # raw peak inflated by noise

        # 3. Unbiased physical coherent delta_ml under use_1bit=True
        st_1b = _build_continuous_with_events(
            waves6, scnls6, srs6, [0.0] * 6, 0.4, t0, total_dur=80.0,
            injections=[(40.0, 0.25)], noise_level=15.0, seed=193,
        )
        res_1b = scan_mfd_scipy(
            st_1b, bank6, threshold_mode='fixed', min_score_floor=0.45, min_chans_active=6, use_1bit=True,
        )
        self.assertEqual(len(res_1b['tlow'].detections), 1)
        d_1b = res_1b['tlow'].detections[0]
        self.assertLess(abs(d_1b['delta_ml'] - math.log10(0.25)), 0.15, f"1-bit coherent dML off: {d_1b['delta_ml']:.3f}")

        # 4. 0.5-sample HF (30 Hz @ 100 Hz) sub-sample offset amplitude integrity via Fourier shift
        scnls_hf = [('XX', f'HF{i}', '', 'HHZ') for i in range(3)]
        waves_hf = []
        for i in range(3):
            w = _ricker_wavelet(100, 100.0, f0=28.0 + i, t_peak=0.45, phase=0.2 * i)
            w = (w - np.mean(w)) / np.max(np.abs(w - np.mean(w))) * 500.0
            waves_hf.append(w)
        st_hf = _build_continuous_with_events(
            waves_hf, scnls_hf, [100.0] * 3, [0.0] * 3, 0.2, t0, total_dur=40.0,
            injections=[(20.005, 1.0)], noise_level=3.0, seed=194,
        )
        chs_hf = [TemplateChannel(*sc, 100.0, wf, pre_sec=0.2) for sc, wf in zip(scnls_hf, waves_hf)]
        bank_hf = TemplateBank(entries=[TemplateBankEntry('thf', chs_hf, 0.2, 0.8, 'test', '')], source_path='')
        res_hf = scan_mfd_scipy(st_hf, bank_hf, threshold_mode='fixed', min_score_floor=0.55, min_chans_active=3)
        self.assertEqual(len(res_hf['thf'].detections), 1)
        d_hf = res_hf['thf'].detections[0]
        self.assertGreater(d_hf['rel_amp_ratio'], 0.85)
        self.assertLess(d_hf['rel_amp_ratio'], 1.15)
        self.assertLess(abs(d_hf['delta_ml']), 0.08)

        # 5. Strategy A gates: amp_gate_stat='median' vs 'max', min_peak_amp, max_rel_amp_ratio, amp_ratio_spread
        scnls4 = [('XX', f'AG{i}', '', 'HHZ') for i in range(4)]
        waves4 = _make_synthetic_event_waveforms(4, [100.0] * 4, duration=2.0, seed=195)
        waves4 = [(w - np.mean(w)) / np.max(np.abs(w - np.mean(w))) * 1000.0 for w in waves4]
        # Event 1 (t=20): uniform 1.0x (peak ~1000); Event 2 (t=50): ch0 boosted to 8.0x (median ~1000, max ~8000);
        # Event 3 (t=80): uniform 10.0x (peak ~10000)
        st_ag = _build_continuous_with_events(
            waves4, scnls4, [100.0] * 4, [0.0] * 4, 0.4, t0, total_dur=110.0,
            injections=[(20.0, 1.0), (50.0, 1.0), (80.0, 10.0)], noise_level=8.0, seed=196,
        )
        # Boost ch0 around t=50 s by +7x (total 8x on ch0 only -> single-station outlier!)
        idx50 = int(round((50.0 - 0.4) * 100.0))
        st_ag[0].data[idx50 : idx50 + len(waves4[0])] += 7.0 * waves4[0]

        chs4 = [TemplateChannel(*sc, 100.0, wf, pre_sec=0.4) for sc, wf in zip(scnls4, waves4)]
        bank4 = TemplateBank(entries=[TemplateBankEntry('tag', chs4, 0.4, 1.6, 'test', '')], source_path='')

        res_med = scan_mfd_scipy(
            st_ag, bank4, threshold_mode='fixed', min_score_floor=0.5, min_chans_active=4,
            max_peak_amp=3000.0, amp_gate_stat='median',
        )
        self.assertEqual(len(res_med['tag'].detections), 2)
        self.assertEqual(res_med['tag'].n_amp_rejected, 1)
        self.assertLess(res_med['tag'].detections[0]['amp_ratio_spread'], 0.08)
        self.assertGreater(res_med['tag'].detections[1]['max_peak_amp'], 5000.0)

        res_max = scan_mfd_scipy(
            st_ag, bank4, threshold_mode='fixed', min_score_floor=0.5, min_chans_active=4,
            max_peak_amp=3000.0, amp_gate_stat='max',
        )
        self.assertEqual(len(res_max['tag'].detections), 1)
        self.assertEqual(res_max['tag'].n_amp_rejected, 2)

        res_min = scan_mfd_scipy(
            st_ag, bank4, threshold_mode='fixed', min_score_floor=0.5, min_chans_active=4,
            min_peak_amp=5000.0, amp_gate_stat='median',
        )
        self.assertEqual(len(res_min['tag'].detections), 1)
        self.assertAlmostEqual(res_min['tag'].detections[0]['detection_timestamp'], (t0 + 80.0).timestamp, delta=0.05)

        res_rel = scan_mfd_scipy(
            st_ag, bank4, threshold_mode='fixed', min_score_floor=0.5, min_chans_active=4,
            max_rel_amp_ratio=3.0,
        )
        self.assertEqual(len(res_rel['tag'].detections), 2)
        self.assertEqual(res_rel['tag'].n_amp_rejected, 1)

        # 6. Backward-compatible estimate_relative_amplitude_and_dml() wrapper
        pairs4 = list(zip(chs4, list(st_ag)))
        rcache = {id(tr): prepare_continuous_trace(tr) for _, tr in pairs4}
        rel_w, dml_w = estimate_relative_amplitude_and_dml(t0 + 80.0, pairs4, rcache)
        self.assertAlmostEqual(rel_w, 10.0, delta=0.5)
        self.assertAlmostEqual(dml_w, 1.0, delta=0.05)

        # 7. CollectionFileEncoder JSON round-trip & preset JSON round-trip (with Strategy A/B & n_workers)
        node = MatchedFilterDetectorNode()
        node.pref_manager.set_value('max_peak_amp', '5e-6')
        node.pref_manager.set_value('min_peak_amp', '1e-8')
        node.pref_manager.set_value('max_rel_amp_ratio', 3.5)
        node.pref_manager.set_value('amp_gate_stat', 'max')
        node.pref_manager.set_value('pre_amp_mask_mode', 'abs_amp')
        node.pref_manager.set_value('pre_amp_mask_limit', '2e-5')
        node.pref_manager.set_value('pre_amp_mask_pad_sec', 0.4)
        node.pref_manager.set_value('n_workers', 3)
        node.pref_manager.set_value('export_burst_episodes', True)
        encoded = json.dumps(node.pref_manager, cls=CollectionFileEncoder)
        self.assertNotIn('MISSING CONVERTER', encoded)
        self.assertIn('5e-6', encoded)

        preset_path = os.path.join(self.tmpdir, 'v02_preset.json')
        save_mf_preset(preset_path, {
            'max_peak_amp': '5e-6',
            'min_peak_amp': '1e-8',
            'max_rel_amp_ratio': 3.5,
            'amp_gate_stat': 'max',
            'pre_amp_mask_mode': 'abs_amp',
            'pre_amp_mask_limit': '2e-5',
            'pre_amp_mask_pad_sec': 0.4,
            'n_workers': 3,
        })
        loaded = load_mf_preset(preset_path)
        self.assertEqual(loaded['max_peak_amp'], '5e-6')
        self.assertEqual(loaded['pre_amp_mask_limit'], '2e-5')
        self.assertEqual(loaded['n_workers'], 3)
        self.assertEqual(loaded['amp_gate_stat'], 'max')

    # ------------------------------------------------------------------
    # Test 20: Strategy B Masking, Single-Station Glitch Survival (MFD/Subspace/EQC) & Warnings
    # ------------------------------------------------------------------
    def test_20_pre_correlation_high_amplitude_masking_and_outage_subspace(self):
        from psysmon_matchfilter.mf_core import scan_mfd_scipy
        from psysmon_matchfilter.mf_eqcorrscan import scan_mfd_eqcorrscan
        from psysmon_matchfilter.mf_subspace import scan_subspace_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
        from psysmon_matchfilter.mf_utils import (
            check_amplitude_scale_mismatch,
            compute_pre_amplitude_mask,
        )

        scnls = [('XX', 'M1', '', 'HHZ'), ('XX', 'M2', '', 'HHZ'), ('XX', 'M3', '', 'HHZ')]
        sr = 100.0
        npts = 200
        modes_a = [_ricker_wavelet(npts, sr, f0=4.0 + 0.4 * i, t_peak=0.7) for i in range(3)]
        modes_b = [_ricker_wavelet(npts, sr, f0=8.0 + 0.3 * i, t_peak=1.3) for i in range(3)]
        for i in range(3):
            modes_a[i] -= np.mean(modes_a[i])
            modes_a[i] /= np.linalg.norm(modes_a[i])
            modes_b[i] -= np.mean(modes_b[i])
            modes_b[i] -= np.dot(modes_b[i], modes_a[i]) * modes_a[i]
            modes_b[i] /= np.linalg.norm(modes_b[i])

        aligned_mats = {}
        stack_waves = []
        coeffs = [(0.9, 0.4), (0.9, -0.4), (0.8, 0.5), (0.8, -0.5)]
        for i, scnl in enumerate(scnls):
            rows = []
            for ca, cb in coeffs:
                w = ca * modes_a[i] + cb * modes_b[i]
                w = w / np.max(np.abs(w)) * 1000.0
                rows.append(w)
            aligned_mats[scnl] = np.vstack(rows)
            mw = np.mean(rows, axis=0)
            mw = (mw - np.mean(mw)) / np.max(np.abs(mw - np.mean(mw))) * 1000.0
            stack_waves.append(mw)

        chs = [TemplateChannel(*sc, sr, wf, pre_sec=0.4, ref_amp=1000.0) for sc, wf in zip(scnls, stack_waves)]
        entry = TemplateBankEntry('tmask', chs, 0.4, 1.6, 'redpy_aligned', '', aligned_events=aligned_mats)
        bank = TemplateBank(entries=[entry], source_path='')

        t0 = UTCDateTime('2025-06-01T00:00:00')
        # Small target event at t=30 s (scale=1.0 -> peak ~1000) + giant network event at t=80 s (scale=20 -> peak ~20000)
        st = _build_continuous_with_events(
            stack_waves, scnls, [sr] * 3, [0.0] * 3, 0.4, t0, total_dur=120.0,
            injections=[(30.0, 1.0), (80.0, 20.0)], noise_level=10.0, seed=201,
        )
        # Add +50,000 DC offset to all channels (tests robust median baseline in Strategy B!)
        for tr in st:
            tr.data = tr.data + 50000.0
        # Inject simultaneous giant single-station glitch ONLY on M1 at t=30 s!
        st[0].data[int(30.0 * sr) - 5 : int(30.0 * sr) + 5] += 80000.0

        # 1. MFD Strategy B (abs_amp & rel_template): t=30 survives on M2+M3, t=80 giant yields 0 triggers
        for mmode, mlim in (('abs_amp', 5000.0), ('rel_template', 4.0)):
            res_m = scan_mfd_scipy(
                st, bank, threshold_mode='fixed', min_score_floor=0.55, min_chans_active=2,
                pre_amp_mask_mode=mmode, pre_amp_mask_limit=mlim, pre_amp_mask_pad_sec=0.5,
            )
            dets = res_m['tmask'].detections
            self.assertEqual(len(dets), 1, f"MFD Strategy B ({mmode}) expected 1 det, got {len(dets)}")
            self.assertLess(abs(dets[0]['detection_timestamp'] - (t0 + 30.0).timestamp), 0.05)
            self.assertEqual(dets[0]['n_chans_active'], 2)

        # 2. joint_network SVD Subspace Strategy B: t=30 survives with unbiased k x k lstsq amplitude!
        res_sub = scan_subspace_scipy(
            st, bank, subspace_aggregation='joint_network',
            subspace_energy_threshold=0.95, subspace_max_dim=3,
            threshold_mode='fixed', min_score_floor=0.50, min_chans_active=2,
            pre_amp_mask_mode='abs_amp', pre_amp_mask_limit=5000.0, pre_amp_mask_pad_sec=0.5,
        )
        dets_sub = res_sub['tmask'].detections
        self.assertEqual(len(dets_sub), 1, f"Subspace joint_network Strategy B expected 1 det, got {len(dets_sub)}")
        self.assertLess(abs(dets_sub[0]['detection_timestamp'] - (t0 + 30.0).timestamp), 0.05)
        self.assertGreater(dets_sub[0]['rel_amp_ratio'], 0.80, f"Outage lstsq underestimated amp: {dets_sub[0]['rel_amp_ratio']}")
        self.assertLess(dets_sub[0]['rel_amp_ratio'], 1.25)

        # 3. EQcorrscan MFD Strategy B: zero FFTW NaN poisoning, t=30 survives, t=80 masked out
        res_eqc = scan_mfd_eqcorrscan(
            st, bank, threshold_mode='fixed', min_score_floor=0.45, min_chans_active=2,
            pre_amp_mask_mode='abs_amp', pre_amp_mask_limit=5000.0, pre_amp_mask_pad_sec=0.5,
        )
        dets_eqc = res_eqc['tmask'].detections
        self.assertEqual(len(dets_eqc), 1, f"EQcorrscan Strategy B expected 1 det, got {len(dets_eqc)}")
        self.assertLess(abs(dets_eqc[0]['detection_timestamp'] - (t0 + 30.0).timestamp), 0.05)

        # 4. >50% over-masking warning
        test_log = logging.getLogger('test_strategy_b_warn')
        noisy = np.random.default_rng(202).standard_normal(5000) * 100.0
        with self.assertLogs(test_log.name, level='WARNING') as cm_mask:
            vm = compute_pre_amplitude_mask(
                noisy, np.ones(5000, dtype=bool), mode='abs_amp', limit=20.0,
                sr=100.0, pad_sec=0.1, label='XX.W1..HHZ', log=test_log,
            )
        self.assertLess(float(np.mean(vm)), 0.5)
        self.assertTrue(any('masked' in m.lower() for m in cm_mask.output))

        # 5. 10^5x scale-mismatch warning (m/s templates vs raw counts stream)
        chs_ms = [TemplateChannel(*sc, sr, wf * 1e-9, pre_sec=0.4, ref_amp=1e-6) for sc, wf in zip(scnls, stack_waves)]
        bank_ms = TemplateBank(entries=[TemplateBankEntry('tms', chs_ms, 0.4, 1.6, 'test', '')], source_path='')
        raw_cache_counts = {
            ('XX', 'M1', '', 'HHZ'): (np.random.default_rng(203).standard_normal(2000) * 5000.0, np.ones(2000, dtype=bool), t0, sr)
        }
        with self.assertLogs(test_log.name, level='WARNING') as cm_sc:
            warned = check_amplitude_scale_mismatch(raw_cache_counts, bank_ms, log=test_log)
        self.assertTrue(warned)
        self.assertTrue(any('mismatch' in m.lower() for m in cm_sc.output))

    # ------------------------------------------------------------------
    # Test 21: psysmon_redpy ref_amp Integrity ('none'/'rms') & Proportional Crop Scaling
    # ------------------------------------------------------------------
    def test_21_redpy_ref_amp_and_crop_scaling_integrity(self):
        from psysmon_matchfilter.mf_templates import load_template_bank

        t0 = UTCDateTime('2025-06-01T00:00:00')
        sr = 100.0
        wf = _ricker_wavelet(400, sr, f0=5.0, t_peak=1.0)
        wf = (wf - np.mean(wf)) / np.max(np.abs(wf - np.mean(wf))) * 2500.0

        # Case A: psysmon_redpy stack with normalize_mode='none' (meta CSV has sentinel scale_factor=1.0!)
        dir_none = os.path.join(self.tmpdir, 'redpy_norm_none')
        os.makedirs(dir_none)
        tr_a = Trace(wf.copy(), {'network': 'XX', 'station': 'R1', 'location': '', 'channel': 'HHZ', 'sampling_rate': sr, 'starttime': t0})
        Stream([tr_a]).write(os.path.join(dir_none, 'fam00001_stack.mseed'), format='MSEED', encoding='FLOAT64')
        np.savez(
            os.path.join(dir_none, 'fam00001_stack.npz'),
            pre_sec=np.float64(0.5), post_sec=np.float64(3.5),
            normalize_mode=np.array('none'), normalize_stack_output=np.array(False),
            channels=np.array(['XX.R1.--.HHZ'], dtype=object), samprates=np.array([sr]),
        )
        with open(os.path.join(dir_none, 'fam00001_aligned_events_meta.csv'), 'w', encoding='utf-8', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=['aligned_time_utc', 'scnl', 'scale_factor'])
            w.writeheader()
            w.writerow({'aligned_time_utc': t0.isoformat(), 'scnl': 'XX.R1.--.HHZ', 'scale_factor': '1.0'})

        bank_none = load_template_bank(dir_none)
        self.assertEqual(len(bank_none), 1)
        self.assertAlmostEqual(bank_none.entries[0].channels[0].ref_amp, 2500.0, delta=25.0)

        # Case B: psysmon_redpy stack with normalize_mode='rms' & normalized output (meta CSV stores RMS!)
        dir_rms = os.path.join(self.tmpdir, 'redpy_norm_rms')
        os.makedirs(dir_rms)
        wf_rms = float(np.sqrt(np.mean((wf - np.mean(wf)) ** 2)))
        wf_unit_peak = wf / np.max(np.abs(wf))  # normalized output stack (peak = 1.0)
        tr_b = Trace(wf_unit_peak.copy(), {'network': 'XX', 'station': 'R1', 'location': '', 'channel': 'HHZ', 'sampling_rate': sr, 'starttime': t0})
        Stream([tr_b]).write(os.path.join(dir_rms, 'fam00002_stack.mseed'), format='MSEED', encoding='FLOAT64')
        np.savez(
            os.path.join(dir_rms, 'fam00002_stack.npz'),
            pre_sec=np.float64(0.5), post_sec=np.float64(3.5),
            normalize_mode=np.array('rms'), normalize_stack_output=np.array(True),
            channels=np.array(['XX.R1.--.HHZ'], dtype=object), samprates=np.array([sr]),
        )
        with open(os.path.join(dir_rms, 'fam00002_aligned_events_meta.csv'), 'w', encoding='utf-8', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=['aligned_time_utc', 'scnl', 'scale_factor'])
            w.writeheader()
            w.writerow({'aligned_time_utc': t0.isoformat(), 'scnl': 'XX.R1.--.HHZ', 'scale_factor': f'{wf_rms:.6f}'})

        bank_rms = load_template_bank(dir_rms)
        self.assertAlmostEqual(bank_rms.entries[0].channels[0].ref_amp, 2500.0, delta=25.0)

        # Case C: Aligned .pkl alone with normalized=False & sentinel scale_factor=1.0
        dir_pkl = os.path.join(self.tmpdir, 'redpy_aligned_pkl')
        os.makedirs(dir_pkl)
        st_al = Stream()
        for k in range(3):
            tr_k = Trace(wf.copy() * (0.9 + 0.1 * k), {
                'network': 'XX', 'station': 'R1', 'location': '', 'channel': 'HHZ',
                'sampling_rate': sr, 'starttime': t0 + 10.0 * k,
            })
            tr_k.stats.redpy = {
                'aligned_time_utc': (t0 + 10.0 * k).isoformat(),
                'normalized': False,
                'normalize_mode': 'none',
                'scale_factor': 1.0,
            }
            st_al.append(tr_k)
        st_al.write(os.path.join(dir_pkl, 'fam00003_aligned.pkl'), format='PICKLE')
        bank_pkl = load_template_bank(dir_pkl)
        self.assertAlmostEqual(bank_pkl.entries[0].channels[0].ref_amp, 2500.0, delta=25.0)

        # Case D: Proportional crop ref_amp rescaling (early 1000-count pulse + late 4000-count pulse)
        dir_crop = os.path.join(self.tmpdir, 'redpy_crop_scale')
        os.makedirs(dir_crop)
        w_early = _ricker_wavelet(400, sr, f0=8.0, t_peak=0.8)
        w_early = w_early / np.max(np.abs(w_early)) * 1000.0
        w_late = _ricker_wavelet(400, sr, f0=8.0, t_peak=3.0)
        w_late = w_late / np.max(np.abs(w_late)) * 4000.0
        w_two = w_early + w_late
        w_two -= np.mean(w_two)
        tr_c = Trace(w_two, {'network': 'XX', 'station': 'R1', 'location': '', 'channel': 'HHZ', 'sampling_rate': sr, 'starttime': t0})
        Stream([tr_c]).write(os.path.join(dir_crop, 'fam00004_stack.mseed'), format='MSEED', encoding='FLOAT64')
        np.savez(
            os.path.join(dir_crop, 'fam00004_stack.npz'),
            pre_sec=np.float64(0.5), post_sec=np.float64(3.5),
            normalize_mode=np.array('none'), normalize_stack_output=np.array(False),
            channels=np.array(['XX.R1.--.HHZ'], dtype=object), samprates=np.array([sr]),
        )
        bank_full = load_template_bank(dir_crop)
        bank_crop = load_template_bank(dir_crop, crop_pre_sec=0.3, crop_post_sec=1.0)
        self.assertAlmostEqual(bank_full.entries[0].channels[0].ref_amp, 4000.0, delta=60.0)
        self.assertAlmostEqual(bank_crop.entries[0].channels[0].ref_amp, 1000.0, delta=60.0)

    # ------------------------------------------------------------------
    # Test 22: Rapid Short Stick-Slip Burst Recovery (15/15, 0 FP) & 20k-Event Fast Dedup
    # ------------------------------------------------------------------
    def test_22_rapid_short_stick_slip_burst_recovery_and_fast_dedup(self):
        from psysmon_matchfilter.mf_core import (
            annotate_best_template,
            deduplicate_detections_per_template,
            scan_mfd_scipy,
        )
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        # 1. 15-event dense regular stick-slip burst: 0.5 s HF (12-35 Hz) pulses spaced 0.90 s apart
        scnls = [('XX', f'SS{i}', '', 'HHZ') for i in range(4)]
        sr = 100.0
        npts_ss = 50  # 0.50 s template!
        ss_waves = []
        for i in range(4):
            w = (
                _ricker_wavelet(npts_ss, sr, f0=18.0 + 3.0 * i, t_peak=0.20, phase=0.3 * i)
                + 0.5 * _ricker_wavelet(npts_ss, sr, f0=28.0 + 2.0 * i, t_peak=0.32, phase=1.0)
            )
            w = (w - np.mean(w)) / np.max(np.abs(w - np.mean(w))) * 300.0
            ss_waves.append(w)

        t0 = UTCDateTime('2025-06-01T00:00:00')
        burst_times = [40.0 + 0.90 * k for k in range(15)]
        injections = [(bt, 1.0) for bt in burst_times]
        st = _build_continuous_with_events(
            ss_waves, scnls, [sr] * 4, [0.0] * 4, 0.10, t0, total_dur=180.0,
            injections=injections, noise_level=12.0, seed=221,
        )
        # Inject two 20x larger unrelated bursts (peak ~6000) at t=110 s and t=140 s
        for big_t in (110.0, 140.0):
            i0 = int(round((big_t - 0.10) * sr))
            for ch_i, tr in enumerate(st):
                # Mix template-like HF energy scaled 20x so NCC alone would trigger without Strategy A!
                tr.data[i0 : i0 + npts_ss] += 20.0 * ss_waves[ch_i]

        chs = [TemplateChannel(*sc, sr, wf, pre_sec=0.10) for sc, wf in zip(scnls, ss_waves)]
        bank = TemplateBank(entries=[TemplateBankEntry('tss', chs, 0.10, 0.40, 'test', '')], source_path='')

        res = scan_mfd_scipy(
            st, bank, threshold_mode='mad_and_floor', mad_multiplier=7.5, min_score_floor=0.45,
            min_chans_active=4, trig_int_sec=0.45,
            max_peak_amp=1000.0, amp_gate_stat='median',
        )
        dets = sorted(res['tss'].detections, key=lambda d: d['detection_timestamp'])
        self.assertEqual(len(dets), 15, f"Expected 15/15 stick-slip pulses, got {len(dets)}")
        self.assertEqual(res['tss'].n_amp_rejected, 2)
        for d, expected_off in zip(dets, burst_times):
            self.assertLess(abs(d['detection_timestamp'] - (t0 + expected_off).timestamp), 0.02)

        # 2. O(N log N) spatial-hash dedup & best-template benchmark (20,000 events < 0.5 s) + exact parity
        rng = np.random.default_rng(222)
        base_ts = float(t0.timestamp)
        ts_20k = base_ts + rng.uniform(0.0, 5000.0, size=20000)
        sc_20k = rng.uniform(0.35, 0.99, size=20000)
        big_dets = [
            {
                'template_id': 'fam00001' if (i % 2 == 0) else 'fam00002',
                'detection_timestamp': float(ts_20k[i]),
                'detection_time_utc': UTCDateTime(float(ts_20k[i])).isoformat(),
                'score': float(sc_20k[i]),
            }
            for i in range(20000)
        ]
        t_bench0 = time.perf_counter()
        deduped = deduplicate_detections_per_template(big_dets, trig_int_sec=0.5)
        annotate_best_template(deduped, trig_int_sec=0.5)
        elapsed = time.perf_counter() - t_bench0
        self.assertLess(elapsed, 0.5, f"20k-event dedup+annotate took {elapsed:.3f} s (> 0.5 s)")
        self.assertGreater(len(deduped), 1000)

        # Exact parity check vs naive O(N^2) algorithm on 200 tightly spaced synthetic collisions
        sub_dets = [
            {
                'template_id': 'fam00001' if (i % 2 == 0) else 'fam00002',
                'detection_timestamp': base_ts + float(rng.uniform(0.0, 20.0)),
                'detection_time_utc': '',
                'score': float(rng.uniform(0.4, 0.99)),
            }
            for i in range(200)
        ]
        fast_dd = deduplicate_detections_per_template(sub_dets, trig_int_sec=0.5)
        # Naive reference
        naive_dd = []
        for tid in ('fam00001', 'fam00002'):
            cands = sorted([dict(d) for d in sub_dets if d['template_id'] == tid], key=lambda r: r['score'], reverse=True)
            acc = []
            for c in cands:
                if all(abs(c['detection_timestamp'] - a['detection_timestamp']) >= 0.5 for a in acc):
                    acc.append(c)
            naive_dd.extend(acc)
        naive_dd.sort(key=lambda r: (r['detection_timestamp'], -r['score']))
        self.assertEqual(len(fast_dd), len(naive_dd))
        for fd, nd in zip(fast_dd, naive_dd):
            self.assertAlmostEqual(fd['detection_timestamp'], nd['detection_timestamp'], places=9)
            self.assertEqual(fd['template_id'], nd['template_id'])

    # ------------------------------------------------------------------
    # Test 23: Multi-Core Time-Tiled Equivalence (n_workers=4 vs 1), Single Merge, RAM & Partition MAD
    # ------------------------------------------------------------------
    def test_23_tiled_parallel_microbatch_equivalence_and_ram(self):
        from unittest.mock import patch
        import psysmon_matchfilter.mf_core as mf_core
        from psysmon_matchfilter.mf_core import _median_inplace, scan_mfd_scipy
        from psysmon_matchfilter.mf_subspace import scan_subspace_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel

        # 1. Verify _median_inplace exactness vs np.median on odd & even arrays
        rng = np.random.default_rng(231)
        for sz in (1001, 10000):
            arr = rng.standard_normal(sz)
            self.assertAlmostEqual(_median_inplace(arr.copy()), float(np.median(arr)), places=12)

        # 2. Build 3000 s (300,000 samples > TILE_MIN_GRID_SAMPLES=260,000) 3-ch stream with gap
        scnls = [('XX', 'P1', '', 'HHZ'), ('XX', 'P2', '', 'HHZ'), ('XX', 'P3', '', 'HHZ')]
        sr = 100.0
        moveouts = [0.0, 0.30, 0.60]
        t0 = UTCDateTime('2025-06-01T00:00:00')
        waves_2s = _make_synthetic_event_waveforms(3, [sr] * 3, duration=2.0, seed=232)
        waves_3s = _make_synthetic_event_waveforms(3, [sr] * 3, duration=3.0, seed=233)

        st = _build_continuous_with_events(
            waves_2s, scnls, [sr] * 3, moveouts, 0.4, t0, total_dur=3000.0,
            injections=[(500.0, 1.0), (1800.0, 0.8)], noise_level=20.0, seed=234,
        )
        # Add 10s telemetry gap on P2 to test masked tile boundaries
        mask_p2 = np.zeros(st[1].stats.npts, dtype=bool)
        mask_p2[130000:131000] = True
        st[1].data = np.ma.masked_array(st[1].data, mask=mask_p2)

        # Build 10 templates (mixed lengths 2.0 s & 3.0 s + moveouts)
        entries = []
        for idx in range(10):
            base_w = waves_2s if idx < 6 else waves_3s
            # Slight perturbation for templates 1..9 so all 10 are distinct
            w_set = [w if idx == 0 else (0.9 * w + 0.1 * np.roll(w, idx + 1)) for w in base_w]
            chs = [
                TemplateChannel(*sc, sr, wf, moveout_sec=mv, pre_sec=0.4)
                for sc, mv, wf in zip(scnls, moveouts, w_set)
            ]
            al = {sc: np.vstack([wf, 0.8 * wf + 0.2 * np.roll(wf, 2)]) for sc, wf in zip(scnls, w_set)}
            entries.append(TemplateBankEntry(f'tp_{idx:02d}', chs, 0.4, (1.6 if idx < 6 else 2.6), 'redpy_aligned', '', aligned_events=al))
        bank10 = TemplateBank(entries=entries, source_path='')

        # Verify single merge_continuous_stream call across all 10 templates!
        real_merge = mf_core.merge_continuous_stream
        merge_calls = [0]

        def _counting_merge(s):
            merge_calls[0] += 1
            return real_merge(s)

        with patch.object(mf_core, 'merge_continuous_stream', side_effect=_counting_merge):
            res_w1 = scan_mfd_scipy(
                st, bank10, threshold_mode='fixed', min_score_floor=0.55, min_chans_active=2,
                n_workers=1, keep_continuous_curves=True,
            )
        self.assertEqual(merge_calls[0], 1, f"Expected 1 stream merge for 10 templates, got {merge_calls[0]}")

        res_w4 = scan_mfd_scipy(
            st, bank10, threshold_mode='fixed', min_score_floor=0.55, min_chans_active=2,
            n_workers=4, keep_continuous_curves=True,
        )
        for e in entries:
            s1 = res_w1[e.template_id].network_score
            s4 = res_w4[e.template_id].network_score
            self.assertEqual(s1.shape, s4.shape)
            fin = np.isfinite(s1) & np.isfinite(s4)
            self.assertTrue(np.array_equal(np.isfinite(s1), np.isfinite(s4)))
            max_err = float(np.max(np.abs(s1[fin] - s4[fin])))
            self.assertLess(max_err, 1e-10, f"MFD W=4 vs W=1 mismatch on {e.template_id}: {max_err}")
            self.assertEqual(len(res_w1[e.template_id].detections), len(res_w4[e.template_id].detections))

        # Verify keep_continuous_curves=False frees grids while preserving on-peak per_channel_scores & direct float32 snippets
        snips_out = {}
        res_headless = scan_mfd_scipy(
            st, TemplateBank(entries=[entries[0]], source_path=''),
            threshold_mode='fixed', min_score_floor=0.55, min_chans_active=2,
            n_workers=4, keep_continuous_curves=False, snippet_out_by_tid=snips_out,
        )
        rh = res_headless['tp_00']
        self.assertEqual(rh.network_score.size, 0)
        self.assertEqual(rh.per_channel_scores, {})
        self.assertEqual(len(rh.detections), 2)
        self.assertIn('P1.HHZ=', rh.detections[0]['per_channel_scores'])
        self.assertEqual(len(snips_out.get('tp_00', [])), 2)
        first_snip_arr = next(iter(snips_out['tp_00'][0][2].values()))
        self.assertEqual(first_snip_arr.dtype, np.float32)

        # Verify Subspace W=4 vs W=1 equivalence in BOTH per_channel and joint_network modes
        bank2 = TemplateBank(entries=[entries[0]], source_path='')
        for agg in ('per_channel', 'joint_network'):
            sub1 = scan_subspace_scipy(
                st, bank2, subspace_aggregation=agg, subspace_energy_threshold=0.95, subspace_max_dim=2,
                threshold_mode='fixed', min_score_floor=0.55, min_chans_active=2, n_workers=1,
            )
            sub4 = scan_subspace_scipy(
                st, bank2, subspace_aggregation=agg, subspace_energy_threshold=0.95, subspace_max_dim=2,
                threshold_mode='fixed', min_score_floor=0.55, min_chans_active=2, n_workers=4,
            )
            z1 = sub1['tp_00'].network_score
            z4 = sub4['tp_00'].network_score
            fin = np.isfinite(z1) & np.isfinite(z4)
            self.assertTrue(np.array_equal(np.isfinite(z1), np.isfinite(z4)))
            self.assertLess(float(np.max(np.abs(z1[fin] - z4[fin]))), 1e-10, f"Subspace {agg} W=4 vs W=1 mismatch")

    # ------------------------------------------------------------------
    # Test 24: +1e6 DC Cancellation, Gap-Edge Ringing Immunity & 5e-9 m/s Nanometric Precision
    # ------------------------------------------------------------------
    def test_24_dc_cancellation_gap_ringing_and_nanometric_ms_precision(self):
        from psysmon_matchfilter.mf_core import overlap_save_ncc_batch, scan_mfd_scipy
        from psysmon_matchfilter.mf_subspace import scan_subspace_scipy
        from psysmon_matchfilter.mf_templates import TemplateBank, TemplateBankEntry, TemplateChannel
        from psysmon_matchfilter.plugins_mf_view import compute_stream_fingerprint

        # (a1) Direct +1e6 DC-offset sliding variance exactness (zero catastrophic cancellation)
        rng = np.random.default_rng(241)
        x_base = rng.standard_normal(40000)
        tpl = rng.standard_normal((1, 200))
        ncc_clean, _ = overlap_save_ncc_batch(x_base, np.ones(40000, dtype=bool), tpl, fft_len=4096)
        ncc_dc, _ = overlap_save_ncc_batch(x_base + 1e6, np.ones(40000, dtype=bool), tpl, fft_len=4096)
        self.assertLess(float(np.max(np.abs(ncc_clean - ncc_dc))), 1e-8)

        # (a2) +1e6 DC offset + 5 s MaskedArray telemetry gap + 50-count HF stick-slip pulses near gap edge
        from scipy.signal import butter, sosfiltfilt
        from psysmon_matchfilter.mf_utils import prepare_continuous_trace

        scnls = [('XX', f'DC{i}', '', 'HHZ') for i in range(3)]
        sr = 100.0
        t0 = UTCDateTime('2025-06-01T00:00:00')
        sos_bp = butter(4, [8.0 / (0.5 * sr), 35.0 / (0.5 * sr)], btype='bandpass', output='sos')
        hf_waves = []
        for i in range(3):
            w = _ricker_wavelet(100, sr, f0=18.0 + 2.0 * i, t_peak=0.4)
            w = sosfiltfilt(sos_bp, w) * np.hanning(100)
            w = (w - np.mean(w)) / np.max(np.abs(w - np.mean(w))) * 50.0
            hf_waves.append(w)
        st_dc = _build_continuous_with_events(
            hf_waves, scnls, [sr] * 3, [0.0] * 3, 0.2, t0, total_dur=100.0,
            injections=[(30.0, 1.0), (57.5, 1.0)], noise_level=1.5, seed=242,
        )
        for tr in st_dc:
            arr = tr.data + 1e6  # huge +1e6 DC offset!
            mask = np.zeros(arr.size, dtype=bool)
            mask[5000:5500] = True  # 5 s gap [50..55 s], just 2.5 s before pulse at t=57.5 s!
            tr.data = np.ma.masked_array(arr, mask=mask)

        # Direct check: valid-only demeaning before zero-fill prevents +1e6 gap-edge ringing
        prep_arr, _prep_v, _, _ = prepare_continuous_trace(
            st_dc[0], pre_filter_mode='manual', fmin=8.0, fmax=35.0,
        )
        # Samples right next to gap edge [55.0..56.5 s] must stay near noise (~1.5), NOT 1e5 ringing!
        self.assertLess(float(np.max(np.abs(prep_arr[5500:5650]))), 15.0)

        chs_dc = [TemplateChannel(*sc, sr, wf, pre_sec=0.2) for sc, wf in zip(scnls, hf_waves)]
        bank_dc = TemplateBank(entries=[TemplateBankEntry('tdc', chs_dc, 0.2, 0.8, 'test', '')], source_path='')
        res_dc = scan_mfd_scipy(
            st_dc, bank_dc, threshold_mode='fixed', min_score_floor=0.70, min_chans_active=3,
            pre_filter_mode='manual', fmin=8.0, fmax=35.0,
        )
        self.assertEqual(len(res_dc['tdc'].detections), 2, "Failed to recover 50-count pulses on +1e6 DC gap stream")
        for d in res_dc['tdc'].detections:
            self.assertGreater(d['score'], 0.85)
            self.assertAlmostEqual(d['median_peak_amp'], 50.0, delta=12.0)

        # (b) Nanometric physical velocity stream (5e-9 m/s) in MFD, Subspace, & compute_stream_fingerprint
        nano_scale = 5e-9
        nano_waves = [(w / 50.0) * nano_scale for w in hf_waves]
        st_nano = _build_continuous_with_events(
            nano_waves, scnls, [sr] * 3, [0.0] * 3, 0.2, t0, total_dur=60.0,
            injections=[(30.0, 1.0)], noise_level=2e-10, seed=243,
        )
        chs_nano = [TemplateChannel(*sc, sr, wf, pre_sec=0.2) for sc, wf in zip(scnls, nano_waves)]
        al_nano = {sc: np.vstack([wf, 0.9 * wf + 0.1 * np.roll(wf, 1)]) for sc, wf in zip(scnls, nano_waves)}
        bank_nano = TemplateBank(
            entries=[TemplateBankEntry('tnano', chs_nano, 0.2, 0.8, 'redpy_aligned', '', aligned_events=al_nano)],
            source_path='',
        )
        res_nm = scan_mfd_scipy(st_nano, bank_nano, threshold_mode='fixed', min_score_floor=0.65, min_chans_active=3)
        self.assertEqual(len(res_nm['tnano'].detections), 1)
        self.assertGreater(res_nm['tnano'].detections[0]['score'], 0.85)
        self.assertAlmostEqual(res_nm['tnano'].detections[0]['median_peak_amp'], nano_scale, delta=1.5e-9)
        self.assertTrue(np.isfinite(res_nm['tnano'].detections[0]['delta_ml']))

        for agg in ('per_channel', 'joint_network'):
            res_ns = scan_subspace_scipy(
                st_nano, bank_nano, subspace_aggregation=agg, subspace_energy_threshold=0.95, subspace_max_dim=2,
                threshold_mode='fixed', min_score_floor=0.65, min_chans_active=3,
            )
            self.assertEqual(len(res_ns['tnano'].detections), 1, f"Nanometric subspace ({agg}) collapsed!")
            self.assertGreater(res_ns['tnano'].detections[0]['score'], 0.80)

        # Scientific-notation stream fingerprint detects bandpass change at 5e-9 m/s!
        fp_before = compute_stream_fingerprint(st_nano)
        st_nano_filt = st_nano.copy()
        st_nano_filt.filter('bandpass', freqmin=5.0, freqmax=25.0, corners=2, zerophase=True)
        fp_after = compute_stream_fingerprint(st_nano_filt)
        self.assertNotEqual(fp_before, fp_after)

    # ------------------------------------------------------------------
    # Test 25: Opt-In Burst Episodes, ep_0001 SQL Tag & 3-Artist vlines ViewNode Rendering
    # ------------------------------------------------------------------
    def test_25_burst_episode_summary_sql_tag_and_vlines_rendering(self):
        from matplotlib.collections import LineCollection
        from matplotlib.figure import Figure
        import psysmon.core.result as ps_result
        from psysmon_matchfilter.mf_core import TemplateScanResult, summarize_detection_episodes
        from psysmon_matchfilter.mf_detector import MatchedFilterDetectorNode
        from psysmon_matchfilter.plugins_mf_view import MatchedFilterViewNode

        t0 = UTCDateTime('2025-06-01T00:00:00')
        base_ts = float(t0.timestamp)

        # 1. Pure unit test of summarize_detection_episodes (regular vs accelerating vs Poisson + network_all)
        # Episode 1: strictly periodic (IET = 2.0 s, 10 events -> cv_iet < 0.05)
        reg_ts = [base_ts + 2.0 * i for i in range(10)]
        # Episode 2: accelerating + growing amplitude (first 5 IETs=4.0 s, amp=100; last 5 IETs=1.0 s, amp=250)
        acc_ts = [base_ts + 1000.0]
        for dt in [4.0, 4.0, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0]:
            acc_ts.append(acc_ts[-1] + dt)
        # Episode 3: random Poisson (exponential IETs -> cv_iet > 0.8)
        rng = np.random.default_rng(251)
        pois_iets = rng.exponential(scale=5.0, size=60)
        pois_ts = list(base_ts + 5000.0 + np.cumsum(pois_iets))

        synth_dets = []
        for ts in reg_ts:
            synth_dets.append({
                'template_id': 'fam00001', 'detection_timestamp': ts, 'detection_time_utc': UTCDateTime(ts).isoformat(),
                'score': 0.85, 'median_peak_amp': 100.0, 'max_peak_amp': 120.0, 'coh_peak_amp': 98.0,
                'delta_ml': 0.0, 'is_known_event': False, 'is_best_template': True,
            })
        for idx, ts in enumerate(acc_ts):
            amp = 100.0 if idx < 5 else 250.0
            synth_dets.append({
                'template_id': 'fam00001', 'detection_timestamp': ts, 'detection_time_utc': UTCDateTime(ts).isoformat(),
                'score': 0.82, 'median_peak_amp': amp, 'max_peak_amp': amp * 1.1, 'coh_peak_amp': amp,
                'delta_ml': 0.0, 'is_known_event': False, 'is_best_template': True,
            })
            # Co-detection on secondary template (is_best_template=False) to verify network_all ignores duplicates
            synth_dets.append({
                'template_id': 'fam00002', 'detection_timestamp': ts + 0.01, 'detection_time_utc': UTCDateTime(ts + 0.01).isoformat(),
                'score': 0.65, 'median_peak_amp': amp, 'max_peak_amp': amp * 1.1, 'coh_peak_amp': amp,
                'delta_ml': 0.0, 'is_known_event': False, 'is_best_template': False,
            })
        for ts in pois_ts:
            synth_dets.append({
                'template_id': 'fam00003', 'detection_timestamp': ts, 'detection_time_utc': UTCDateTime(ts).isoformat(),
                'score': 0.70, 'median_peak_amp': 100.0, 'max_peak_amp': 110.0, 'coh_peak_amp': 95.0,
                'delta_ml': 0.0, 'is_known_event': False, 'is_best_template': True,
            })

        eps = summarize_detection_episodes(synth_dets, grouping='per_template', max_gap_sec=60.0, min_events=5)
        self.assertEqual(len(eps), 4)  # ep1 (fam1 reg), ep2 (fam1 acc), ep3 (fam2 acc), ep4 (fam3 poisson)
        ep_reg = eps[0]
        ep_acc = [e for e in eps if e['template_id'] == 'fam00001'][1]
        ep_pois = [e for e in eps if e['template_id'] == 'fam00003'][0]
        self.assertEqual(ep_reg['episode_id'], 'ep_0001')
        self.assertLess(ep_reg['cv_iet'], 0.05)
        self.assertLess(ep_acc['iet_trend_ratio'], 0.5)
        self.assertGreater(ep_acc['amp_trend_ratio'], 2.0)
        self.assertGreater(ep_pois['cv_iet'], 0.8)

        eps_net = summarize_detection_episodes(synth_dets, grouping='network_all', max_gap_sec=60.0, min_events=5)
        self.assertEqual(len(eps_net), 3)  # secondary co-detections excluded -> 3 clean episodes!
        self.assertTrue(all(e['template_id'] == 'ALL' for e in eps_net))

        # 2. End-to-end MatchedFilterDetectorNode: opt-in default OFF vs ON (mf_burst_episodes.csv + ep_0001 SQL tag)
        scnls = [('XX', 'E1', '', 'HHZ'), ('XX', 'E2', '', 'HHZ')]
        sr = 100.0
        waves = _make_synthetic_event_waveforms(2, [sr, sr], duration=0.8, seed=252)
        tpl_dir = os.path.join(self.tmpdir, 'ep_tpls')
        os.makedirs(tpl_dir)
        st_t = Stream([
            Trace(waves[0], {'network': 'XX', 'station': 'E1', 'location': '', 'channel': 'HHZ', 'sampling_rate': sr, 'starttime': t0}),
            Trace(waves[1], {'network': 'XX', 'station': 'E2', 'location': '', 'channel': 'HHZ', 'sampling_rate': sr, 'starttime': t0}),
        ])
        st_t.write(os.path.join(tpl_dir, 'fam00001_stack.mseed'), format='MSEED', encoding='FLOAT64')
        np.savez(
            os.path.join(tpl_dir, 'fam00001_stack.npz'),
            pre_sec=np.float64(0.15), post_sec=np.float64(0.65),
            channels=np.array(['XX.E1.--.HHZ', 'XX.E2.--.HHZ'], dtype=object),
            samprates=np.array([sr, sr]),
        )
        # Inject a 7-event stick-slip episode spaced 2.0 s apart
        ep_injs = [(20.0 + 2.0 * k, 1.0) for k in range(7)]
        st_ep = _build_continuous_with_events(
            waves, scnls, [sr, sr], [0.0, 0.0], 0.15, t0, total_dur=60.0,
            injections=ep_injs, noise_level=15.0, seed=253,
        )

        # (2a) Default export_burst_episodes=False -> NO mf_burst_episodes.csv created
        project_off = self._new_project()
        out_off = os.path.join(self.tmpdir, 'ep_out_off')
        node_off = MatchedFilterDetectorNode(project=project_off)
        node_off.pref_manager.set_value('template_source_dir', tpl_dir)
        node_off.pref_manager.set_value('threshold_mode', 'fixed')
        node_off.pref_manager.set_value('min_score_floor', 0.55)
        node_off.pref_manager.set_value('min_chans_active', 2)
        node_off.pref_manager.set_value('trig_int_sec', 1.0)
        node_off.pref_manager.set_value('output_dir', out_off)
        node_off.pref_manager.set_value('generate_plots', False)
        node_off.pref_manager.set_value('export_psysmon_event_catalog', False)
        node_off.result_bag = ps_result.ResultBag()
        node_off.initialize()
        node_off.execute(st_ep, process_limits=(t0, t0 + 60.0))
        node_off.cleanup()
        self.assertFalse(os.path.exists(os.path.join(out_off, 'mf_burst_episodes.csv')))
        with open(os.path.join(out_off, 'mf_detections.csv'), 'r', encoding='utf-8') as fp:
            rows_off = list(csv.DictReader(fp))
        self.assertEqual(len(rows_off), 7)
        self.assertIn('episode_id', rows_off[0])
        self.assertEqual(rows_off[0]['episode_id'], '')

        # (2b) Opt-in export_burst_episodes=True -> mf_burst_episodes.csv + episode_id + ep_0001 SQL tag + shaded timeline
        project_on = self._new_project()
        out_on = os.path.join(self.tmpdir, 'ep_out_on')
        node_on = MatchedFilterDetectorNode(project=project_on)
        node_on.pref_manager.set_value('template_source_dir', tpl_dir)
        node_on.pref_manager.set_value('threshold_mode', 'fixed')
        node_on.pref_manager.set_value('min_score_floor', 0.55)
        node_on.pref_manager.set_value('min_chans_active', 2)
        node_on.pref_manager.set_value('trig_int_sec', 1.0)
        node_on.pref_manager.set_value('output_dir', out_on)
        node_on.pref_manager.set_value('psysmon_output_catalog_name', 'mf_ep_cat')
        node_on.pref_manager.set_value('export_burst_episodes', True)
        node_on.pref_manager.set_value('episode_max_gap_sec', 10.0)
        node_on.pref_manager.set_value('episode_min_events', 5)
        node_on.result_bag = ps_result.ResultBag()
        node_on.initialize()
        node_on.execute(st_ep, process_limits=(t0, t0 + 60.0))
        node_on.cleanup()

        ep_csv = os.path.join(out_on, 'mf_burst_episodes.csv')
        self.assertTrue(os.path.isfile(ep_csv))
        with open(ep_csv, 'r', encoding='utf-8') as fp:
            ep_rows = list(csv.DictReader(fp))
        self.assertEqual(len(ep_rows), 1)
        self.assertEqual(ep_rows[0]['episode_id'], 'ep_0001')
        self.assertEqual(int(ep_rows[0]['n_events']), 7)
        self.assertLess(float(ep_rows[0]['cv_iet']), 0.05)

        with open(os.path.join(out_on, 'mf_detections.csv'), 'r', encoding='utf-8') as fp:
            rows_on = list(csv.DictReader(fp))
        self.assertTrue(all(r['episode_id'] == 'ep_0001' for r in rows_on))
        self.assertTrue(os.path.isfile(os.path.join(out_on, 'plots', 'mf_timeline.png')))

        # Verify SQL EventCatalog carries BOTH fam_00001 AND ep_0001 tags!
        sess = project_on.getDbSession()
        try:
            ev_orm = project_on.dbTables['event']
            evs = sess.query(ev_orm).all()
            self.assertEqual(len(evs), 7)
            for ev in evs:
                tags_s = str(ev.tags or '')
                self.assertIn('fam_00001', tags_s)
                self.assertIn('ep_0001', tags_s)
                self.assertGreaterEqual(float(ev.end_time) - float(ev.start_time), 1.0)
        finally:
            sess.close()

        # 3. MatchedFilterViewNode vectorized vlines rendering: 500 detections -> <= 3 LineCollection artists + O(1) measure
        fig = Figure(figsize=(6, 2))
        ax = fig.add_subplot(1, 1, 1)
        vn = MatchedFilterViewNode.__new__(MatchedFilterViewNode)
        vn.plot_panel = SimpleNamespace(axes=ax)
        vn.annotation_artists = []
        vn._net_line = None
        vn._ch_line = None
        vn._thr_line = None
        vn._floor_line = None
        vn._hud_text = None
        vn._dynamic_artists = []
        vn._measure_times = None
        vn._measure_net = None
        vn._measure_ch = None
        vn._measure_mode = 'mfd'

        n_pts = 6000
        net_arr = np.zeros(n_pts, dtype=np.float64)
        net_arr[3000] = 0.92
        dets_500 = [
            {
                'detection_timestamp': base_ts + 0.1 * k,
                'detection_time_utc': UTCDateTime(base_ts + 0.1 * k).isoformat(),
                'is_known_event': (k % 2 == 0),
                'score': 0.8,
            }
            for k in range(500)
        ]
        other_100 = [{'detection_timestamp': base_ts + 0.5 * k} for k in range(100)]
        fake_res = TemplateScanResult(
            template_id='fam00001',
            detection_mode='mfd',
            backend='scipy_fft',
            grid_starttime=t0,
            grid_sr=100.0,
            network_score=net_arr,
            n_chans_active=np.full(n_pts, 2, dtype=np.int32),
            per_channel_scores={('XX', 'E1', '', 'HHZ'): net_arr.copy()},
            median_score=0.01,
            mad_score=0.02,
            threshold_used=0.35,
            detections=dets_500,
            n_amp_rejected=7,
        )
        vn.plot_mf_result(fake_res, other_100, ('XX', 'E1', '', 'HHZ'), display_mode='network_and_channel')
        self.assertLessEqual(len(vn._dynamic_artists), 3)
        self.assertTrue(all(isinstance(art, LineCollection) for art in vn._dynamic_artists))
        self.assertIn('amp-rej=7', vn._hud_text.get_text())
        meas = vn.measure(SimpleNamespace(xdata=base_ts + 30.0))
        self.assertIsNotNone(meas)
        self.assertAlmostEqual(meas[0]['xy'][1], 0.92, places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
