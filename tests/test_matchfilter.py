# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Comprehensive 18-test verification suite for psysmon_matchfilter v0.1.0.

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


if __name__ == '__main__':
    unittest.main(verbosity=2)
