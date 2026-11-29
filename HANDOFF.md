# `psysmon_matchfilter` — Developer & AI Handoff (`v0.2.0`)

## 1. Overview & Repository Boundaries

- **Package Root**: `/home/db/Software/psysmon/psysmon_matchfilter/` (local Git repo on `main`, remote `git@github.com:da0bi/psysmon_matchfilter.git`, auto-discovered by pSysmon via `ext_pkg_dir = "/home/db/Software/psysmon"`).
- **Environment**: Managed by `/home/db/Software/psysmon/pyproject.toml` + `uv.lock` (`.venv` Python 3.13, NumPy 2.4.2, SciPy 1.18.1, ObsPy 1.5.1, PyTables 3.11.1, Matplotlib 3.10.9, wxPython 4.2.4, EQcorrscan 0.5.2 PR #615 @ `d6565f806d64a7caedf083cbf07f3e1958b80f18`).
- **Immutable Upstream / Sibling Repos (NEVER MODIFY)**:
  - `/home/db/Software/psysmon/psysmon`
  - `/home/db/Software/REDPy`
  - `/home/db/Software/psysmon/psysmon_redpy`
  - `/home/db/Software/psysmon/psysmon_seismic`
  - `/home/db/Software/psysmon/mfp_beamforming`

---

## 2. Module & Documentation Map (10 Thoroughly Documented Modules + 3 User Guides + 25 Tests)

| Path | Role | Key Symbols |
|---|---|---|
| [`__init__.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/__init__.py) | pSysmon external package manifest (`v0.2.0`) + idempotent locale guard | `collection_node_modules`, `plugin_modules` |
| [`mf_utils.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_utils.py) | `NORM_ZERO_FLOOR` (`1e-18`), `resolve_num_workers`, `parse_optional_float`, zero-copy single-segment `merge_continuous_stream`, gap-safe & parallel trace prep, Strategy B `compute_pre_amplitude_mask` ($O(N)$ prefix-sum pad), $10^5\times$ scale-mismatch guard, dir-aware `peek_template_padding` & `path_content_mtime`, SQLAlchemy 1.4 pick loader, preset I/O, ResultBag & SQL EventCatalog export (`ep_0001` tag), wx scrolled dock helper | `resolve_num_workers`, `parse_optional_float`, `prepare_continuous_trace`, `prepare_traces_parallel`, `compute_pre_amplitude_mask`, `check_amplitude_scale_mismatch`, `export_detections_to_psysmon_catalog` |
| [`mf_templates.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_templates.py) | 5-format universal template loader (zero `redpy` import; direct read-only PyTables for `*.h5`), physical `phys_unit_norm_data`, vectorized row-norm stacking, `psysmon_redpy` `normalize_mode` `ref_amp` extraction, proportional crop `ref_amp` rescaling | `TemplateChannel`, `TemplateBankEntry`, `TemplateBank`, `load_template_bank` |
| [`mf_core.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_core.py) | Tile-local DC-shifted `float64` overlap-save FFT + prefix-sum sliding variances (`VAR_ZERO_FLOOR=1e-36`), RAM-capped channel-outer micro-batching (`<= 350 MB`), Disjoint Time-Tile `ThreadPoolExecutor` (`n_workers`, `workers=1` inside tiles), `4.29x` in-place `partition` MAD, Fourier sub-sample shift (`exp(+2j*pi*f*frac)`), raw + unbiased coherent least-squares amplitudes + BLAS $k\times k$ `lstsq` outage projection + Strategy A gates + direct `float32` snippets, $O(1)$-bucket dedup & best-template attribution, vectorized `summarize_detection_episodes` | `overlap_save_dot_and_var_batch`, `overlap_save_ncc_batch`, `scan_mfd_scipy`, `estimate_detection_amplitudes`, `estimate_relative_amplitude_and_dml`, `deduplicate_detections_per_template`, `annotate_best_template`, `summarize_detection_episodes` |
| [`mf_subspace.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_subspace.py) | Harris (2006) rank-$k$ SVD subspace builder (dual physical & 1-bit bases, vectorized row norm) & multi-core Disjoint Time-Tile scanner (`per_channel` + exact `joint_network`), shared `raw_amp_cache`, Strategy A & B | `SubspaceBasis`, `build_subspace_basis`, `scan_subspace_scipy` |
| [`mf_eqcorrscan.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_eqcorrscan.py) | Strictly lazy-imported live EQcorrscan PR #615 benchmark adapter (`n_workers` -> `cores`, FFTW-safe Strategy B zero-masking + `proc_valid_map`, Strategy A gates, full amplitude parity, auto-subchunked subspace) | `scan_mfd_eqcorrscan`, `scan_subspace_eqcorrscan` |
| [`mf_plots.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_plots.py) | Strictly headless OO Matplotlib (`Figure` + `FigureCanvasAgg`, zero `pyplot`), `50x` vectorized epoch-to-mpl-date conversion, single-pass $O(M)$ grouping, optional timeline episode shading, physical-waveform overlays with `amp=` labels | `plot_detection_timeline`, `plot_score_histogram`, `plot_templates_summary`, `plot_top_detection_overlays` |
| [`mf_template_builder.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_template_builder.py) | `EventLooper` child node for `event_start` & moveout-aware `per_station_picks` templates (`post_sec` down to `0.10 s`, `n_workers` intentionally omitted) | `MatchedFilterTemplateBuilderNode` |
| [`mf_detector.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_detector.py) | `TimeWindowLooper` child node (`n_workers`, `keep_continuous_curves=False`, zero-re-filter snippet heap, Strategy A/B `TextEditPrefItem`, opt-in `export_burst_episodes`, cumulative `_amp_rejected_by_tpl`, deterministic `cleanup()` order) | `MatchedFilterDetectorNode` |
| [`plugins_mf_view.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/plugins_mf_view.py) | `TraceDisplay` `ViewPlugin` (`CTRL+M` / `ALT+M`), `:.6e` + 64-pt RMS stream fingerprint, `path_content_mtime` bank cache, Strategy A/B + `n_workers`, 3-artist `axes.vlines()` `LineCollection` rendering, $O(1)$ `measure()`, `amp-rej` HUD | `MatchedFilterView`, `MatchedFilterViewNode`, `run_view_scan`, `compute_stream_fingerprint` |
| [`tests/test_matchfilter.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/tests/test_matchfilter.py) | 25-test automated verification, physical amplitude, multi-core tile parity, precision, episode & live EQcorrscan suite | `TestPsysmonMatchFilter` (`test_01`–`test_25`) |
| [`MatchFilter_psysmon_guide.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/MatchFilter_psysmon_guide.md) | General-purpose `psysmon_matchfilter` v0.2.0 toolbox manual | User Reference |
| [`docs/redpy_to_matchfilter_workflow.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/docs/redpy_to_matchfilter_workflow.md) | Exact 6-stage `psysmon_redpy` -> `psysmon_matchfilter` -> `RedpyFamilyStackNode` GUI parameter cookbook | Operational Workflow |
| [`docs/detect_stick_slip_bursts.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/docs/detect_stick_slip_bursts.md) | Focused scientific & parameter-tuning guide for small-amplitude, short-duration stick-slip bursts | Specialist Guide |

---

## 3. Critical Design Invariants (Do Not Break)

1. **Zero Top-Level `eqcorrscan`, `redpy`, or `matplotlib.pyplot` Imports**:
   - Importing `redpy` inside `TraceDisplay` breaks wxPython `WXAgg` (`redpy/outputs/image.py` calls `matplotlib.use('agg')`). REDPy `.h5` files MUST continue to be read via read-only PyTables (`tables.open_file(path, mode='r')`).
   - `eqcorrscan` is imported strictly inside `scan_mfd_eqcorrscan` / `scan_subspace_eqcorrscan`.
2. **Zero `ActionItem` on `CollectionNode`s**:
   - `psysmon.core.json_util.CollectionFileEncoder` only converts `PreferenceItem` subclasses and `CustomPrefItem`. `ActionItem` is allowed ONLY inside `MatchedFilterView` (`ViewPlugin`).
3. **Numerical, Precision & Threading Invariants (`v0.2.0`)**:
   - **Never run silent `float32` FFTs**: keep overlap-save FFT and prefix-sum sliding variances strictly `float64` with tile-local/global DC mean shift (prevents catastrophic cancellation on `+1e6`-count traces and `float32` roundoff leakage from giant earthquakes onto small stick-slip bursts).
   - **Nanometric `m/s` Floors**: maintain `NORM_ZERO_FLOOR = 1e-18` and `VAR_ZERO_FLOOR = 1e-36` across all norm/variance/fingerprint checks, and format `compute_stream_fingerprint` in scientific notation (`:.6e`).
   - **Zero Nested Oversubscription**: inside Disjoint Time-Tile `ThreadPoolExecutor` workers, always call `scipy.fft.rfft(..., workers=1)` / `irfft(..., workers=1)`, and run `np.linalg.svd` outside worker threads. Keep `resolve_num_workers(0, auto_cap=4)` capped at `4` by default (empirically optimal before DRAM bandwidth saturation).
   - **Gap-Safe Filtering**: demean ONLY valid (`~mask & isfinite`) samples before zero-filling masked telemetry gaps and running bandpass filtering.
   - **Deterministic `cleanup()` Ordering**: in `MatchedFilterDetectorNode.cleanup()`, execute `deduplicate_detections_per_template()` -> `annotate_best_template()` -> (if `export_burst_episodes`) `summarize_detection_episodes()` strictly BEFORE CSV export, timeline plotting, ResultBag publishing, and SQL `EventCatalog` writing.
4. **Upstream pSysmon Quirks Worked Around**:
   - `pick/core.py:350,353` has broken SQLAlchemy 1.4+ syntax (`in` and generator in `or_()`), and manual `TraceDisplay` picks often have `ev_id IS NULL`. Always use `mf_utils.load_event_picks_from_sql()`.
   - `Event.from_db_event()` leaves `det.channel = None` until `event.assign_channel_to_detections(inv)` is called.
   - `EventLooper` enforces `min_event_length = 1 s` → exported SQL events MUST enforce `end_time >= start_time + 1.01`.
   - `TimeWindowLooper` uses preference key `'chunked'` (guard both `'chunked'` and `'process_chunked'`).
   - `TraceDisplay` uses `curChannel.parent.location` for `getViewContainer(...)`, `curChannel.parent.obspy_location` for ObsPy `stream.select(...)`, camelCase `plotStation`, snake_case `parent_viewport`, and Matplotlib 3.10-safe `artist.remove()` in `clear_annotation_artist`.
5. **EQcorrscan PR #615 Parity Rules**:
   - MFD onset recovery: `t_onset = d.detect_time - min_c(moveout_c - pre_sec_c)`.
   - MFD score normalization: `mean_cc = d.detect_val / d.no_chans`.
   - Strategy B masking for EQcorrscan MUST zero-fill masked samples (never `NaN`, which poisons FFTW) while enforcing `n_unmasked_chans >= eff_min_ch` via `proc_valid_map`.
   - Subspace RAM protection: keep `eqcorrscan_subspace_chunk_sec` sub-chunking active (upstream `_do_ffts` runs a full-stream FFT over `Nc * N`).
6. **SQL Catalog Safety**:
   - Never overwrite an existing catalog in `replace_catalog` mode unless `author_uri == 'matchfilter'` or `[psysmon_matchfilter]` is in `description`.
   - Preserve zero-padded `fam_00001` tags (and optional `ep_0001` episode tags) for direct `EventLooper -> RedpyFamilyStackNode` interoperability.

---

## 4. Verification Commands

```bash
# 1. Syntax check all 11 Python files
python3 -m py_compile /home/db/Software/psysmon/psysmon_matchfilter/*.py \
    /home/db/Software/psysmon/psysmon_matchfilter/tests/test_matchfilter.py

# 2. Run full 25-test verification + live EQcorrscan parity + 24h benchmark
/home/db/Software/psysmon/.venv/bin/python -m unittest -v \
    /home/db/Software/psysmon/psysmon_matchfilter/tests/test_matchfilter.py

# 3. Sibling package regression checks (note PYTHONPATH)
PYTHONPATH=/home/db/Software/psysmon /home/db/Software/psysmon/.venv/bin/python -m unittest -v \
    psysmon_redpy.tests.test_integration
PYTHONPATH=/home/db/Software/psysmon /home/db/Software/psysmon/.venv/bin/python -m unittest -v \
    psysmon_seismic.tests.test_integration
```
