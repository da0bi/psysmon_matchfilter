# `psysmon_matchfilter` — Developer & AI Handoff (`v0.1.0`)

## 1. Overview & Repository Boundaries

- **Package Root**: `/home/db/Software/psysmon/psysmon_matchfilter/` (local Git repo on `main`, auto-discovered by pSysmon via `ext_pkg_dir = "/home/db/Software/psysmon"`).
- **Environment**: Managed by `/home/db/Software/psysmon/pyproject.toml` + `uv.lock` (`.venv` Python 3.13, NumPy 2.4.2, SciPy 1.18.1, ObsPy 1.5.1, PyTables 3.11.1, Matplotlib 3.10.9, wxPython 4.2.4, EQcorrscan 0.5.2 PR #615 @ `d6565f806d64a7caedf083cbf07f3e1958b80f18`).
- **Immutable Upstream / Sibling Repos (NEVER MODIFY)**:
  - `/home/db/Software/psysmon/psysmon`
  - `/home/db/Software/REDPy`
  - `/home/db/Software/psysmon/psysmon_redpy`
  - `/home/db/Software/psysmon/psysmon_seismic`
  - `/home/db/Software/psysmon/mfp_beamforming`

---

## 2. Module Map (10 Collision-Proof Modules + Tests)

| Module | Role | Key Symbols |
|---|---|---|
| [`__init__.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/__init__.py) | pSysmon external package manifest + idempotent locale guard | `collection_node_modules`, `plugin_modules` |
| [`mf_utils.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_utils.py) | SCNL/dedup matching, trace prep, cached padding, SQLAlchemy 1.4 pick loader, preset I/O, ResultBag & SQL EventCatalog export, wx scrolled dock helper | `match_template_channels_to_stream`, `peek_template_padding`, `load_event_picks_from_sql`, `export_detections_to_psysmon_catalog`, `build_scrolled_pref_panel` |
| [`mf_templates.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_templates.py) | 5-format universal template loader (zero `redpy` import; direct read-only PyTables for `*.h5`) | `TemplateChannel`, `TemplateBankEntry`, `TemplateBank`, `load_template_bank` |
| [`mf_core.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_core.py) | Overlap-save FFT NCC + `float64` prefix-sum sliding variances, mixed-rate network stacking, MAD/floor + dead-window guard, sub-sample refinement, $\Delta M_L$, global dedup | `overlap_save_dot_and_var_batch`, `overlap_save_ncc_batch`, `scan_mfd_scipy`, `deduplicate_detections_per_template`, `annotate_best_template` |
| [`mf_subspace.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_subspace.py) | Harris (2006) rank-$k$ SVD subspace builder & scanner (`per_channel` + exact `joint_network`) | `SubspaceBasis`, `build_subspace_basis`, `scan_subspace_scipy` |
| [`mf_eqcorrscan.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_eqcorrscan.py) | Strictly lazy-imported live EQcorrscan PR #615 benchmark adapter (MFD + auto-subchunked subspace) | `scan_mfd_eqcorrscan`, `scan_subspace_eqcorrscan` |
| [`mf_plots.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_plots.py) | Strictly headless OO Matplotlib (`Figure` + `FigureCanvasAgg`, zero `pyplot`) | `plot_detection_timeline`, `plot_score_histogram`, `plot_templates_summary`, `plot_top_detection_overlays` |
| [`mf_template_builder.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_template_builder.py) | `EventLooper` child node for `event_start` & moveout-aware `per_station_picks` templates | `MatchedFilterTemplateBuilderNode` |
| [`mf_detector.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_detector.py) | `TimeWindowLooper` child node for continuous MFD/Subspace detection + bounded top-$K$ snippet heap | `MatchedFilterDetectorNode` |
| [`plugins_mf_view.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/plugins_mf_view.py) | `TraceDisplay` `ViewPlugin` (`CTRL+M` / `ALT+M`) + `ViewNode` (`measure()`, Matplotlib 3.10 safe) | `MatchedFilterView`, `MatchedFilterViewNode`, `run_view_scan` |
| [`tests/test_matchfilter.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/tests/test_matchfilter.py) | 18-test automated verification & live EQcorrscan parity suite | `TestPsysmonMatchFilter` |

---

## 3. Critical Design Invariants (Do Not Break)

1. **Zero Top-Level `eqcorrscan`, `redpy`, or `matplotlib.pyplot` Imports**:
   - Importing `redpy` inside `TraceDisplay` breaks wxPython `WXAgg` (`redpy/outputs/image.py` calls `matplotlib.use('agg')`). REDPy `.h5` files MUST continue to be read via read-only PyTables (`tables.open_file(path, mode='r')`).
   - `eqcorrscan` is imported strictly inside `scan_mfd_eqcorrscan` / `scan_subspace_eqcorrscan`.
2. **Zero `ActionItem` on `CollectionNode`s**:
   - `psysmon.core.json_util.CollectionFileEncoder` only converts `PreferenceItem` subclasses and `CustomPrefItem`. `ActionItem` is allowed ONLY inside `MatchedFilterView` (`ViewPlugin`).
3. **Upstream pSysmon Quirks Worked Around**:
   - `pick/core.py:350,353` has broken SQLAlchemy 1.4+ syntax (`in` and generator in `or_()`), and manual `TraceDisplay` picks often have `ev_id IS NULL`. Always use `mf_utils.load_event_picks_from_sql()`.
   - `Event.from_db_event()` leaves `det.channel = None` until `event.assign_channel_to_detections(inv)` is called.
   - `EventLooper` enforces `min_event_length = 1 s` → exported SQL events MUST enforce `end_time >= start_time + 1.01`.
   - `TimeWindowLooper` uses preference key `'chunked'` (guard both `'chunked'` and `'process_chunked'`).
   - `TraceDisplay` uses `curChannel.parent.location` for `getViewContainer(...)`, `curChannel.parent.obspy_location` for ObsPy `stream.select(...)`, camelCase `plotStation`, and Matplotlib 3.10-safe `artist.remove()` in `clear_annotation_artist`.
4. **EQcorrscan PR #615 Parity Rules**:
   - MFD onset recovery: `t_onset = d.detect_time - min_c(moveout_c - pre_sec_c)`.
   - MFD score normalization: `mean_cc = d.detect_val / d.no_chans`.
   - Subspace RAM protection: keep `eqcorrscan_subspace_chunk_sec` sub-chunking active (upstream `_do_ffts` runs a full-stream FFT over `Nc * N`).
5. **SQL Catalog Safety**:
   - Never overwrite an existing catalog in `replace_catalog` mode unless `author_uri == 'matchfilter'` or `[psysmon_matchfilter]` is in `description`.
   - Preserve zero-padded `fam_00001` tags for direct `EventLooper -> RedpyFamilyStackNode` interoperability.

---

## 4. Verification Commands

```bash
# Run full 18-test verification + live EQcorrscan parity + 24h benchmark
/home/db/Software/psysmon/.venv/bin/python -m unittest -v \
    /home/db/Software/psysmon/psysmon_matchfilter/tests/test_matchfilter.py

# Sibling package regression checks
/home/db/Software/psysmon/.venv/bin/python -m unittest -v \
    /home/db/Software/psysmon/psysmon_redpy/tests/test_integration.py
/home/db/Software/psysmon/.venv/bin/python -m unittest -v \
    /home/db/Software/psysmon/psysmon_seismic/tests/test_integration.py
```
