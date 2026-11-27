# Matched-Filter & Subspace Detection in pSysmon: Architecture, Node Reference & Best Practice Guide

The **`psysmon_matchfilter`** package integrates **Vectorized FFT Matched-Filter Detection (MFD)** and **Harris (2006) rank-$k$ SVD Subspace Detection** into the **pSysmon** seismological processing and monitoring framework, with optional live **EQcorrscan** (PR #615 / v0.5.2) parity benchmarking.

---

## 1. Package Architecture & External Implementation

To keep upstream **`psysmon`**, **`REDPy`**, **`psysmon_redpy`**, **`psysmon_seismic`**, and **`mfp_beamforming`** 100% untouched, `psysmon_matchfilter` is implemented as a standalone **External pSysmon Package** located at:

- **External Package Root**: [`/home/db/Software/psysmon/psysmon_matchfilter/`](file:///home/db/Software/psysmon/psysmon_matchfilter/)
- **Auto-Discovery**: Loaded automatically via `ext_pkg_dir = "/home/db/Software/psysmon"` in `~/.config/psysmon/psysmon.cfg`, alongside `psysmon_redpy` and `psysmon_seismic`.
- **Collision-Proof Naming**: All 10 modules use the `mf_*` / `plugins_mf_*` prefix (`__init__.py`, `mf_utils.py`, `mf_templates.py`, `mf_core.py`, `mf_subspace.py`, `mf_eqcorrscan.py`, `mf_plots.py`, `mf_template_builder.py`, `mf_detector.py`, `plugins_mf_view.py`).
- **Strict Import Isolation**: Zero top-level imports of `eqcorrscan`, `redpy`, or `matplotlib.pyplot`. REDPy HDF5 databases (`*.h5`) are read directly via **read-only PyTables** (`tables.open_file(..., mode='r')`), keeping `TraceDisplay`'s wxPython `WXAgg` backend 100% safe.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                 pSysmon Core                                 │
│  WaveClients · GeometryInventory · ProcessingStack · ResultBag · SQL Tables  │
└──────────┬────────────────────────────┬────────────────────────────┬─────────┘
           │                            │                            │
           ▼                            ▼                            ▼
  [EventLooper]               [TraceDisplay (CTRL+M/ALT+M)]   [TimeWindowLooper]
           │                            │                            │
           ▼                            ▼                            ▼
  MatchedFilterTemplateBuilderNode   MatchedFilterView      MatchedFilterDetectorNode
  (mf_template_builder.py)           (plugins_mf_view.py)   (mf_detector.py)
  • event_start & per_station_picks  • Live network+ch CC/z • scipy_fft overlap-save
  • SQLAlchemy 1.4 pick loader       • MeasurePoint (M)     • Harris SVD subspace
  • 3C HHZ -> HHE/HHN inheritance    • Scrolled dock        • Optional EQcorrscan
  • FLOAT64 .mseed + .npz + index    • Preset JSON export   • Top-K overlays + SQL
```

---

## 2. Supported Template Sources (`mf_templates.py`)

Both `MatchedFilterDetectorNode` and `MatchedFilterView` natively ingest **5 template formats**:

| Format | Expected Files | MFD | SVD Subspace ($k>1$) | Physical `ref_amp` & `known_event_times` |
|---|---|---|---|---|
| **1. Builder Archive** (`mf_builder`) | `mf_templates_index.csv` + `tpl_*.mseed` + `.npz` | Yes | Rank-1 fallback | Exact `ref_amp_by_ch` & `event_start_utc` from `.npz` |
| **2. `psysmon_redpy` Family Stacks** (`redpy_stack`) | `famNNNNN_stack.mseed` + `.npz` (+ auto-harvested sibling `_meta.csv` & aligned streams) | Yes | Auto-enabled if sibling `_aligned.*` exists | Auto-harvested from sibling `famNNNNN_aligned_events_meta.csv` |
| **3. `psysmon_redpy` Aligned Streams** (`redpy_aligned`) | `famNNNNN_aligned.pkl`/`.mseed` or split `famNNNNN_<SCNL>_aligned.*` | Yes | Full rank-$k$ SVD | Extracted from `tr.stats.redpy` or `_meta.csv` |
| **4. Direct REDPy HDF5** (`redpy_h5`) | `<groupname>.h5` or REDPy run dir (read-only PyTables, zero `redpy` import) | Yes | Full rank-$k$ SVD | Exact `windowAmp` & `startTime + windowStart/sr` |
| **5. Generic ObsPy Streams** (`generic_stream`) | Single or folder of `.mseed`, `.sac`, `.pkl` | Yes | Rank-1 fallback | Peak amplitude from trace; moveout from relative `starttime` |

---

## 3. Node & Plugin Reference

### 3.1 `MatchedFilterTemplateBuilderNode` (`EventLooper` Child — `mf_template_builder.py`)

Builds lossless `FLOAT64` MiniSEED + sibling `.npz` moveout-aware templates from any pSysmon SQL `EventCatalog` (and optional SQL `pick` table).

- **Timing & Picks Tab**:
  - `time_reference_mode`: `'event_start'` (all channels cut around `event.start_time`, moveout = `0`) or `'per_station_picks'` (queries SQL `pick` table directly, matching both `pick.ev_id == event.db_id` and manual `TraceDisplay` picks with `ev_id IS NULL` within `[event.start - tol, event.end + tol]`; inherits `HHZ` picks across 3C `HHE`/`HHN` at the `(net, sta, loc)` sensor level).
  - `pick_label_filter` (default `'P'`): Comma/space-separated phase labels (blank = accept all).
  - `require_station_pick` (default `False`): Unchecked falls back to `event.start_time` (`moveout=0.0`) with a warning for unpicked stations; checked skips unpicked stations.
  - `pick_time_tol_sec` (`2.0 s`), `pre_sec` (`2.0 s`), `post_sec` (`8.0 s`), `edge_buffer_sec` (`5.0 s`), `max_pick_offset_sec` (`10.0 s`, automatically added to `post_stream_length` in `per_station_picks` mode so `EventLooper` never truncates late arrivals).
- **Filtering & Output Tab**:
  - `station_filter`, `channel_filter`, `pre_filter_mode` (`'none'` default trusting `ProcessingStack`, or `'manual'`), `fmin`, `fmax`, `target_samprate` (`0 = keep native`), `template_prefix` (`'tpl'`), `output_dir` (blank → `<event_looper_dir>/mf_templates/`), `export_result_bag`.

### 3.2 `MatchedFilterView` (`TraceDisplay` Plugin — `plugins_mf_view.py`)

Interactive visual parameter tuning directly inside `TraceDisplay`:
- **Shortcuts**: **`CTRL+M`** toggles the matched-filter view strip; **`ALT+M`** toggles the scrollable preferences dock.
- **Template Controls**: `template_source_path` + **`Browse File...`** and **`Browse Folder...`** buttons, `family_filter`, `selected_template`, `crop_pre_sec` / `crop_post_sec`, `ignore_network_location`.
- **Detection & Subspace Controls**: `detection_mode` (`'mfd'` / `'subspace'`), `threshold_mode` (`'mad_and_floor'` / `'mad'` / `'fixed'`), `mad_multiplier`, `min_score_floor`, `min_chans_active`, `trig_int_sec`, `known_event_tol_sec`, `use_1bit`, `subspace_aggregation`, `subspace_energy_threshold`, `subspace_max_dim`, `pre_filter_mode`, `fmin`, `fmax`.
- **Display & Actions**:
  - `display_mode`: **`'network_and_channel'`** (default: bold network score overlaid on subtle per-channel score), `'network_only'`, or `'channel_only'`.
  - `show_all_template_markers`: Unchecked (default) scans only `selected_template` for fast `< 30 ms` pan/zoom; checked overlays green dotted markers from all loaded templates.
  - **`Compute / Refresh`** and **`Export Preset JSON...`** (directly loadable in `MatchedFilterDetectorNode`).
- **Native `MeasurePoint` (`M`) Readout**: Press `M` and click anywhere in a matched-filter pane to inspect exact ISO UTC timestamp, network score, and per-channel score with live red crosshairs.

### 3.3 `MatchedFilterDetectorNode` (`TimeWindowLooper` Child — `mf_detector.py`)

Continuous multi-window detector with bounded RAM and full pSysmon catalog/result integration:
- **Templates Tab**: `template_source_dir` (`DirBrowsePrefItem`) + `template_source_file` (`FileBrowsePrefItem`, overrides dir if set), `preset_file` (optional JSON preset from `MatchedFilterView`), `family_filter`, `station_filter`, `channel_filter`, `crop_pre_sec`, `crop_post_sec`, `ignore_network_location` (automatically deduplicates `ArrayStackingNode(output_mode='replicate')` beams), `pre_filter_mode` (`'none'` / `'template_band'` / `'manual'`), `fmin`, `fmax`.
- **Detection & Threshold Tab**: `detection_mode` (`'mfd'` / `'subspace'`), `threshold_mode` (`'mad_and_floor'` / `'mad'` / `'fixed'`), `mad_multiplier` (`8.0`), `min_score_floor` (`0.35`), `min_chans_active` (`2`), `trig_int_sec` (`5.0 s`), `known_event_tol_sec` (`2.0 s`), `use_1bit` (`False`).
- **Subspace SVD Tab**: `subspace_aggregation` (`'per_channel'` default outage-resilient, or `'joint_network'` exact Harris 2006 / EQcorrscan `multiplex=True` parity), `subspace_energy_threshold` (`0.90`), `subspace_max_dim` (`5`).
- **Backend & Output Tab**:
  - `backend`: `'scipy_fft'` (default, overlap-save FFT, mixed-rate native, `< 600 MB` RAM) or `'eqcorrscan'` (live EQcorrscan PR #615 benchmark adapter, lazy-imported).
  - `fft_len` (`8192`), `eqcorrscan_subspace_chunk_sec` (`3600.0 s` auto-subchunking).
  - `output_dir` (blank → `<looper_dir>/matchfilter/`), `generate_plots` (`True`), `top_k_plot_snippets` (`6`), `export_result_bag` (`True`).
  - `export_psysmon_event_catalog` (`True`), `psysmon_output_catalog_name` (blank → `mf_<run>`), `psysmon_export_mode` (`'replace_catalog'` / `'append_new'`), `catalog_dedup_mode` (`'best_template'` default / `'per_template'`), `catalog_new_only` (`False`).

---

## 4. Recommended End-to-End Workflows

### Workflow A — `REDPy → Matched Filter → RedpyFamilyStackNode` Round-Trip
1. Run `psysmon_redpy` (`RedpyDetectorNode`, optionally `RedpyFamilyStackNode`) to discover repeating families and export `stacks/` (or point directly at `<groupname>.h5`).
2. Open `TraceDisplay`, add your usual `ProcessingStack` bandpass (`CTRL+P`), toggle **`MatchedFilterView` (`CTRL+M` / `ALT+M`)**, select the `stacks/` folder or `.h5` file, tune `mad_multiplier` and `min_score_floor`, and click **`Export Preset JSON...`**.
3. Create a collection: `TimeWindowLooper` (`chunked=False`, `window_length=86400 s`) → `ProcessingStack` (matching passband) → `MatchedFilterDetectorNode` (load preset JSON, set `template_source_dir`).
4. Inspect the exported `mf_<run>` SQL `EventCatalog` directly in `TraceDisplay` (`show events`).
5. *(Ecosystem Synergy)* Because `mf_<run>` preserves zero-padded `fam_00001` tags and enforces `end_time >= start_time + 1.01 s`, you can feed `mf_<run>` straight into **`EventLooper → RedpyFamilyStackNode`** to compute ultra-high-SNR 3C stacks of all newly discovered detections per family.

### Workflow B — Picked Catalog Templates → Continuous Matched-Filter Scan
1. Run `EventLooper` on an analyst SQL catalog with **`MatchedFilterTemplateBuilderNode`** (`time_reference_mode='per_station_picks'`, `require_station_pick=False`).
2. Feed the resulting `mf_templates/` directory into `MatchedFilterView` (`CTRL+M`) and `MatchedFilterDetectorNode` (`TimeWindowLooper`).

### Workflow C — Harris (2006) SVD Subspace Detection for Evolving / Mixed-Mechanism Swarms
1. Point `template_source_dir` at `psysmon_redpy` aligned streams (`famNNNNN_aligned.pkl`/`.mseed`) or directly at a REDPy `*.h5` file.
2. Set `detection_mode='subspace'`, `subspace_aggregation='per_channel'` (for partial station outages) or `'joint_network'` (for exact EQcorrscan `multiplex=True` parity), `subspace_energy_threshold=0.90`, `subspace_max_dim=5`.

---

## 5. Operational Troubleshooting Checklist

- **Warning: `TimeWindowLooper has 'chunked=True'`** → Open `TimeWindowLooper` preferences and uncheck `chunked` so all network channels arrive together in each window.
- **Warning: `large DC offset while templates were filtered ... and pre_filter_mode='none'`** → Either add a `ProcessingStack` demean + bandpass upstream of `MatchedFilterDetectorNode`, or switch `pre_filter_mode='template_band'`.
- **Array beams (`ArrayStackingNode`) not matching template** → Enable `ignore_network_location=True`; replicated beams (`A, B, C`) are automatically deduplicated so the virtual station is counted exactly once.
- **Refusal to overwrite existing SQL `EventCatalog`** → Safety guard prevents overwriting non-matchfilter catalogs (`author_uri != 'matchfilter'`). Specify a dedicated `mf_<run>` name or switch to `append_new`.
- **EQcorrscan benchmark differences on mixed sampling rates** → EQcorrscan requires uniform sample rates; `mf_eqcorrscan.py` automatically resamples its working copy to `min(sr)` and logs a notice.
