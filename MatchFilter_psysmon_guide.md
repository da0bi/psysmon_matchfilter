# Matched-Filter & Subspace Detection in pSysmon: Architecture, Node Reference & Best Practice Guide (`v0.2.0`)

The **`psysmon_matchfilter`** package integrates **Multi-Core Time-Tiled Vectorized FFT Matched-Filter Detection (MFD)** and **Harris (2006) rank-$k$ SVD Subspace Detection** into the **pSysmon** seismological processing and monitoring framework, with optional live **EQcorrscan** (PR #615 / v0.5.2) parity benchmarking, physical amplitude & transient gating (Strategies A & B), and opt-in burst/swarm episode clustering.

> **Companion Operational & Scientific Guides:**
> - **End-to-End `psysmon_redpy` → `psysmon_matchfilter` Cookbook**: [`docs/redpy_to_matchfilter_workflow.md`](docs/redpy_to_matchfilter_workflow.md) — exact node-by-node, tab-by-tab GUI parameter reference wiring `REDPy STA/LTA`, `REDPy Detector`, `REDPy Outputs & Reports`, `REDPy Family Stacker`, `MatchedFilterView`, and `matched filter detector`.
> - **Small-Amplitude, Short-Duration Stick-Slip Burst Guide**: [`docs/detect_stick_slip_bursts.md`](docs/detect_stick_slip_bursts.md) — time-bandwidth product ($2 C B T$), template cropping, `MAD` self-contamination, counts vs. `m/s`, amplitude Strategies A–D, cheat sheets, and $CV_{\text{IET}}$ episode diagnostics.

---

## 1. Package Architecture & External Implementation

To keep upstream **`psysmon`**, **`REDPy`**, **`psysmon_redpy`**, **`psysmon_seismic`**, and **`mfp_beamforming`** 100% untouched, `psysmon_matchfilter` is implemented as a standalone **External pSysmon Package** located at:

- **External Package Root**: [`/home/db/Software/psysmon/psysmon_matchfilter/`](file:///home/db/Software/psysmon/psysmon_matchfilter/)
- **Auto-Discovery**: Loaded automatically via `ext_pkg_dir = "/home/db/Software/psysmon"` in `~/.config/psysmon/psysmon.cfg`, alongside `psysmon_redpy` and `psysmon_seismic`.
- **Collision-Proof Naming**: All 10 modules use the `mf_*` / `plugins_mf_*` prefix (`__init__.py`, `mf_utils.py`, `mf_templates.py`, `mf_core.py`, `mf_subspace.py`, `mf_eqcorrscan.py`, `mf_plots.py`, `mf_template_builder.py`, `mf_detector.py`, `plugins_mf_view.py`), each thoroughly documented with reproducible equations, units, threading/RAM notes, and step-by-step inline rationale.
- **Strict Import Isolation**: Zero top-level imports of `eqcorrscan`, `redpy`, or `matplotlib.pyplot`. REDPy HDF5 databases (`*.h5`) are read directly via **read-only PyTables** (`tables.open_file(..., mode='r')`), keeping `TraceDisplay`'s wxPython `WXAgg` backend 100% safe.
- **Multi-Core Time-Tiled Engine & Bounded RAM (`v0.2.0`)**: Channel-outer micro-batching (`<= 350 MB` working accumulator budget), disjoint L2/L3-cache time tiles (`~130k` smp/tile) dispatched across a user-configurable `ThreadPoolExecutor` (`n_workers`, `0 = auto -> min(4, cpu_count)`), `4.29x` faster in-place `partition` MAD, tile-local DC-shifted `float64` sliding variances (`1e-18` / `1e-36` nanometric `m/s` safe), and $O(N \log N)$ time-bucket deduplication.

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
  • event_start & per_station_picks  • Live network+ch CC/z • Time-tiled FFT (n_workers)
  • SQLAlchemy 1.4 pick loader       • 3-artist vlines HUD  • Harris SVD subspace
  • 3C HHZ -> HHE/HHN inheritance    • O(1) MeasurePoint(M) • Strategy A/B amp limits
  • Sub-second post_sec >= 0.10 s    • Strategy A/B & JSON  • Opt-in burst episodes + SQL
```

---

## 2. Supported Template Sources (`mf_templates.py`)

Both `MatchedFilterDetectorNode` and `MatchedFilterView` natively ingest **5 template formats**:

| Format | Expected Files | MFD | SVD Subspace ($k>1$) | Physical `ref_amp` & `known_event_times` |
|---|---|---|---|---|
| **1. Builder Archive** (`mf_builder`) | `mf_templates_index.csv` + `tpl_*.mseed` + `.npz` | Yes | Rank-1 fallback | Exact `ref_amp_by_ch` & `event_start_utc` from `.npz` |
| **2. `psysmon_redpy` Family Stacks** (`redpy_stack`) | `famNNNNN_stack.mseed` + `.npz` (+ auto-harvested sibling `_meta.csv` & aligned streams) | Yes | Auto-enabled if sibling `_aligned.*` exists | Exact physical `ref_amp` across all `normalize_mode`s (`window_amp`, `none`, `rms`, `peak`) |
| **3. `psysmon_redpy` Aligned Streams** (`redpy_aligned`) | `famNNNNN_aligned.pkl`/`.mseed` or split `famNNNNN_<SCNL>_aligned.*` | Yes | Full rank-$k$ SVD | Extracted from `tr.stats.redpy` or `_meta.csv` (always kept physical even if `use_1bit=True`) |
| **4. Direct REDPy HDF5** (`redpy_h5`) | `<groupname>.h5` or REDPy run dir (read-only PyTables, zero `redpy` import) | Yes | Full rank-$k$ SVD | Exact `windowAmp` & `startTime + windowStart/sr` |
| **5. Generic ObsPy Streams** (`generic_stream`) | Single or folder of `.mseed`, `.sac`, `.pkl` | Yes | Rank-1 fallback | Peak amplitude from trace; moveout from relative `starttime` |

> **Cropping Integrity (`v0.2.0`)**: Applying `crop_pre_sec` / `crop_post_sec` rescales `TemplateChannel.ref_amp` proportionally by `seg_peak / orig_peak` so cropped templates retain accurate physical `rel_amp_ratio`, `delta_ml`, and Strategy B `'rel_template'` limits.

---

## 3. Node & Plugin Reference

### 3.1 `MatchedFilterTemplateBuilderNode` (`EventLooper` Child — `mf_template_builder.py`)

Builds lossless `FLOAT64` MiniSEED + sibling `.npz` moveout-aware templates from any pSysmon SQL `EventCatalog` (and optional SQL `pick` table).

- **Timing & Picks Tab**:
  - `time_reference_mode`: `'event_start'` (all channels cut around `event.start_time`, moveout = `0`) or `'per_station_picks'` (queries SQL `pick` table directly, matching both `pick.ev_id == event.db_id` and manual `TraceDisplay` picks with `ev_id IS NULL` within `[event.start - tol, event.end + tol]`; inherits `HHZ` picks across 3C `HHE`/`HHN` at the `(net, sta, loc)` sensor level).
  - `pick_label_filter` (default `'P'`), `require_station_pick` (default `False`), `pick_time_tol_sec` (`2.0 s`), `pre_sec` (`2.0 s`, `0.10 s` step), `post_sec` (`8.0 s`, down to **`0.10 s`** in `0.10 s` steps for short stick-slip pulses), `edge_buffer_sec` (`5.0 s`), `max_pick_offset_sec` (`10.0 s`, automatically added to `post_stream_length` in `per_station_picks` mode), `min_chans_per_template` (`1`).
- **Filtering & Output Tab**:
  - `station_filter`, `channel_filter`, `pre_filter_mode` (`'none'` default trusting `ProcessingStack`, or `'manual'`), `fmin`, `fmax`, `target_samprate` (`0 = keep native`), `template_prefix` (`'tpl'`), `output_dir` (blank → `<event_looper_dir>/mf_templates/`), `export_result_bag`.

### 3.2 `MatchedFilterView` (`TraceDisplay` Plugin — `plugins_mf_view.py`)

Interactive visual parameter tuning directly inside `TraceDisplay`:
- **Shortcuts**: **`CTRL+M`** toggles the matched-filter view strip; **`ALT+M`** toggles the scrollable preferences dock.
- **Templates Group**: `template_source_path` + **`Browse File...`** and **`Browse Folder...`**, `family_filter`, `selected_template`, `crop_pre_sec` / `crop_post_sec` (`0.10 s` step), `ignore_network_location`.
- **Detection & Threshold Group**: `detection_mode` (`'mfd'` / `'subspace'`), `threshold_mode` (`'mad_and_floor'` / `'mad'` / `'fixed'`), `mad_multiplier`, `min_score_floor`, `min_chans_active`, `trig_int_sec` (down to **`0.05 s`**), `known_event_tol_sec`, `use_1bit`.
- **Amplitude & Transient Limits Group (`v0.2.0`)**: `max_peak_amp`, `min_peak_amp` (`TextEditPrefItem` accepting raw counts like `800` or scientific `m/s` like `5e-6`), `max_rel_amp_ratio`, `amp_gate_stat` (`'median'` default or `'max'`), `pre_amp_mask_mode` (`'off'` / `'abs_amp'` / `'rel_template'`), `pre_amp_mask_limit`, `pre_amp_mask_pad_sec`.
- **Subspace, Pre-Filter & Workers Group**: `subspace_aggregation`, `subspace_energy_threshold`, `subspace_max_dim`, `pre_filter_mode`, `fmin`, `fmax`, **`n_workers`** (`0 = auto -> min(4, CPUs)`, accelerates long 2–24 h windows while auto-bypassing on short `< 43 min` zooms).
- **Display & Actions Group**:
  - `display_mode`: **`'network_and_channel'`** (default), `'network_only'`, or `'channel_only'`.
  - `show_all_template_markers`: Unchecked (default) scans only `selected_template`; checked overlays markers from all loaded templates.
  - **Vectorized 3-Artist `vlines` Rendering & `amp-rej` HUD**: Renders 2,000+ dense detections in `< 20 ms` and displays rejected oversized-event counts directly in the HUD.
  - **`Compute / Refresh`** and **`Export Preset JSON...`** (exports all detection, Strategy A/B, subspace, and `n_workers` settings directly into `MatchedFilterDetectorNode`).
- **Native $O(1)$ `MeasurePoint` (`M`) Readout**: Press `M` and click anywhere in a matched-filter pane to inspect exact ISO UTC timestamp, network score, and per-channel score in `~1 us`.

### 3.3 `MatchedFilterDetectorNode` (`TimeWindowLooper` Child — `mf_detector.py`)

Continuous multi-window detector with bounded RAM, multi-core acceleration, physical amplitude gating, optional episode clustering, and full pSysmon catalog/result integration:
- **Tab 1 — `Templates`**: `template_source_dir` + `template_source_file`, `preset_file`, `family_filter`, `station_filter`, `channel_filter`, `crop_pre_sec` / `crop_post_sec` (`0.10 s` step), `ignore_network_location`, `pre_filter_mode` (`'none'` / `'template_band'` / `'manual'`), `fmin`, `fmax`.
- **Tab 2 — `Detection & Threshold`**:
  - *Detection Method & Thresholding*: `detection_mode`, `threshold_mode`, `mad_multiplier` (`8.0`), `min_score_floor` (`0.35`), `min_chans_active` (`2`), `trig_int_sec` (`5.0 s`, min **`0.05 s`**, `0.10 s` step), `known_event_tol_sec` (`2.0 s`), `use_1bit` (`False`).
  - *Amplitude & Transient Limits (Optional)*: `max_peak_amp`, `min_peak_amp`, `max_rel_amp_ratio`, `amp_gate_stat` (`'median'` default / `'max'`), `pre_amp_mask_mode` (`'off'` / `'abs_amp'` / `'rel_template'`), `pre_amp_mask_limit`, `pre_amp_mask_pad_sec` (`0.5 s`).
- **Tab 3 — `Subspace SVD`**: `subspace_aggregation` (`'per_channel'` default outage- & mask-resilient, or `'joint_network'` exact Harris 2006 / EQcorrscan `multiplex=True` parity with $k \times k$ `lstsq` partial-outage projection), `subspace_energy_threshold` (`0.90`), `subspace_max_dim` (`5`).
- **Tab 4 — `Backend & Output`**:
  - *Compute Backend*: `backend` (`'scipy_fft'` default or `'eqcorrscan'` lazy-imported benchmark adapter), **`n_workers`** (`0 = auto -> min(4, CPUs)`, or `1..64`, controls all 3 compute engines including EQcorrscan `cores`), `fft_len` (`8192`), `eqcorrscan_subspace_chunk_sec` (`3600.0 s`).
  - *Outputs, Plots & SQL EventCatalog*: `output_dir`, `generate_plots`, `top_k_plot_snippets` (`6`, captured directly in `float32` without re-filtering), `export_result_bag`, `export_psysmon_event_catalog`, `psysmon_output_catalog_name`, `psysmon_export_mode`, `catalog_dedup_mode` (`'best_template'` / `'per_template'`), `catalog_new_only`.
  - *Episode / Burst Clustering (Optional)*: `export_burst_episodes` (**`False` default** — opt-in!), `episode_grouping` (`'per_template'` / `'network_all'`), `episode_max_gap_sec` (`120.0 s`), `episode_min_events` (`5`). When enabled, writes `mf_burst_episodes.csv` (`cv_iet`, `mad_iet_sec`, `iet_trend_ratio`, `amp_trend_ratio`), stamps `episode_id` onto `mf_detections.csv`, shades episode spans on `mf_timeline.png`, publishes `mf_burst_episodes` to `ResultBag`, and adds **`ep_0001`** tags to exported SQL `EventCatalog` events.

---

## 4. Outputs Summary (`<output_dir>/`)

| Artifact | Always Written? | Key Contents |
|---|---|---|
| `mf_detections.csv` | Yes | One row per template detection: `detection_time_utc`, `template_id`, `score`, `threshold_used`, `n_chans_active`, raw `median_peak_amp` & `max_peak_amp`, unbiased Fourier-aligned `coh_peak_amp`, `rel_amp_ratio`, `delta_ml`, `amp_ratio_spread`, `is_known_event`, `is_best_template`, `episode_id`, `per_channel_scores` |
| `mf_template_summary.csv` | Yes | Per-template totals: `n_total_detections`, `n_new_detections`, `n_known_detections`, `n_amp_rejected`, `median_score`, `max_score`, `subspace_dim`, `n_chans` |
| `mf_burst_episodes.csv` | When `export_burst_episodes=True` | Per-episode burst/swarm statistics: `episode_id` (`ep_0001`), `start_time_utc`, `end_time_utc`, `duration_sec`, `n_events`, `event_rate_per_min`, `median_iet_sec`, `mad_iet_sec`, `cv_iet`, `iet_trend_ratio`, `amp_trend_ratio`, `median_peak_amp`, `median_score` |
| `plots/*.png` | When `generate_plots=True` | `mf_timeline.png` (with episode shading when enabled), `mf_score_hist.png`, `mf_templates_summary.png`, `mf_top_detections_<tpl>.png` (physical-waveform overlay + `amp=` annotation) |
| pSysmon `ResultBag` | When `export_result_bag=True` | `mf_detections`, `mf_summary`, and (when enabled) `mf_burst_episodes` CSV tables |
| pSysmon SQL `EventCatalog` | When `export_psysmon_event_catalog=True` | Events tagged with `fam_00001` (and `ep_0001` when episodes are enabled), enforcing `end_time >= start_time + 1.01 s` for direct `EventLooper -> RedpyFamilyStackNode` round-trips |

---

## 5. Recommended End-to-End Workflows

- **Workflow A (`REDPy → Matched Filter → RedpyFamilyStackNode` Round-Trip)**: See the complete 6-stage parameter cookbook in [`docs/redpy_to_matchfilter_workflow.md`](docs/redpy_to_matchfilter_workflow.md).
- **Workflow B (Small-Amplitude, Short-Duration Stick-Slip Bursts)**: See the dedicated physics & parameter-tuning guide in [`docs/detect_stick_slip_bursts.md`](docs/detect_stick_slip_bursts.md).
- **Workflow C (Picked Catalog Templates → Continuous Scan)**: Run `EventLooper` → `MatchedFilterTemplateBuilderNode` (`time_reference_mode='per_station_picks'`, `require_station_pick=False`), tune in `MatchedFilterView` (`CTRL+M`), and scan in `TimeWindowLooper` → `MatchedFilterDetectorNode`.
- **Workflow D (Harris 2006 SVD Subspace Detection)**: Point `template_source_dir` at `psysmon_redpy` aligned streams (`famNNNNN_aligned.pkl`) or a REDPy `*.h5` file; set `detection_mode='subspace'`, `subspace_aggregation='per_channel'` (or `'joint_network'` for exact EQcorrscan `multiplex=True` parity), `subspace_energy_threshold=0.90`, `subspace_max_dim=5` (use `2–3` for short stick-slip templates).

---

## 6. Operational Troubleshooting Checklist

- **Warning: `TimeWindowLooper has 'chunked=True'`** → Open `TimeWindowLooper` preferences and uncheck `chunked` so all network channels arrive together in each window.
- **Warning: `large DC offset while templates were filtered ... and pre_filter_mode='none'`** → Either add a `ProcessingStack` demean + bandpass upstream of `MatchedFilterDetectorNode`, or switch `pre_filter_mode='template_band'`.
- **Warning: `Stream vs template amplitude scale mismatch (> 1e5x)`** → Your templates and continuous stream have mismatched physical units (e.g., raw counts vs. restituted `m/s`). Align `Convert to Units` across template creation and continuous detection.
- **Warning: `Strategy B masked > 50% of channel`** → Your `pre_amp_mask_limit` is too tight (possibly set in wrong units or below ambient noise/burst amplitude). Raise `pre_amp_mask_limit` or disable Strategy B (`pre_amp_mask_mode='off'`) and rely on Strategy A (`max_peak_amp`).
- **Array beams (`ArrayStackingNode`) not matching template** → Enable `ignore_network_location=True`; replicated beams (`A, B, C`) are automatically deduplicated so the virtual station is counted exactly once.
- **Refusal to overwrite existing SQL `EventCatalog`** → Safety guard prevents overwriting non-matchfilter catalogs (`author_uri != 'matchfilter'`). Specify a dedicated `mf_<run>` name or switch to `append_new`.
- **EQcorrscan benchmark differences on mixed sampling rates** → EQcorrscan requires uniform sample rates; `mf_eqcorrscan.py` automatically resamples its working copy to `min(sr)` and logs a notice.
