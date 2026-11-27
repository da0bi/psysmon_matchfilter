# Implementation Plan (Rev. 2 — Confirmed): `psysmon_matchfilter` v0.1.0 — Matched-Filter & Subspace Detection Package for pSysmon

> **Status**: All 4 design decisions confirmed by user (`MatchedFilterTemplateBuilderNode` included, `EQcorrscan` pinned to upstream PR #615 `d6565f80` in `uv.lock`, downstream `EventLooper`/`TraceDisplay` workflow without inline snippet export, `Ctrl+M`/`Alt+M` shortcuts). Ready for implementation inside the dedicated **`psysmon_matchfilter`** project (`/home/db/Software/psysmon/psysmon_matchfilter/`).

## Goal Description

Create **`psysmon_matchfilter`**, a standalone, non-invasive external **pSysmon** package at [`/home/db/Software/psysmon/psysmon_matchfilter/`](file:///home/db/Software/psysmon/psysmon_matchfilter/) (auto-discovered alongside `psysmon_redpy`, `psysmon_seismic`, and `mfp_beamforming` via `ext_pkg_dir = "/home/db/Software/psysmon"`), designed to take characteristic repeating-earthquake waveforms, aligned family gathers (from `psysmon_redpy` v0.2.0), or individual templates cut from **any classic pSysmon SQL `EventCatalog`**, and scan continuous pSysmon waveform archives to recover **small-magnitude, low-SNR, emergent, or overlapping events missed by STA/LTA triggering**.

### Locked-In v0.1.0 Scope & User Decisions
1. **Zero-Dependency High-Speed Core (`scipy_fft` default)**: Multi-template batched overlap-save FFT cross-correlation (`scipy.fft.rfft`/`irfft` with `workers=N`, `fft_len=8192`) + `float64` prefix-sum variance normalization (~49 ms/template-channel-day on 16 CPU threads).
2. **Both Detection Paradigms**:
   - **Single-Template & Stacked-Template Matched Filtering (MFD)** from `famNNNNN_stack.mseed`/`.npz`, `MatchedFilterTemplateBuilderNode` outputs, REDPy `<groupname>.h5`, or any standalone MiniSEED file/directory.
   - **Empirical SVD Subspace Detection** (Harris 2006) from `famNNNNN_aligned_events.mseed`/`.pkl` or REDPy `<groupname>.h5` (auto-rank by energy fraction or explicit rank $k$, using the exact same batched FFT loop).
3. **`MatchedFilterTemplateBuilderNode` Included (`EventLooper` Child Node)**: Lightweight node for cutting moveout-aware or event-start templates from **any classic / historical pSysmon SQL `EventCatalog`** (zero REDPy dependency), writing `.mseed` + sibling `.npz` metadata directly readable by both `MatchedFilterDetectorNode` and `MatchedFilterView`.
4. **Live `EQcorrscan` Benchmark Backend (`eqcorrscan_fftw` / `eqcorrscan_time`)**: Installed cleanly into `/home/db/Software/psysmon/.venv` via `/home/db/Software/psysmon/pyproject.toml` + `uv.lock` (using your installed `libfftw3-dev`), kept **strictly lazy-imported** inside `mf_eqcorrscan.py` (zero startup or GUI overhead; zero `NonLinLoc` needed), and validated with **live head-to-head numerical parity tests** against `scipy_fft`.
5. **Live `TraceDisplay` Tuning Plugin (`MatchedFilterView`)**: Interactive `ViewPlugin` (zero `eqcorrscan`/`redpy` imports, `WXAgg`-safe, confirmed shortcuts **`Ctrl+M`** toggle view / **`Alt+M`** toggle preferences dock) plotting per-channel & network-mean $\overline{\text{CC}}(t)$ (or subspace $z(t)$), live MAD & CC-floor threshold lines, known-vs-new detection markers, and JSON preset export.
6. **Clean Downstream Output Strategy (No Inline Snippet Dump)**: Publishes `ResultBag` CSVs (`mf_detections`, `mf_summary`), headless OO summary plots (`.png`), and a dedicated pSysmon SQL `EventCatalog` (`mf_<run>`, `author_uri='matchfilter'`, tags `['mf', 'fam_00001', 'new'|'known']`), relying on `TraceDisplay` (`show events`) and downstream `EventLooper` (e.g. `RedpyFamilyStackNode`) to browse, curate, or extract raw broadband 3C waveforms on demand.
7. **Complete Documentation & Clean Boundaries**: Local Git repo on `main` with [`psysmon_matchfilter_guide.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/psysmon_matchfilter_guide.md), [`CHANGELOG.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/CHANGELOG.md), [`HANDOFF.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/HANDOFF.md), and a comprehensive ~17-test automated suite. Upstream [`/home/db/Software/REDPy`](file:///home/db/Software/REDPy), [`/home/db/Software/psysmon/psysmon`](file:///home/db/Software/psysmon/psysmon), and [`/home/db/Software/psysmon/psysmon_redpy`](file:///home/db/Software/psysmon/psysmon_redpy) remain **100% untouched**.

---

## User Review Required

> [!IMPORTANT]
> **Critical `EQcorrscan` Build Finding (Already Solved in This Plan):**
> Inspecting PyPI's `eqcorrscan==0.5.2` sdist (`Sep 2025`) before installation caught two upstream packaging bugs that would break under `uv` + `setuptools 84.2.1` (Python 3.13):
> 1. `0.5.2/pyproject.toml` erroneously listed stdlib modules (`"os"`, `"sys"`, `"glob"`, `"shutil"`, `"distutils"`, `"sysconfig"`, `"pkg-resources"`) in `[build-system] requires`.
> 2. `0.5.2/setup.py` imported `pkg_resources`, which was removed in `setuptools 82+`.
>
> **Official Upstream Fix**: EQcorrscan `master` already fixed both in **PR #615** (`Remove pkg-resources`, commit [`d6565f806d64a7caedf083cbf07f3e1958b80f18`](https://github.com/eqcorrscan/EQcorrscan/commit/d6565f806d64a7caedf083cbf07f3e1958b80f18), still version `0.5.2`). Pinning `eqcorrscan` to that exact commit via `[tool.uv.sources]` in [`/home/db/Software/psysmon/pyproject.toml`](file:///home/db/Software/psysmon/pyproject.toml) compiles cleanly against your system `/usr/include/fftw3.h` without downgrading `setuptools`, `numpy`, `scipy`, `obspy`, or `matplotlib`, and stays permanently tracked in `uv.lock` (only adds `eqcorrscan` + `bottleneck`).

> [!NOTE]
> **Key Pitfalls & Bottlenecks Engineered Away in `psysmon_matchfilter`:**
> 1. **Template Onset ($t=0$) & Moveout Recovery**: MiniSEED strips custom headers. `mf_templates.py` automatically detects sibling `.npz` (from `psysmon_redpy` stacks OR `MatchedFilterTemplateBuilderNode`) and `_meta.csv` (from aligned gathers) to restore exact `pre_sec`, `moveout_sec_by_ch`, `fam_key`/`template_id`, and physical `scale_factor` (with `template_pre_sec` fallback for third-party `.mseed` files).
> 2. **Non-Destructive Template Cropping (`crop_pre_sec`, `crop_post_sec`)**: Correlate only the high-SNR P+S core (e.g. `[-0.5 s, +6.0 s]`) inside longer 20 s stacks without re-stacking.
> 3. **Passband Mismatch & Double-Filtering Guard**: Independent `filter_stream` and `filter_templates` toggles plus automatic per-channel sampling-rate harmonization (strided integer decimation or `resample_poly`).
> 4. **`TimeWindowLooper` Traps**: Explicit guard rejecting `process_chunked=True`; dynamic `pre_stream_length`/`post_stream_length` prevents midnight boundary misses at `window_overlap=0`; global `cleanup()` deduplication handles non-zero overlap safely.
> 5. **`float64` Prefix-Sum Variance & Gap Masking**: Eliminates `float32` catastrophic cancellation and bandpass filter ringing across gaps (`valid_mask` built *before* filtering, tracked via $O(N)$ `cumsum`).
> 6. **Bounded Peak RAM**: Channel-outer streaming accumulation + `template_batch_size=16` keeps peak RAM `< 600 MB` even for 50+ templates on 24-hour 100 Hz windows.
> 7. **Outage-Resilient Subspace Normalization**: Defaults to `'per_channel'` energy-normalized subspace averaged across instantaneously active non-gap channels $N_{\text{active}}(t)$, with classic `'joint_network'` (Harris 2006) available for exact EQcorrscan parity.
> 8. **Calibrated Relative Magnitude ($\Delta M$)**: Recovers physical template amplitudes from `.npz` / `_meta.csv` / `.h5`, or calibrates relative to matched `known` events when running on unit-normalized stacks.
> 9. **Instant `TraceDisplay` Tuning**: Two-level in-memory cache (templates + computed CC/subspace traces) makes threshold slider updates redraw in `< 20 ms`, paired with peak-preserving min-max decimation (>100k samples).

---

## Proposed Architecture & Module Layout

Package root: `/home/db/Software/psysmon/psysmon_matchfilter/` (collision-proof `mf_*` / `plugins_mf_*` naming for `cecSubProcess.py` `sys.path` safety; zero top-level `eqcorrscan` or `redpy` imports).

```mermaid
flowchart TD
    subgraph Inputs ["Template Sources (REDPy & Classic pSysmon)"]
        S1["psysmon_redpy Stacks<br/>(famNNNNN_stack.mseed / .npz)"]
        S2["psysmon_redpy Aligned Gathers<br/>(famNNNNN_aligned_events.mseed / .pkl)"]
        S3["REDPy Run Directory<br/>(<looper_dir>/redpy/h5/*.h5)"]
        S4["Classic pSysmon SQL EventCatalog<br/>(EventLooper -> Optional ProcessingStack)"]
        S5["Any Third-Party MiniSEED File/Dir"]
    end

    subgraph Pkg ["psysmon_matchfilter (7 Collision-Proof Modules)"]
        S4 --> Bld["mf_template_builder.py<br/>MatchedFilterTemplateBuilderNode<br/>(EventLooper Child, 2 Tabs)<br/>• event_start OR per_station_picks moveout<br/>• Exports FLOAT64 .mseed + sibling .npz + index CSV"]
        Bld --> Load
        S1 & S2 & S3 & S5 --> Load["mf_templates.py<br/>• Unified TemplateSpec (rank-1 MFD or rank-k SVD)<br/>• Auto sibling .npz / _meta.csv pre_sec, moveout & scale<br/>• Non-destructive crop [crop_pre, crop_post]<br/>• SVD basis builder (explicit rank or energy%)"]
        Load --> Eng["mf_engine.py (Pure NumPy/SciPy/ObsPy)<br/>• Batched Overlap-Save FFT (scipy.fft, workers=N)<br/>• float64 Prefix-Sum Variance & Gap Masking<br/>• Channel-Outer Streaming + Dynamic Outage Norm<br/>• Single-Template MFD & Rank-k SVD Subspace<br/>• Hybrid MAD + CC-Floor + Spike QC + Sub-Sample Lag<br/>• Relative Magnitude (dM) & Known/New Tagging"]
        Load --> EQC["mf_eqcorrscan.py (Lazy Benchmark Adapter)<br/>• Zero top-level import; compiled FFTW3/OpenMP<br/>• Maps TemplateSpec -> EQcorrscan match_filter & subspace<br/>• Identical DetectionRecord schema for 1:1 parity"]
        Util["mf_utils.py<br/>• SCNL/loc normalization & rate harmonization<br/>• JSON Preset I/O (TraceDisplay <-> Detector)<br/>• ResultBag CSV & SQL EventCatalog (author_uri='matchfilter')"]

        Eng --> DetNode["mf_detector.py<br/>MatchedFilterDetectorNode<br/>(TimeWindowLooper Child, 5 Tabs)"]
        EQC -.->|"backend='eqcorrscan_*'"| DetNode
        Util --> DetNode
        Util --> Bld
        Load --> TD["plugins_mf_view.py<br/>MatchedFilterView (TraceDisplay ViewPlugin)<br/>• Shortcuts Ctrl+M / Alt+M, 2-Level Cache<br/>• Live CC(t)/z(t) + MAD/CC_min + Known/New Markers<br/>• Save Matched-Filter Preset (.json)"]
        Eng --> TD
        TD -.->|"JSON preset"| DetNode
    end

    subgraph Outputs ["pSysmon & Downstream Workflows"]
        DetNode --> RB["ResultBag CSV (mf_detections, mf_summary)"]
        DetNode --> SQL["SQL EventCatalog (mf_<run>)<br/>tags: mf, fam_NNNNN / tmpl_id, new / known"]
        DetNode --> Plots["Headless OO Summary Plots (.png)"]
        SQL --> Browse["TraceDisplay 'show events' &<br/>Downstream EventLooper (3C Re-Stack / REDPy catfill)"]
    end
```

---

## Proposed Changes

### Step 0 — `uv` Environment Update (Add `EQcorrscan` for Live Benchmarking & Parity Tests)

#### [MODIFY] [`pyproject.toml`](file:///home/db/Software/psysmon/pyproject.toml)
- Add `"eqcorrscan"` under `dependencies` and pin it in `[tool.uv.sources]` to upstream PR #615 (`v0.5.2` + `pkg_resources`/`pyproject.toml` fix):
  ```toml
  # Optional benchmark backend for psysmon_matchfilter (requires system libfftw3-dev)
  "eqcorrscan",
  ```
  ```toml
  [tool.uv.sources]
  eqcorrscan = { git = "https://github.com/eqcorrscan/EQcorrscan.git", rev = "d6565f806d64a7caedf083cbf07f3e1958b80f18" }
  ```
- Run `uv lock --directory /home/db/Software/psysmon --python /usr/bin/python3.13` and `uv sync --directory /home/db/Software/psysmon --frozen`.
- Verify `eqcorrscan` compiles `libutils.so` cleanly against `/usr/include/fftw3.h`, imports without downgrading any existing packages (`numpy 2.4.2`, `scipy 1.18.1`, `obspy 1.5.1`, `matplotlib 3.10.9`, `pandas 2.3.3`, `sqlalchemy 1.4.54`, `wxpython 4.2.4`), and keeps all 44 existing tests (`psysmon_redpy` + `psysmon_seismic`) 100% green.

---

### Step 1 — Package Root & Utilities

#### [NEW] [`__init__.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/__init__.py)
- Package metadata: `name = "Matched Filter Detection"`, `version = "0.1.0"`, `docEntryPoint = "psysmon_matchfilter_guide.md"`.
- Registers `collection_node_modules = ['mf_detector', 'mf_template_builder']` and `plugin_modules = ['plugins_mf_view']`.
- Locale safeguard (`LC_ALL`/`LANG`), zero top-level imports of `eqcorrscan` or `redpy`.

#### [NEW] [`mf_utils.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_utils.py)
- `normalize_location()`, `match_station_channel()`, `parse_family_list()`, `sanitize_template_id()` (100% standalone — zero import of `psysmon_redpy`).
- **JSON Preset I/O** (`save_mf_preset`, `load_mf_preset`, `MF_PRESET_KEYS`) bridging `MatchedFilterView` (`TraceDisplay`) &harr; `MatchedFilterDetectorNode`.
- **ResultBag Publishing** (`publish_mf_results`): writes `mf_detections` (full detection CSV: `detection_time_utc`, `template_id`, `fam_num`, `status` [`new`/`known`], `score`, `score_type`, `mad_ratio`, `mean_cc`, `n_chans`, `amp_ratio`, `delta_mag`, `sub_sample_lag_s`, `backend`, `window_start_utc`) and `mf_summary` (per-template summary counts & score/$\Delta M$ statistics).
- **Dedicated SQL `EventCatalog` Export** (`export_mf_to_psysmon_catalog`):
  - Reuses pSysmon's `event_catalog` / `event` SQL tables with `bulk_insert=True`, `author_uri = 'matchfilter'`, strict overwrite guard (refuses to overwrite manual, REDPy, or SeisMIC catalogs in `replace_catalog` mode), `duration >= 1.01 s`, tags `['mf', '<template_id>', 'new'|'known']` (using zero-padded `fam_00001` for REDPy families), and rich `description` (`MF fam 1 [NEW] (CC=0.74, 14.2xMAD, dM=-0.62, ch=6)`).
  - Also implements `load_known_event_times_from_sql(project, catalog_name)` and `load_event_picks_from_sql(project, pick_catalog_name, event_id)` (for `MatchedFilterTemplateBuilderNode`'s moveout-aware `per_station_picks` mode).
- `show_node_preferences()` clean `ListbookPrefDialog` helper.

---

### Step 2 — Unified Template Loader, Pure-SciPy Engine & Lazy `EQcorrscan` Adapter

#### [NEW] [`mf_templates.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_templates.py)
- Lightweight, pickle/JSON-friendly `TemplateSpec` dataclass: `template_id`, `fam_num` (`-1` for non-REDPy templates), `mode` (`'single'` | `'subspace'`), `channels`, `sr_by_ch`, `pre_sec`, `post_sec`, `moveout_sec_by_ch`, `waveforms_by_ch` (`(rank, L_ch)`), `singular_values_by_ch`, `energy_explained_by_ch`, `ref_amp_by_ch`, `known_event_times_utc`.
- Unified loader `load_template_bank(source_path, source_type='auto', ...)` supporting all 5 inputs seamlessly:
  1. `psysmon_redpy` stacks (`famNNNNN_stack.mseed` + auto sibling `.npz`)
  2. `psysmon_redpy` aligned gathers (`famNNNNN_aligned_events.mseed` + `_meta.csv` / `.pkl` &rarr; SVD subspace)
  3. `MatchedFilterTemplateBuilderNode` outputs (`*.mseed` + auto sibling `.npz` preserving `pre_sec`, `moveout_sec_by_ch`, `scale_factor`, `event_time_utc`)
  4. Direct REDPy run/HDF5 (`<groupname>.h5` via lazy `redpy` import inside `redpy`-safe cleanup context)
  5. Any third-party MiniSEED file or directory (using `template_pre_sec` fallback).
- `build_subspace_basis()`: truncated SVD per channel (`'per_channel'`, default) or multiplexed (`'joint_network'`, Harris 2006 / EQcorrscan parity), auto-rank by `subspace_energy` capped by `max_subspace_rank`.
- Non-destructive window cropping `[crop_pre_sec, crop_post_sec]` relative to $t = 0$ and per-channel moveout computation.

#### [NEW] [`mf_engine.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_engine.py)
- Pure NumPy / SciPy / ObsPy matched-filter & SVD subspace engine (zero `eqcorrscan`, zero `redpy`, zero `matplotlib.pyplot`):
  - `prepare_continuous_channel()`: pre-filter gap mask (`valid_mask`) on split traces, optional segment detrend + zero-phase bandpass, post-filter gap re-zeroing, rate harmonization (fast strided decimation or `resample_poly`).
  - `overlap_save_ncc_batch()`: `fft_len = max(8192, next_fast_len(2 * L))`, `scipy.fft.rfft`/`irfft(..., workers=fft_workers)` reusing continuous block FFT across all templates/basis vectors, `float64` prefix-sum sliding mean/variance with variance floor, $O(N)$ `cumsum` gap-touch mask (`max_gap_fraction`), clamped to `[-1, 1]`.
  - `scan_window_scipy_fft()`: channel-outer streaming over `template_batch_size` batches, moveout shift alignment, dynamic active-channel normalization $N_{\text{active}}(t)$ with `min_chans` guard, hybrid `mad_and_floor` / `mad_only` / `absolute` thresholding, `find_peaks(..., distance=trig_int)`, parabolic sub-sample lag refinement, optional kurtosis spike veto, calibrated relative magnitude ($\Delta M$), cross-family deduplication, and `known` vs. `new` classification.
  - `plot_detection_summary()`: headless OO `Figure` + `FigureCanvasAgg` summary figure (cumulative detections `known` vs. `new`, score/MAD histogram, $\Delta M$ timeline).

#### [NEW] [`mf_eqcorrscan.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_eqcorrscan.py)
- Strictly lazy-imported benchmark & cross-validation adapter:
  - `is_eqcorrscan_available()` via `importlib.util.find_spec('eqcorrscan')` (zero import cost).
  - `scan_window_eqcorrscan(stream, template_bank, process_limits, params)`:
    - Suppresses SciPy `scipy.fftpack.helper` deprecation warning during lazy import.
    - Wraps `eqcorrscan.core.match_filter.matched_filter.match_filter` (`xcorr_func='fftw'` or `'time_domain'`, `spike_test=False`, `copy_data=True`, uniform sample rate) for single-template MFD and `eqcorrscan.core.subspace.Detector` for SVD subspace detection.
    - Maps EQcorrscan `detect_time` + template `pre_sec` back to exact event onset ($t = 0$), enforces `[t_win_start, t_win_end)` window ownership, enriches with per-channel CCs, sub-sample lag, $\Delta M$, and `known`/`new` status, returning the identical `DetectionRecord` list as `mf_engine.py`.

---

### Step 3 — pSysmon Collection Nodes & `TraceDisplay` Plugin

#### [NEW] [`mf_template_builder.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_template_builder.py)
- **`MatchedFilterTemplateBuilderNode(LooperCollectionChildNode)`** (runs under **`EventLooper`**, optionally downstream of `ProcessingStackLooperChild`):
  - `name = 'Matched Filter Template Builder'`, `mode = 'looper child'`, `category = 'Matched Filtering'`, `tags = ['matchfilter', 'template', 'event looper', 'catalog']`.
  - Dynamic `pre_stream_length` & `post_stream_length` (accounts for `pre_event_sec`, `post_event_sec`, `edge_buffer_sec`, and `max_moveout_sec` when `cut_mode == 'per_station_picks'`).
  - Explicit `event is None` abort guard (warns clearly if accidentally placed in `TimeWindowLooper`).
  - **2 Streamlined Preference Tabs**:
    1. **`Selection & Window`**: `station_filter`, `channel_filter`, `cut_mode` (`event_start` [default] / `per_station_picks`), `pick_catalog_name` (optional SQL `pick_catalog`; falls back to `event.detections` then `event.start_time`), `pick_label_filter` (e.g. `P` or blank = earliest pick per station), `pre_event_sec` (`1.0 s`), `post_event_sec` (`8.0 s`), `edge_buffer_sec` (`5.0 s`), `max_moveout_sec` (`10.0 s`), `min_chans` (`1`), `min_snr` (`0.0` = disabled; optional RMS post/pre SNR QC), `max_templates` (`0` = unlimited).
    2. **`Preprocessing & Output`**: `apply_bandpass` (`False` when upstream `ProcessingStack` already filters), `fmin` (`1.0 Hz`), `fmax` (`10.0 Hz`), `taper_fraction` (`0.02`), `normalize_traces` (`False` — preserves physical amplitudes for $\Delta M$), `template_prefix` (`tmpl`), `output_dir` (blank = `<looper_dir>/mf_templates/`), `export_result_bag` (`True`).
  - Writes per-event lossless `FLOAT64` MiniSEED (`<prefix>_evt<id>_<YYYYMMDDTHHMMSS>.mseed`) + sibling `.npz` metadata (`pre_sec`, `post_sec`, `moveout_sec_by_ch`, `scale_factor_by_ch`, `event_time_utc`, `event_id`, `tags`, `description`) + master `mf_templates_index.csv` (published to `ResultBag`).
  - *(Note: For stacking/aligning groups of events from a classic catalog into a single mean stack or subspace gather, `psysmon_redpy`'s `RedpyFamilyStackNode` already handles ungrouped non-REDPy catalogs as `all_events` — zero duplicated alignment logic.)*

#### [NEW] [`mf_detector.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/mf_detector.py)
- **`MatchedFilterDetectorNode(LooperCollectionChildNode)`** (runs under **`TimeWindowLooper`**, optionally downstream of `ProcessingStackLooperChild` / `ArrayStackingNode`):
  - `name = 'Matched Filter Detector'`, `mode = 'looper child'`, `category = 'Matched Filtering'`.
  - Dynamic `pre_stream_length` & `post_stream_length` sized from template window + max moveout + `filter_edge_sec` (zero midnight misses at `window_overlap = 0`).
  - **5 Clean Preference Tabs**:
    1. **`Templates`**: `template_source_path`, `source_type` (`auto` / `stack_files` / `aligned_gathers` / `redpy_h5` / `mseed_files`), `family_filter` (`all` or `0,2,5-8`), `station_filter`, `channel_filter`, `preset_file`, `template_pre_sec`, `crop_pre_sec` / `crop_post_sec` (`-1.0` = no crop), `ignore_network_location`.
    2. **`Detection & Subspace`**: `detection_mode` (`auto` / `single_template` / `subspace`), `subspace_rank` (`0` = auto), `subspace_energy` (`0.85`), `max_subspace_rank` (`3`), `subspace_norm` (`per_channel` / `joint_network`), `threshold_mode` (`mad_and_floor` / `mad_only` / `absolute`), `mad_multiplier` (`9.0`), `min_score_floor` (`0.35`), `trig_int_sec` (`5.0`), `min_chans` (`1`), `dedup_across_families` (`True`), `require_positive_cc` (`True`).
    3. **`Preprocessing & QC`**: `filter_stream` (`False`), `filter_templates` (`False`), `fmin` (`1.0 Hz`), `fmax` (`10.0 Hz`), `filter_corners` (`2`), `filter_edge_sec` (`10.0 s`), `max_gap_fraction` (`0.05`), `enable_spike_veto` (`False`), `max_kurtosis` (`80.0`), `estimate_rel_mag` (`True`), `mag_scale_factor` (`1.0`).
    4. **`Engine & Benchmark`**: `backend` (`scipy_fft` [default] / `eqcorrscan_fftw` / `eqcorrscan_time`), `fft_workers` (`4`), `template_batch_size` (`16`), `fft_len` (`8192`).
    5. **`Outputs & Catalog`**: `run_name` (`mf_run`), `known_catalog_name`, `known_match_tol_sec` (`2.0 s`), `export_result_bag` (`True`), `export_psysmon_event_catalog` (`True`), `output_catalog_name` (blank = `mf_<run_name>`), `catalog_export_mode` (`replace_catalog` / `append_new`), `catalog_export_filter` (`all` / `new_only`), `plot_summary` (`True`), `output_dir` (blank = `<looper_dir>/matchfilter/`).
  - Global cross-window deduplication + `ResultBag` CSV + summary PNG + SQL bulk export in `cleanup()`.

#### [NEW] [`plugins_mf_view.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/plugins_mf_view.py)
- **`MatchedFilterView(ViewPlugin)` & `MatchedFilterViewNode(ViewNode)`**:
  - `nodeClass = 'TraceDisplay'`, `name = 'Matched Filter'`, `category = 'view'`.
  - Confirmed keyboard shortcuts: **`self.accelerator_string = 'CTRL+M'`** and **`self.pref_accelerator_string = 'ALT+M'`** (lowercase `'m'`, zero conflict across core pSysmon and all external packages).
  - **4 Compact Preference Groups**: `Template`, `Threshold & QC`, `Filter Preview`, `Display & Actions` (**Recompute & Redraw**, **Save Matched-Filter Preset (.json)**).
  - 2-level in-memory cache, peak-preserving min-max decimation (>100k samples), camelCase `plotStation`, Matplotlib 3.10-safe annotation artist clearing, zero `eqcorrscan`/`redpy` imports.

---

### Step 4 — Documentation, Governance & Comprehensive Verification Suite

#### [NEW] [`psysmon_matchfilter_guide.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/psysmon_matchfilter_guide.md), [`CHANGELOG.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/CHANGELOG.md), [`HANDOFF.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/HANDOFF.md), and [`.gitignore`](file:///home/db/Software/psysmon/psysmon_matchfilter/.gitignore)
- Complete technical & user guide covering both workflows (**REDPy &rarr; Family Stack/Gather &rarr; Matched Filter** AND **Classic pSysmon `EventCatalog` &rarr; Template Builder &rarr; Matched Filter**), SVD subspace rank tuning, moveout handling, EQcorrscan benchmarking, and troubleshooting.
- Initialize clean local Git repo on branch `main` at `/home/db/Software/psysmon/psysmon_matchfilter/`.

#### [NEW] [`tests/test_integration.py`](file:///home/db/Software/psysmon/psysmon_matchfilter/tests/test_integration.py)
- Comprehensive headless suite (**17 tests**) covering:
  1. Package discovery alongside `psysmon_redpy`, `psysmon_seismic`, and `mfp_beamforming`, `cecSubProcess` `sys.path` isolation, `'eqcorrscan' not in sys.modules` & `'redpy' not in sys.modules`, Matplotlib backend untouched.
  2. Template loading across all 5 sources (`psysmon_redpy` stack `.mseed`+`.npz`, aligned gather `.mseed`+`_meta.csv`/`.pkl`, `MatchedFilterTemplateBuilderNode` `.mseed`+`.npz`, REDPy `.h5`, and plain third-party `.mseed`), verifying `pre_sec`, cropping, and moveouts.
  3. Exact numerical parity of `overlap_save_ncc_batch` (`scipy_fft`) vs. brute-force `obspy.signal.cross_correlation.correlate_template(normalize='full', demean=True)` to `< 1e-4` (including high DC-offset traces proving zero `float32` variance cancellation).
  4. Gap & partial station outage resilience (`MaskedArray` / split traces + offline channel &rarr; zero false gap triggers, dynamic $N_{\text{active}}(t)$ recovery).
  5. **Low-SNR STA/LTA-missed event recovery**: synthetic 3-station stream with 2 high-SNR events + 3 buried low-SNR events (`SNR ~ 0.8`) proving recovery and exact `'new'` vs. `'known'` tagging.
  6. **SVD Subspace detection**: family of 8 aligned events with waveform drift / S–P jitter &rarr; rank-2 SVD subspace recovers a drifted event missed by rank-1 single-template MFD.
  7. Calibrated relative magnitude ($\Delta M$) accuracy across `0.1×`, `0.5×`, `2.0×` amplitude scales for both raw and normalized-stack templates.
  8. Multi-family batch scanning, cross-family deduplication (`True` vs `False`), and heterogeneous multi-rate stations (`100 Hz` + `200 Hz`).
  9. Midnight/window-boundary event recovery via `pre_stream_length`/`post_stream_length` at `window_overlap=0`, overlap deduplication at `window_overlap=50%`, and `process_chunked` abort guard.
  10. **Live Head-to-Head `scipy_fft` vs. `eqcorrscan_fftw` MFD Parity Test**: runs both engines live on identical multi-station synthetic data and verifies identical detection timestamps (`< 0.05 s`) and matching normalized CC scores (`< 0.02`)!
  11. **Live Head-to-Head `scipy_fft` vs. `eqcorrscan` SVD Subspace Parity Test** + graceful missing-dependency error message check (via mocked absence).
  12. **`MatchedFilterTemplateBuilderNode` (`event_start` & `per_station_picks` Moveout Modes)**: cuts templates from a classic non-REDPy SQL `EventCatalog` (with staggered station picks + `min_snr` filter + `TimeWindowLooper` abort guard), then feeds the exported templates directly into `MatchedFilterDetectorNode` to recover buried moveout-shifted events!
  13. SQL `EventCatalog` bulk export (`mf_<run>`, `author_uri='matchfilter'`, overwrite guard refusing to touch `redpy` / `human_analyst`, `new_only` vs `all`, `duration >= 1.01 s`, tags) + `ResultBag` CSV + headless summary plot (0 leaked `plt` figures).
  14. `MatchedFilterView` (`TraceDisplay` plugin): `Ctrl+M` / `Alt+M` `wx.AcceleratorEntry` lowercase-`m` verification, cross-package shortcut conflict audit across ALL `TraceDisplay` plugins, 2-level cache hit check, camelCase `plotStation`, Matplotlib 3.10 `ViewNode` annotations, JSON preset round-trip.
  15. `pickle` + pSysmon `CollectionFileEncoder` / `CollectionFileDecoder_1_0_0` round-trip for both `MatchedFilterDetectorNode` and `MatchedFilterTemplateBuilderNode`.
  16. Cleanliness guard verifying `/home/db/Software/REDPy`, `/home/db/Software/psysmon/psysmon`, and `/home/db/Software/psysmon/psysmon_redpy` remain untouched.
  17. Regression confirmation: re-run existing `psysmon_redpy` (21 tests) and `psysmon_seismic` (23 tests) after installing `eqcorrscan` into `/home/db/Software/psysmon/.venv`.

---

## Verification Plan

### Automated Tests
```bash
# New psysmon_matchfilter suite (including live scipy_fft vs eqcorrscan_fftw parity tests)
PYTHONPATH=/home/db/Software/psysmon:/home/db/Software/REDPy \
  /home/db/Software/psysmon/.venv/bin/python -m unittest -v \
  psysmon_matchfilter.tests.test_integration

# Regression check on existing sibling packages after adding eqcorrscan to uv.lock
PYTHONPATH=/home/db/Software/psysmon:/home/db/Software/REDPy \
  /home/db/Software/psysmon/.venv/bin/python -m unittest -v \
  psysmon_redpy.tests.test_integration

PYTHONPATH=/home/db/Software/psysmon:/home/db/Software/SeisMIC \
  /home/db/Software/psysmon/.venv/bin/python -m unittest -v \
  psysmon_seismic.tests.test_integration
```

### Manual Verification (in live `psysmon` GUI)
1. Launch `psysmon` (`activatepsysmon && psysmon`) and verify **`Matched Filter Detection` v0.1.0** registers cleanly alongside `REDPy Repeating Earthquakes`, `SeisMIC Interferometry`, and `MFP beamforming`.
2. Open `TraceDisplay`, press **`Ctrl+m`** and **`Alt+m`** to open the `Matched Filter` view + preferences dock, load a `psysmon_redpy` family stack (or `MatchedFilterTemplateBuilderNode` template), tune `mad_multiplier`/`min_score_floor`/`subspace_rank`, and click **Save Matched-Filter Preset (.json)**.
3. Test both workflows:
   - **REDPy &rarr; Matched Filter**: `TimeWindowLooper` (`window_overlap=0`, `process_chunked=False`) &rarr; optional `ProcessingStackLooperChild` &rarr; **`Matched Filter Detector`** (both `scipy_fft` and `eqcorrscan_fftw`), then browse `mf_<run>` in `TraceDisplay` (`show events`).
   - **Classic Catalog &rarr; Template Builder &rarr; Matched Filter**: `EventLooper` on any classic pSysmon SQL `EventCatalog` &rarr; **`Matched Filter Template Builder`** &rarr; feed exported templates into **`Matched Filter Detector`**.
