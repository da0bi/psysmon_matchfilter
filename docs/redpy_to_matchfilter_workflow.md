# End-to-End pSysmon Workflow: `psysmon_redpy` → `psysmon_matchfilter` → `RedpyFamilyStackNode`

This operational cookbook documents the exact step-by-step path in **pSysmon** for discovering repeating seismic families with **`psysmon_redpy`**, turning them into high-SNR templates or SVD subspace bases, scanning continuous data with **`psysmon_matchfilter` (v0.2.0)**, and looping newly discovered detections back into **`RedpyFamilyStackNode`** for 2-pass ultra-high-SNR bootstrapping.

Every node name, tab, group, preference key, and file path below matches the live `psysmon_redpy` and `psysmon_matchfilter` implementations verbatim.

> **Looking specifically for small-amplitude, short-duration stick-slip bursts?**
> Follow the pipeline wiring here using the **"Stick-Slip Bursts"** column in each parameter table, and read the companion scientific & parameter-tuning guide: [`detect_stick_slip_bursts.md`](detect_stick_slip_bursts.md).
> For the standalone `psysmon_matchfilter` reference manual, see [`MatchFilter_psysmon_guide.md`](../MatchFilter_psysmon_guide.md).

---

## Pipeline Overview

```mermaid
flowchart LR
    S1["Stage 1: TraceDisplay\nREDPy STA/LTA (CTRL+R / ALT+R)\n-> trigger_preset.json"] --> S2["Stage 2: TimeWindowLooper\nProcessingStack -> REDPy Detector\n-> <groupname>.h5 + redpy_* SQL catalog"]
    S2 --> S3["Stage 3: Template & Gather Creation\nPath 3A: Direct .h5\nPath 3B: REDPy Outputs (Tab 6)\nPath 3C: EventLooper -> REDPy Family Stacker\nPath 3D: EventLooper -> Template Builder"]
    S3 --> S4["Stage 4: TraceDisplay\nMatchedFilterView (CTRL+M / ALT+M)\n-> mf_preset.json"]
    S4 --> S5["Stage 5: TimeWindowLooper\nProcessingStack -> matched filter detector\n-> mf_detections.csv + mf_burst_episodes.csv + mf_* SQL"]
    S5 --> S6["Stage 6: 2-Pass Bootstrapping\nEventLooper (mf_* catalog, fam_NNNNN / ep_NNNN)\n-> REDPy Family Stacker -> Pass 2 MFD / Subspace"]
```

---

## Golden Rules Before You Start (Prevent 90% of Pipeline Pitfalls)

1. **Uncheck `chunked` on every `TimeWindowLooper`**: Both `REDPy Detector` and `matched filter detector` require all network channels simultaneously in each time window. In `TimeWindowLooper` preferences, set **`chunked = False`**.
2. **Never Double-Filter**: If your `ProcessingStack` already applies `detrend` + `bandpass`, set:
   - `REDPy Detector` → Tab 2 (`Trigger & Filter`) → **`skip_redpy_filter = True`**
   - `matched filter detector` → Tab 1 (`Templates`) → **`pre_filter_mode = 'none'`**
   - `MatchedFilterView` (`ALT+M`) → **`pre_filter_mode = 'none'`**
   Conversely, if your collection has **no** `ProcessingStack`, leave `skip_redpy_filter = False` in REDPy and set `pre_filter_mode = 'template_band'` (or `'manual'`) in `psysmon_matchfilter`.
3. **Keep Physical Units Identical Across Stages**: Decide at Stage 1 whether your `ProcessingStack` outputs **raw counts** (no `Convert to Units` node) or **physical velocity in `m/s`** (`Convert to Units` / instrument restitution enabled). Use that **exact same** `ProcessingStack` in Stages 1, 2, 3, 4, 5, and 6 so template `ref_amp`, continuous stream peaks, and Strategy A/B amplitude limits share identical units.
4. **Match `samprate` to Your Passband**: Never run `fmax > 0.45 * samprate`. For high-frequency stick-slip bursts (`10–40 Hz`), keep native `100–250 Hz` (`samprate = 100.0` or `200.0`).

---

## Stage 1 — Visual Trigger & QC Tuning in `TraceDisplay` (`REDPy STA/LTA`)

Before running REDPy over weeks or months, tune STA/LTA and Junk/Teleseism QC visually on a representative 15–60 minute window containing both target events and typical background noise / big unrelated transients.

### Steps
1. Open **`TraceDisplay`** on your target stations and add your intended `ProcessingStack` (`CTRL+P`: e.g., `detrend` → `bandpass` → optional `Convert to Units`).
2. Press **`CTRL+R`** to enable the **`REDPy STA/LTA`** view strip and **`ALT+R`** to open its preferences dock.
3. Tune the parameters below until target events turn **green (`accept`)**, glitches turn **red (`junk`)**, and low-frequency teleseisms turn **purple (`teleseism`)**.
4. Click **`Export Trigger Preset JSON...`** in the dock to save e.g. `redpy_trigger_preset.json`.

### Stage 1 Parameter Table (`REDPy STA/LTA` — `ALT+R` Dock)

| Group | Parameter Key | General Repeating Earthquakes | Small Short Stick-Slip Bursts | Notes |
|---|---|---|---|---|
| **REDPy Trigger** | `trigalg` | `'classicstalta'` | `'classicstalta'` or `'recstalta'` | ObsPy STA/LTA algorithm |
| | `swin` | `0.7 s` | `0.10 – 0.30 s` | Short window; must be shorter than pulse duration |
| | `lwin` | `8.0 s` | `2.0 – 5.0 s` | Keep `<` inter-event spacing so prior bursts do not inflate LTA |
| | `trigon` | `3.0` | `2.2 – 3.0` | Lower carefully for low-SNR small bursts |
| | `trigoff` | `2.0` | `1.3 – 1.8` | Must drop below `trigoff` between successive pulses |
| | `nstac` | `3` (or `~50–70%` of stations) | `2 – 3` | Minimum coinciding stations |
| | `winlen` | `1024` (`10.24 s` @ 100 Hz) | `128 – 256` (`1.28 – 2.56 s` @ 100 Hz) | Power of 2; controls REDPy `mintrig = 0.75 * winlen / samprate` |
| **Filter Preview** | `apply_redpy_bandpass` | `False` (if using `ProcessingStack`) | `False` (if using `ProcessingStack`) | Set `True` only when `ProcessingStack` has no bandpass |
| | `samprate` | `100.0 Hz` | `100.0 – 200.0 Hz` | Must be `> 2.2 * fmax` |
| | `fmin` / `fmax` | `1.0 / 10.0 Hz` | `5.0–15.0 / 25.0–45.0 Hz` | Match your `ProcessingStack` passband |
| **Quality Control** | `show_qc_classification` | `True` | `True` | Visual green/red/purple QC check |
| | `kurtwin` | `5.0 s` | `1.0 – 2.0 s` | Keep short so sharp HF stick-slip pulses are not flagged as spikes |
| | `kurtmax` / `kurtfmax` | `80.0 / 150.0` | `150.0–300.0 / 250.0` | Relax if impulsive stick-slip pulses are marked red (`junk`) |
| | `oratiomax` | `0.20` | `0.30 – 0.50` (`1.0` disables) | Controls MAD outlier kurtosis gate |
| | `filomin`–`filomax` / `fiupmin`–`fiupmax` | `1.0–2.5` / `5.0–10.0 Hz` | Shift into your signal band | Frequency Index bands for teleseism check |
| | `telefi` / `teleok` | `-1.5` / `2` | `-1.5` / `2` | Teleseism rejection threshold |

---

## Stage 2 — Discovering Repeating Families (`REDPy Detector`)

Build a pSysmon Collection:
`TimeWindowLooper` (`chunked = False`, `window_length = 86400 s` or `3600 s`) → `ProcessingStackLooperChild` → **`REDPy Detector`** (`RedpyDetectorNode`).

### Stage 2 Parameter Table (`REDPy Detector` — All 5 Tabs)

| Tab | Parameter Key | General Repeating Earthquakes | Small Short Stick-Slip Bursts | Why It Matters |
|---|---|---|---|---|
| **Tab 1: Run** | `title` / `groupname` | e.g. `'my_site'` / `'site_run1'` | e.g. `'stick_slip'` / `'ss_run1'` | Output folder `<looper_dir>/redpy/<groupname>/` + HDF5 `<groupname>.h5` |
| | `run_mode` | `'backfill'` (fresh) or `'bothfill'` | `'backfill'` | Continuous streaming mode |
| | `trigger_preset_file` | Path to Stage 1 JSON | Path to Stage 1 JSON | Loads all Stage 1 trigger/QC values cleanly |
| | `station_order` | Blank (auto) or explicit CSV list | Explicit list of best-SNR stations | Ensures deterministic channel ordering in `.h5` |
| | `nsec` | `3600` (1 h sub-blocks) | `3600` | REDPy internal processing slice inside each looper window |
| | `minorph` / `maxorph` | `0.05` / `7.0` days | `0.05` / `1.0 – 3.0` days | Short orphan retention speeds up dense burst runs |
| | `max_famlen` | `1000` (or `0` unlimited) | `1000 – 5000` | Prevents runaway single-family correlation tables |
| | `merge_ratio` | `0.5` | `0.5` | Family merging connectivity ratio |
| | `fft_workers` | `4` (default) | `4` | Multi-threaded FFT correlation inside `psysmon_redpy` |
| **Tab 2: Trigger & Filter** | `skip_redpy_filter` | `True` (with `ProcessingStack`) | `True` (with `ProcessingStack`) | **Critical**: prevents double-filtering! |
| | `samprate`, `fmin`, `fmax`, `swin`, `lwin`, `trigon`, `trigoff`, `nstac` | From Stage 1 preset | From Stage 1 preset | Must stay consistent across stages |
| **Tab 3: Quality Control** | `kurtwin`, `kurtmax`, `kurtfmax`, `oratiomax`, `telefi`, `teleok` | From Stage 1 preset | From Stage 1 preset | Prevents real sharp bursts from being discarded as junk |
| **Tab 4: Correlation** | `winlen` | `1024` (`10.24 s` @ 100 Hz) | `128 – 256` (`1.28 – 2.56 s` @ 100 Hz) | Short `winlen` avoids packing two burst pulses into one correlation window |
| | `cmin` | `0.70` | `0.60 – 0.70` | Minimum cross-correlation to cluster into a family |
| | `ncor` | `3` (or `<= nstac`) | `2 – 3` | Minimum stations exceeding `cmin` simultaneously |
| | `use_nthcor` | `False` | `False` | `True` uses `ncor`-th highest station CC |
| **Tab 5: Outputs** | `generate_outputs` | `True` | `True` | Generates Bokeh timelines & family catalogs |
| | `output_catalogs` / `output_timelines` / `output_html` | `True` / `True` / `True` | `True` / `True` / `True` | Visual inspection of candidate families |
| | `export_psysmon_event_catalog` | **`True`** | **`True`** | Writes SQL catalog (e.g. `redpy_ss_run1`) with `fam_00001` tags! |
| | `psysmon_output_catalog_name` | e.g. `'redpy_site_run1'` | e.g. `'redpy_ss_run1'` | Used directly by Stage 3C (`REDPy Family Stacker`) |
| | `psysmon_export_mode` | `'replace_catalog'` | `'replace_catalog'` | Safe idempotent export |
| | `include_orphans_in_catalog` | `False` | `False` | Keep only confirmed repeaters in SQL catalog |

> **Tip**: Inspect `<groupname>/clusters/` HTML reports to identify which family IDs (`0, 1, 2, ...`) correspond to your target repeaters or stick-slip bursts before Stage 3.

---

## Stage 3 — Creating Templates & Aligned Gathers (4 Supported Paths)

`psysmon_matchfilter` reads **all 4 outputs** natively. Choose the path that matches your goal:

| Path | Best Used For | Supports MFD? | Supports Rank-$k$ SVD Subspace? | Preserves 3C (`E/N/Z`) & Exact Physical `ref_amp`? |
|---|---|---|---|---|
| **Path 3A: Direct `<groupname>.h5`** | Zero-step immediate scan of REDPy families | Yes | Yes (from `.h5` `rtable`) | Single-channel REDPy set only; exact `windowAmp` |
| **Path 3B: `REDPy Outputs & Reports` (Tab 6)** | Quick family stacks directly from an existing `.h5` run | Yes | Yes if `export_aligned_stream=True` | Same channels as `.h5`; exact `ref_amp` |
| **Path 3C: `EventLooper` → `REDPy Family Stacker`** *(Recommended!)* | High-SNR **3-component** stacks + aligned `.pkl` gathers from full-band/re-filtered streams | Yes | **Best** (`aligned_stream_format='pickle'`) | **Yes — full 3C (`HHZ/HHN/HHE`), exact `ref_amp`** |
| **Path 3D: `EventLooper` → `build matched-filter templates`** | Analyst-picked SQL catalog (with or without REDPy) needing exact per-station P-wave moveouts | Yes | Rank-1 fallback | **Yes — full 3C + SQL moveout + exact `ref_amp`** |

### Path 3A — Direct REDPy HDF5 (Zero Extra Nodes)
Point `MatchedFilterView` or `MatchedFilterDetectorNode` directly to `<redpy_run_dir>/<groupname>.h5` (or the directory containing it). `psysmon_matchfilter` opens `.h5` via **read-only PyTables** without importing `redpy`, extracts exact `windowAmp` as `ref_amp`, and loads all family members for SVD subspace detection.

### Path 3B — `REDPy Outputs & Reports` (`RedpyOutputNode`, Standalone Post-Processing)
Use when you already ran Stage 2 and want exported `stacks/` without re-reading continuous waveforms:
- **Tab 1 (`Data Source`)**: `redpy_dir = <redpy_run_dir>`
- **Tab 5 (`Meta & Exports`)**: `export_psysmon_event_catalog = True` (if not already exported in Stage 2)
- **Tab 6 (`Family Stacks`)**:
  - `export_family_stacks = True`
  - `stack_families = 'all'` (or e.g. `'0,2,5'` for target families)
  - `stack_pre_sec` / `stack_post_sec`: `1.0 / 5.0 s` (general) or `0.15 / 0.80 s` (short stick-slip)
  - `stack_align_mode = 'network_sync'` (preserves inter-station moveout!)
  - `stack_operator = 'median'` or `'pws'` (Phase-Weighted Stack suppresses incoherent noise)
  - `stack_normalization = 'window_amp'` (or `'none'`)
  - `stack_write_mseed = True`, `stack_write_npz = True`
  - For SVD Subspace: `export_aligned_stream = True`, `aligned_stream_format = 'pickle'`, `aligned_stream_apply_norm = False`

### Path 3C — `EventLooper` → `ProcessingStackLooperChild` → `REDPy Family Stacker` (`RedpyFamilyStackNode`) *(Recommended for 3C & SVD Subspace!)*
Because REDPy often clusters on vertical (`*Z`) channels only, running `REDPy Family Stacker` over the `redpy_*` SQL catalog lets you harvest **all 3 components (`Z/N/E`)**, re-filter in a sharper stick-slip passband, and export exact physical-amplitude aligned gathers:

| Tab | Parameter Key | General Repeating Earthquakes | Small Short Stick-Slip Bursts | Notes |
|---|---|---|---|---|
| **EventLooper** | `event_catalog` | `'redpy_site_run1'` | `'redpy_ss_run1'` | SQL catalog exported by Stage 2 |
| **Tab 1: Selection & Window** | `family_filter` | `'all'` or `'0,1,3'` | Target stick-slip family IDs | Supports lists/ranges |
| | `pre_event_sec` / `post_event_sec` | `2.0 / 8.0 s` | `0.20 / 1.00 s` | Can also crop tighter later in Stage 4/5! |
| | `edge_buffer_sec` | `5.0 s` | `2.0 – 5.0 s` | Shields upstream `ProcessingStack` bandpass |
| | `max_events_per_family` | `200` (`0` = all) | `200` | Keeps stacking fast & bounded |
| **Tab 2: Alignment** | `align_mode` | `'per_station_3c'` or `'network_sync'` | `'per_station_3c'` or `'network_sync'` | **Preserves exact inter-station moveout** (`per_station_3c` aligns 3C identically per station) |
| | `align_component` | `'Z'` | `'Z'` (or highest-SNR component) | Drives 3C shift |
| | `align_win_pre_sec` / `align_win_post_sec` | `0.5 / 3.0 s` | `0.10 / 0.60 s` | Tight around main pulse |
| | `max_shift_sec` | `1.0 s` | `0.25 s` | Keep `< 0.5 * inter-event spacing` |
| | `min_cc_for_stack` | `0.60` | `0.60` | Rejects mis-aligned outliers from stack |
| | `two_pass_alignment` | `True` | `True` | Sharpens high-frequency phase alignment |
| **Tab 3: Stacking** | `stack_operator` | `'median'` or `'pws'` | `'median'` or `'mean'` | `'median'` rejects occasional big interfering events |
| | `normalize_mode` | `'window_amp'` or `'none'` | `'window_amp'` or `'none'` | All 4 modes (`window_amp`, `none`, `rms`, `peak`) preserve exact physical `ref_amp` in `psysmon_matchfilter` v0.2.0! |
| | `write_stack_mseed` / `write_stack_npz` | `True` / `True` | `True` / `True` | Output in `<event_looper_dir>/redpy_stacks/` |
| **Tab 4: Aligned Event Stream** | `export_aligned_stream` | **`True`** (needed for SVD Subspace) | **`True`** (needed for SVD Subspace) | Writes sibling `famNNNNN_aligned.pkl` |
| | `aligned_stream_format` | **`'pickle'`** | **`'pickle'`** | Preserves exact `float64` & `tr.stats.redpy` metadata |
| | `aligned_stream_apply_norm` | **`False`** | **`False`** | Keeps physical amplitudes intact for `ref_amp` & `delta_ml` |

### Path 3D — `EventLooper` → `ProcessingStackLooperChild` → `build matched-filter templates` (`MatchedFilterTemplateBuilderNode`)
Use when building templates directly from an analyst-picked pSysmon SQL `EventCatalog` (no REDPy needed):
- **Tab 1 (`Timing & Picks`)**:
  - `time_reference_mode = 'per_station_picks'` (uses SQL `pick` table, including manual `TraceDisplay` picks with `ev_id IS NULL`, inheriting Z picks across 3C `E/N/Z`) or `'event_start'` (`moveout = 0`).
  - `pick_label_filter = 'P'` (blank = all picks), `require_station_pick = False`, `pick_time_tol_sec = 2.0 s`.
  - `pre_sec` / `post_sec`: `2.0 / 8.0 s` (general) or `0.10–0.20 / 0.50–1.20 s` (short stick-slip; `post_sec` supports down to `0.10 s` in `0.10 s` steps).
  - `edge_buffer_sec = 5.0 s`, `max_pick_offset_sec = 10.0 s` (or `2.0 s` for local tight arrays), `min_chans_per_template = 2`.
- **Tab 2 (`Filtering & Output`)**:
  - `pre_filter_mode = 'none'` (if `ProcessingStack` filters upstream; else `'manual'` + `fmin`/`fmax`), `target_samprate = 0.0` (keep native), `template_prefix = 'tpl'`, `output_dir` (blank → `<event_looper_dir>/mf_templates/`).

---

## Stage 4 — Interactive Visual Tuning in `TraceDisplay` (`MatchedFilterView`)

Always tune thresholds, template cropping, peak spacing, and optional amplitude gates interactively before launching a multi-day continuous batch run.

### Steps
1. Open **`TraceDisplay`** with the **same `ProcessingStack`** used in Stage 2/3, zoomed to a representative 10–60 minute window containing both target events and big distracting transients (if present).
2. Press **`CTRL+M`** to open the **`MatchedFilterView`** strip and **`ALT+M`** to open its scrollable preferences dock.
3. Click **`Browse Folder...`** (select `redpy_stacks/` or `mf_templates/`) or **`Browse File...`** (select `<groupname>.h5`, `fam00001_stack.mseed`, or `mf_templates_index.csv`).
4. Click **`Compute / Refresh`** and inspect:
   - **Bold trace**: network score (`mean_cc` for MFD, $z \in [0, 1]$ for Subspace).
   - **Subtle trace**: individual channel score (when `display_mode = 'network_and_channel'`).
   - **Vertical markers**: red solid = new detections, blue dashed = known catalog/REDPy events, green dotted = other templates (when `show_all_template_markers` is checked); HUD shows `amp-rej` count if Strategy A amplitude gates reject oversized events.
   - Press **`M`** (`MeasurePoint`) and click any peak to read its exact UTC time, network score, and channel score in $O(1)$ time.
5. **Important `MAD` Caveat on Short `TraceDisplay` Windows**: If your zoomed window is packed with a dense stick-slip burst, `threshold_mode = 'mad_and_floor'` may compute an elevated local MAD inside that 10-minute window. Verify with `threshold_mode = 'fixed'` on short zoom windows, OR zoom out to a 2–6 hour window (where `n_workers` automatically accelerates the scan) before judging `mad_multiplier`!
6. Once satisfied, click **`Export Preset JSON...`** to save e.g. `mf_preset.json`.

### Stage 4 Parameter Table (`MatchedFilterView` — `ALT+M` Dock)

| Group | Parameter Key | General Repeaters | Small Stick-Slip Bursts | Exported to Preset JSON? |
|---|---|---|---|---|
| **Templates** | `template_source_path` | `redpy_stacks/` or `.h5` | `redpy_stacks/` or `.h5` | No (set in Stage 5) |
| | `family_filter` | `'all'` or `'0,1,2'` | Target family IDs | Yes |
| | `crop_pre_sec` / `crop_post_sec` | `0.0 / 0.0` (full) | `0.10–0.20 / 0.50–1.20 s` | Yes |
| | `ignore_network_location` | `False` (`True` for `ArrayStackingNode`) | `False` (`True` for array beams) | Yes |
| **Detection & Threshold** | `detection_mode` | `'mfd'` or `'subspace'` | `'mfd'` (Pass 1) → `'subspace'` (Pass 2) | Yes |
| | `threshold_mode` | `'mad_and_floor'` | `'mad_and_floor'` | Yes |
| | `mad_multiplier` | `8.0 – 10.0` | `8.0 – 10.0` (on 24 h windows!) | Yes |
| | `min_score_floor` | `0.35 – 0.45` | `0.35 – 0.45` (`0.25–0.35` if $C \ge 9$) | Yes |
| | `min_chans_active` | `2 – 3` | `3 – 6` (maximizes $2 C B T$) | Yes |
| | `trig_int_sec` | `5.0 s` | `0.40 – 1.50 s` (`< 0.7 * IET`, min `0.05 s`) | Yes |
| | `known_event_tol_sec` | `2.0 s` | `0.30 – 0.50 s` | Yes |
| | `use_1bit` | `False` | `False` (unless giant clipped spikes sit inside the window) | Yes |
| **Amplitude & Transient Limits** | `max_peak_amp` | `''` (off) | e.g. `'800'` (counts) or `'5e-6'` (`m/s`) | Yes |
| | `min_peak_amp` | `''` (off) | `''` (or noise-floor cutoff) | Yes |
| | `max_rel_amp_ratio` | `0.0` (off) | `0.0` or `3.0 – 5.0` | Yes |
| | `amp_gate_stat` | `'median'` | `'median'` (`'max'` for strict all-channel cap) | Yes |
| | `pre_amp_mask_mode` | `'off'` | `'off'` (or `'abs_amp'` / `'rel_template'` if giant transients corrupt MAD/sidelobes) | Yes |
| | `pre_amp_mask_limit` | `''` | e.g. `'2000'` or `'1e-5'` (`abs_amp`), `'5.0'` (`rel_template`) | Yes |
| | `pre_amp_mask_pad_sec` | `0.5 s` | `0.3 – 1.0 s` | Yes |
| **Subspace, Pre-Filter & Workers** | `subspace_aggregation` | `'per_channel'` | `'per_channel'` (outage- & mask-resilient) | Yes |
| | `subspace_energy_threshold` | `0.90` | `0.85 – 0.90` | Yes |
| | `subspace_max_dim` | `5` | `2 – 3` (avoid noise overfitting on short templates!) | Yes |
| | `pre_filter_mode` | `'none'` (with `ProcessingStack`) | `'none'` (with `ProcessingStack`) | Yes |
| | `n_workers` | `0` (`auto -> min(4, CPUs)`) | `0` (or explicit core budget `1..64`) | Yes |
| **Display & Actions** | `display_mode` | `'network_and_channel'` | `'network_and_channel'` | No |
| | `show_all_template_markers` | `False` (fast single-template) | `False` (enable to spot overlapping families) | No |

---

## Stage 5 — Continuous Batch Scanning (`matched filter detector`)

Build a pSysmon Collection:
`TimeWindowLooper` (`chunked = False`, **`window_length = 86400 s`** recommended) → `ProcessingStackLooperChild` (identical to Stage 2/3/4!) → **`matched filter detector`** (`MatchedFilterDetectorNode`).

> **Why `window_length = 86400 s` (24 h)?**
> For intermittent stick-slip bursts (e.g. active for 10–60 minutes per day), a 24 h window ensures `> 90%` of the window is background noise so `median + alpha * MAD` stays completely uncontaminated by the bursts themselves. Thanks to v0.2.0's RAM-capped channel-outer micro-batching and time-tiled multi-core FFT, a full 24 h × 10 ch scan uses only `~385 MB` working RAM.

### Stage 5 Parameter Table (`matched filter detector` — All 4 Tabs)

| Tab | Group | Parameter Key | General Repeaters | Small Stick-Slip Bursts |
|---|---|---|---|---|
| **Tab 1: Templates** | Template Source & Preset | `template_source_dir` / `template_source_file` | Path to Stage 3 folder or `.h5` | Path to Stage 3 folder or `.h5` |
| | | `preset_file` | Stage 4 `mf_preset.json` | Stage 4 `mf_preset.json` |
| | Selection, Crop & Pre-Filter | `family_filter`, `station_filter`, `channel_filter`, `crop_pre_sec`, `crop_post_sec`, `ignore_network_location`, `pre_filter_mode`, `fmin`, `fmax` | Loaded from preset (or set manually) | Loaded from preset (`crop_*` keeps $T < 0.7\,\Delta t_{\text{rec}}$) |
| **Tab 2: Detection & Threshold** | Detection Method & Thresholding | `detection_mode`, `threshold_mode`, `mad_multiplier`, `min_score_floor`, `min_chans_active`, `trig_int_sec`, `known_event_tol_sec`, `use_1bit` | Loaded from preset | Loaded from preset (`trig_int_sec` `0.4–1.5 s`) |
| | Amplitude & Transient Limits (Optional) | `max_peak_amp`, `min_peak_amp`, `max_rel_amp_ratio`, `amp_gate_stat`, `pre_amp_mask_mode`, `pre_amp_mask_limit`, `pre_amp_mask_pad_sec` | Leave blank / `'off'` | Loaded from preset (Strategy A + optional Strategy B) |
| **Tab 3: Subspace SVD** | Harris (2006) SVD Subspace Parameters | `subspace_aggregation`, `subspace_energy_threshold`, `subspace_max_dim` | `'per_channel'`, `0.90`, `5` | `'per_channel'`, `0.85–0.90`, `2–3` |
| **Tab 4: Backend & Output** | Compute Backend | `backend` | `'scipy_fft'` (default) | `'scipy_fft'` |
| | | `n_workers` | `0` (auto → `min(4, CPUs)`) or explicit `1..64` | `0` (or explicit core limit for shared servers) |
| | | `fft_len` | `8192` | `8192` (or `4096` for very short `< 1 s` templates) |
| | Outputs, Plots & SQL EventCatalog | `output_dir` | Blank → `<looper_dir>/matchfilter/` | Blank → `<looper_dir>/matchfilter/` |
| | | `generate_plots` / `top_k_plot_snippets` | `True` / `6` | `True` / `6` |
| | | `export_result_bag` | `True` | `True` |
| | | `export_psysmon_event_catalog` | `True` | `True` |
| | | `psysmon_output_catalog_name` | e.g. `'mf_pass1'` | e.g. `'mf_ss_pass1'` |
| | | `psysmon_export_mode` | `'replace_catalog'` | `'replace_catalog'` |
| | | `catalog_dedup_mode` | `'best_template'` | `'best_template'` |
| | | `catalog_new_only` | `False` | `False` |
| | Episode / Burst Clustering (Optional) | `export_burst_episodes` | `False` (default) | **`True`** |
| | | `episode_grouping` | `'per_template'` | `'per_template'` (or `'network_all'`) |
| | | `episode_max_gap_sec` | `600.0 – 3600.0 s` (swarms) | `30.0 – 120.0 s` (burst episodes) |
| | | `episode_min_events` | `5` | `5 – 10` |

### Stage 5 Outputs Produced in `<output_dir>/`
- **`mf_detections.csv`**: Full per-template detection catalog (`detection_time_utc`, `template_id`, `score`, `threshold_used`, `n_chans_active`, `median_peak_amp`, `max_peak_amp`, `coh_peak_amp`, `rel_amp_ratio`, `delta_ml`, `amp_ratio_spread`, `is_known_event`, `is_best_template`, `episode_id`, `per_channel_scores`, …).
- **`mf_template_summary.csv`**: Per-template summary counts (`n_total_detections`, `n_new_detections`, `n_known_detections`, `n_amp_rejected`, `median_score`, `max_score`, `subspace_dim`, `n_chans`, …).
- **`mf_burst_episodes.csv`** *(when `export_burst_episodes = True`)*: One row per burst/swarm episode (`episode_id` e.g. `ep_0001`, `start_time_utc`, `end_time_utc`, `duration_sec`, `n_events`, `event_rate_per_min`, `median_iet_sec`, `mad_iet_sec`, `cv_iet`, `iet_trend_ratio`, `amp_trend_ratio`, `median_peak_amp`, `median_score`, …).
- **`plots/`**: `mf_timeline.png` (with translucent episode spans when enabled), `mf_score_hist.png`, `mf_templates_summary.png`, and `mf_top_detections_<tpl>.png` (physical-waveform template vs. top-$K$ new detections with `amp=` labels).
- **pSysmon SQL `EventCatalog`**: Events tagged with both **`fam_00001`** (REDPy family ID) and, when episodes are enabled, **`ep_0001`** (episode ID), immediately viewable in `TraceDisplay` (`show events`).

---

## Stage 6 — 2-Pass Bootstrapping (`mf_*` SQL Catalog → `REDPy Family Stacker` → Pass 2)

Because Stage 5 stamps zero-padded `fam_00001` tags (and optional `ep_0001` tags) and enforces `end_time >= start_time + 1.01 s`, you can feed the Pass 1 SQL catalog straight back into **`EventLooper → REDPy Family Stacker`**!

### Why 2-Pass Bootstrapping Is So Effective
- **Pass 1** starts from noisy single-event or small-family (`N = 3–5`) REDPy stacks and recovers dozens to hundreds of newly detected events down to low SNR.
- **Re-stacking (`REDPy Family Stacker`)** on `mf_pass1` averages 50–200 newly found small events (boosting template SNR by $\sqrt{N} \approx 7\text{–}14\times$) AND exports a rich `famNNNNN_aligned.pkl` gather spanning subtle waveform evolution across episodes.
- **Pass 2 (`matched filter detector`)**:
  - Re-run with the ultra-clean Pass-2 stacks (MFD) to dig even deeper into the noise floor, **OR**
  - Switch to **`detection_mode = 'subspace'`** (`subspace_max_dim = 2` or `3`, `subspace_energy_threshold = 0.85–0.90`, `subspace_aggregation = 'per_channel'`) to capture stick-slip events whose waveforms migrate slightly over the course of a burst episode.
  - Because each episode also carries an **`ep_0001`** SQL tag, you can even filter the SQL catalog by episode tag in `EventLooper` to build episode-specific stacks and inspect waveform evolution from episode to episode!
