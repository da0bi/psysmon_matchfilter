# `psysmon_matchfilter` Conversation Context & Handoff Transfer

> **Origin**: Extracted cleanly from prior planning conversation [`6414a5bc-9b51-42e9-bf8e-dd57ffffba31`](conversation://6414a5bc-9b51-42e9-bf8e-dd57ffffba31) (originally opened in `/home/db/Software/REDPy`, where `psysmon_redpy` v0.2.0 and the `/home/db/Software/psysmon/.venv` `uv` restructure were completed before pivoting to this dedicated `psysmon_matchfilter` project).
> **Raw Transcript**: [`transcript.jsonl`](file:///home/db/.gemini/antigravity/brain/6414a5bc-9b51-42e9-bf8e-dd57ffffba31/.system_generated/logs/transcript.jsonl) / [`transcript_full.jsonl`](file:///home/db/.gemini/antigravity/brain/6414a5bc-9b51-42e9-bf8e-dd57ffffba31/.system_generated/logs/transcript_full.jsonl)
> **Companion Planning Docs in This Folder**:
> - [`psysmon_matchfilter_plan.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/docs/planning/psysmon_matchfilter_plan.md) — **Final Confirmed Rev. 2 Implementation Plan** (ready to execute once user gives the go-ahead).
> - [`matched_filter_research.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/docs/planning/matched_filter_research.md) — **Full Online Research & Local Benchmark Report** (`scipy_fft` overlap-save ~48.9 ms/template-channel-day on this machine, EQcorrscan, FMF, ObsPy, BPMF, PyMPA37, PALM/MESS).

---

## 1. Chronological Record of the Matched-Filter Discussion

### Turn 1 — User Goal & Online Research Request
- **User**: Wanted a tool that takes the characteristic event waveform of a REDPy family (from `psysmon_redpy` v0.2.0) and scans continuous seismic data inside pSysmon to recover remaining family events missed by STA/LTA triggering. Requested deep online research into existing packages and seamless external pSysmon integration.
- **Outcome**: Produced [`matched_filter_research.md`](file:///home/db/Software/psysmon/psysmon_matchfilter/docs/planning/matched_filter_research.md) and benchmarked batched multi-template overlap-save FFT (`scipy.fft`, `fft_len=8192`, `workers=8`) directly on this workstation (`p14s`, 16 CPU threads, no NVIDIA GPU): **48.9 ms per template-channel-day** (~10× faster than single-template ObsPy correlation, matching EQcorrscan's algorithmic scaling with zero compilation dependency).

### Turn 2 — Architectural Q&A (Standalone Package, EQcorrscan `NonLinLoc` Check, SVD Subspace & Live Tuning Plugin)
- **User Decisions & Questions**:
  1. Confirmed **standalone external pSysmon package** (`psysmon_matchfilter`) alongside `psysmon_redpy`, `psysmon_seismic`, and `mfp_beamforming`.
  2. Chose **Option 1** (pure-SciPy overlap-save FFT default + optional `EQcorrscan` backend), and asked to verify whether `EQcorrscan` requires `NonLinLoc` (`ut-beg-texnet/NonLinLoc`).
  3. Asked to clarify the difference between:
     - Single stacked-template matched filtering (`famNNNNN_stack.mseed`/`.npz`) vs. **empirical SVD subspace detection** (`famNNNNN_aligned_events.mseed`/`.pkl`), and
     - Batch continuous scanning (`MatchedFilterDetectorNode` under `TimeWindowLooper`) vs. the interactive **`TraceDisplay` tuning plugin** (`MatchedFilterView`, mirroring `RedpyTriggerView`).
- **Verified Answers**:
  - **`NonLinLoc` is NOT required** by `EQcorrscan` for real-waveform matched filtering or subspace detection (it is only an optional external binary used if generating synthetic travel-time picks in `eqcorrscan.utils.synth_seis` / `mag_calc` relocation helpers).
  - Single-template MFD correlates one stacked template; **SVD subspace detection** (Harris 2006) takes aligned family members, builds top-$k$ orthonormal singular vectors, and projects continuous data onto the $k$-dimensional subspace to recover slightly drifted / S–P-shifted events using the same batched FFT engine.
  - `MatchedFilterView` (`TraceDisplay` `ViewPlugin`) lets the user interactively inspect $\overline{\text{CC}}(t)$ / $z(t)$, MAD & CC-floor lines, and `known` vs. `new` hits on real waveforms and export a `.json` preset directly into `MatchedFilterDetectorNode` for full-archive `TimeWindowLooper` runs.

### Turn 3 — Documentation, Benchmark Goal & Pitfall Audit
- **User**: Confirmed including the `EQcorrscan` adapter (useful as a benchmark and for peer reviewers), SVD subspace detection, live `TraceDisplay` plugin, plus `CHANGELOG.md`, `psysmon_matchfilter_guide.md`, and `HANDOFF.md`. Requested a thorough bottleneck/pitfall review and initial `/plan`.
- **Outcome**: Produced `psysmon_matchfilter_plan.md` Rev. 1 identifying and engineering away 9 technical pitfalls (MiniSEED `pre_sec` loss via auto sibling `.npz`/`_meta.csv`, non-destructive template cropping, passband double-filtering guards, `TimeWindowLooper` `process_chunked`/`window_overlap` traps, `float64` prefix-sum variance & pre-filter gap masking, bounded RAM via channel-outer streaming, outage-resilient per-channel subspace normalization, calibrated $\Delta M$, and 2-level `TraceDisplay` cache).

### Interlude (Completed & Verified) — Clean `uv` Environment Restructure
- Restructured `/home/db/Software/psysmon/` from a root-level venv into a standard `uv` project:
  - `/home/db/Software/psysmon/.venv/` (`--prompt psysmon`, Python `3.13.5`)
  - `/home/db/Software/psysmon/pyproject.toml` (`package = false`) + `uv.lock` + `.python-version`
  - System `mpich` installed (`mpi4py 4.1.2` links cleanly to `/lib/x86_64-linux-gnu/libmpi.so.12`)
  - Verified pinned stack: `numpy 2.4.2`, `scipy 1.18.1`, `pandas 2.3.3` (`<3.0`), `obspy 1.5.1` (`==1.5.1`), `matplotlib 3.10.9` (`<3.11`), `sqlalchemy 1.4.54` (`<2.0`), `wxPython 4.2.4` (local wheel), `setuptools 84.2.1`, `tables 3.11.1`, `bokeh 3.10.2`, `cartopy 0.26.0`, `scikit-learn 1.9.1`, `geopandas 1.2.0`, `rasterio 1.5.2`, `jupyterlab 4.6.6`.
  - All 44 existing automated tests (`psysmon_redpy` 21/21, `psysmon_seismic` 23/23) + live GUI verified passing; `.old_venv_backup/` removed by user and doc updates committed.

### Turn 4 & 5 — Final Confirmation of All 4 Design Decisions & `EQcorrscan` Build Catch
All 4 open questions from Rev. 1 were resolved and confirmed by the user:
1. **`MatchedFilterTemplateBuilderNode` (`EventLooper` Child Node)**: **YES — INCLUDED.** Cuts individual templates from any classic / historical non-REDPy pSysmon SQL `EventCatalog` (`event_start` default OR moveout-aware `per_station_picks` via pSysmon `pick_catalog` / `event.detections`), writing `.mseed` + sibling `.npz` metadata readable directly by `MatchedFilterDetectorNode` and `MatchedFilterView`.
2. **Live `EQcorrscan` Installation & Head-to-Head Parity Tests**: **YES — INCLUDED.**
   - User already installed `sudo apt install libfftw3-dev` (verified `/usr/include/fftw3.h` exists).
   - **Critical Build Catch**: PyPI `eqcorrscan==0.5.2` (Sep 2025) has broken `[build-system] requires` (stdlib modules + `pkg-resources`) and imports `pkg_resources` in `setup.py` (removed in `setuptools 82+`; `.venv` has `setuptools 84.2.1`).
   - **Verified Official Fix**: Upstream `EQcorrscan` `master` merged **PR #615 (`Remove pkg-resources`)** at commit `d6565f806d64a7caedf083cbf07f3e1958b80f18` (still `v0.5.2`).
   - **Install Strategy (Step 0)**: Add `"eqcorrscan"` to `/home/db/Software/psysmon/pyproject.toml` pinned via `[tool.uv.sources]` to `git = "https://github.com/eqcorrscan/EQcorrscan.git", rev = "d6565f806d64a7caedf083cbf07f3e1958b80f18"`, then run `uv lock && uv sync --frozen`. Keeps `eqcorrscan` strictly lazy-imported inside `mf_eqcorrscan.py` and runs live `scipy_fft` vs. `eqcorrscan_fftw` numerical parity tests (MFD + SVD subspace).
3. **Waveform Snippet Export**: **NO inline `.mseed` snippet export in v0.1.0.** Rely on `TraceDisplay` (`show events` on dedicated `mf_<run>` SQL `EventCatalog`) and downstream `EventLooper` (e.g. `RedpyFamilyStackNode`) so users can inspect/curate first and pull raw broadband 3C waveforms on demand.
4. **`TraceDisplay` Shortcuts**: **Confirmed `Ctrl+M`** (`accelerator_string = 'CTRL+M'`, toggle `Matched Filter` view) and **`Alt+M`** (`pref_accelerator_string = 'ALT+M'`, toggle `Matched Filter` preferences dock). Verified zero conflicts across core pSysmon, `psysmon_redpy` (`Ctrl+R`/`Alt+R`), `psysmon_seismic`, and `mfp_beamforming`.

---

## 2. Current Workspace & Environment Ground Truth

- **Target Package Directory (Active Project Root)**: `/home/db/Software/psysmon/psysmon_matchfilter/` (currently contains only `docs/planning/`; ready for `git init` on branch `main` once implementation begins).
- **pSysmon `uv` Project Root**: `/home/db/Software/psysmon/`
  - Python interpreter: `/home/db/Software/psysmon/.venv/bin/python` (Python `3.13.5`)
  - `uv` binary: `/home/db/.local/bin/uv`
  - External package discovery: `~/.config/psysmon/psysmon.cfg` (`ext_pkg_dir = "/home/db/Software/psysmon"`)
- **Immutable Sibling / Core Repos (NEVER MODIFY)**:
  - `/home/db/Software/REDPy` (upstream REDPy v1.2.0)
  - `/home/db/Software/psysmon/psysmon` (core pSysmon)
  - `/home/db/Software/psysmon/psysmon_redpy` (v0.2.0 — reference for pSysmon node, `EventLooper`, SQL `EventCatalog`, `TraceDisplay` `ViewPlugin`, and `wx.AcceleratorEntry` patterns)
  - `/home/db/Software/psysmon/psysmon_seismic`
  - `/home/db/Software/psysmon/mfp_beamforming`
- **Only External File Expected to Be Modified During Step 0**:
  - `/home/db/Software/psysmon/pyproject.toml` (+ regenerated `/home/db/Software/psysmon/uv.lock` via `uv lock && uv sync --frozen`) to add `eqcorrscan` pinned to commit `d6565f806d64a7caedf083cbf07f3e1958b80f18`.

---

## 3. Architectural Conventions Carried Over from `psysmon_redpy`

1. **Collision-Proof Module Naming**: `cecSubProcess.py` appends every external package directory onto `sys.path`. Prefix every module (`mf_*`, `plugins_mf_*`) and use fully qualified imports (`from psysmon_matchfilter.mf_utils import ...`).
2. **Zero Top-Level `eqcorrscan`, `redpy`, or `matplotlib.pyplot` Imports**: Preserves pSysmon's `WXAgg` GUI backend and fast startup (~4 ms). Headless diagnostic figures strictly use OO `matplotlib.figure.Figure` + `FigureCanvasAgg`.
3. **Matplotlib 3.10+ & pSysmon `ViewNode` Conventions**: Use camelCase `plotStation` on `ViewPlugin` and Matplotlib 3.10-safe artist clearing (check `artist.axes is not None` before `.remove()`).
4. **SQL `EventCatalog` Guardrails**: Reuse existing pSysmon `event_catalog`/`event` tables with `bulk_insert=True`, `author_uri='matchfilter'`, strict overwrite refusal for non-`matchfilter` catalogs in `replace_catalog` mode, `duration >= 1.01 s`, and zero-padded `fam_NNNNN` tags for seamless `EventLooper` / `RedpyFamilyStackNode` / `TraceDisplay` interoperability.
5. **No Code Changes Until User Approves Execution**: Plan is confirmed; wait for the user's explicit go-ahead in the new `psysmon_matchfilter` conversation before running Step 0 (`pyproject.toml` + `uv lock`) and writing package files.
