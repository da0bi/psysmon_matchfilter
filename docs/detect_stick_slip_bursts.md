# Detecting Small-Amplitude, Short-Duration Stick-Slip Bursts with `psysmon_matchfilter`

This guide focuses specifically on the physics, signal-processing pitfalls, and optimal `psysmon_matchfilter` (v0.2.0) settings for detecting **small-amplitude, short-duration, regularly repeating stick-slip bursts** (such as basal glacier/ice-stream stick-slip, fault-patch creep bursts, landslide/rock-slope stick-slip, or micro-repeating laboratory/mine pulses) embedded inside continuous seismic records that also contain much larger unrelated earthquakes, rockfalls, or cultural transients.

> **Need the step-by-step pSysmon collection wiring from `psysmon_redpy` to `psysmon_matchfilter`?**
> Follow the operational cookbook: [`redpy_to_matchfilter_workflow.md`](redpy_to_matchfilter_workflow.md).

---

## 1. Why Stick-Slip Bursts Are Uniquely Challenging for Standard Template Matching

Standard earthquake template-matching defaults (`5–10 s` templates, `trig_int_sec = 5 s`, unbounded amplitudes, `1–10 Hz` band) silently fail on small stick-slip bursts for four physical reasons:

1. **Short Recurrence Interval ($\Delta t_{\text{rec}}$) vs. Template Length ($T$)**:
   Stick-slip events often repeat every `0.5–5.0 s`. If your template duration $T$ exceeds $\Delta t_{\text{rec}}$, each sliding correlation window straddles **two or more pulses**, smearing the NCC peak and causing `trig_int_sec = 5.0 s` to throw away 80–95% of real events.
2. **Time-Bandwidth Product ($2 C B T$) Collapse**:
   Shrinking $T$ down to `0.5–1.5 s` reduces the statistical degrees of freedom per channel ($2 B T$). For narrowband `1–10 Hz` signals on 2 channels, a `0.5 s` template has $2 \times 2 \times 9 \times 0.5 = 18$ degrees of freedom — random Gaussian noise routinely produces `NCC > 0.45`, flooding the detector with false alarms.
3. **High-Frequency Sub-Sample Phase Sensitivity**:
   At `20–40 Hz` on a `100 Hz` recorder, a half-sample arrival offset ($\pm 0.005\text{ s}$) introduces up to a $72^\circ$ phase shift, depressing both raw correlation and naive integer-sample amplitude estimates. (`psysmon_matchfilter` v0.2.0 applies exact Fourier phase-shift alignment $e^{+i 2\pi f \delta}$ during amplitude estimation.)
4. **Giant Unrelated Events & `MAD` Self-Contamination**:
   - Normalized Cross-Correlation (NCC) is **scale-invariant**: a `100x` larger earthquake, rockfall, or anthropogenic transient that shares even moderate waveform similarity (`CC = 0.40`) triggers right alongside your `50`-count stick-slip bursts.
   - Conversely, if you scan a short window (e.g. `10 min`) that is packed wall-to-wall with a stick-slip burst, the burst pulses themselves inflate the window's `median` and `MAD`, raising `median + alpha * MAD` and blinding the detector to the smaller pulses in the same burst.

---

## 2. Core Design Equations & Parameter Rules

### Rule 1 — Keep Template Duration Strictly Shorter Than Recurrence ($T < 0.7\,\Delta t_{\text{rec}}$)
- Measure the tightest inter-event spacing $\Delta t_{\text{rec,min}}$ visible during your stick-slip bursts in `TraceDisplay`.
- Set template length $T = \text{pre} + \text{post}$ strictly below $0.7\,\Delta t_{\text{rec,min}}$ (use `crop_pre_sec` / `crop_post_sec` in `MatchedFilterView` and `MatchedFilterDetectorNode` so you can crop existing `5–10 s` REDPy stacks down to e.g. `0.15 s` pre + `0.65 s` post = `0.80 s` without rebuilding!).
- Set **`trig_int_sec`** between `0.5 * T` and `0.7 * \Delta t_{\text{rec,min}}` (v0.2.0 supports down to **`0.05 s`** in `0.10 s` increments).

### Rule 2 — Protect the Time-Bandwidth Product ($2 C B T \ge 40\text{–}60$)
The variance of zero-mean Gaussian noise NCC across $C$ independent channels, passband width $B = f_{\max} - f_{\min}$, and template duration $T$ scales as:

$$\sigma_{\text{noise}} \approx \frac{1}{\sqrt{2 C B T}}$$

When $T$ is short (`0.5–1.5 s`), **recover degrees of freedom by increasing BOTH $C$ and $B$**:
- **Use all 3 components (`Z, N, E`) across multiple stations**: 3 stations × 3 components = $C = 9$ channels (`min_chans_active = 4–6`).
- **Widen the passband into the true high-frequency energy of the stick-slip source**: e.g. `5–35 Hz` ($B = 30\text{ Hz}$) or `10–40 Hz` ($B = 30\text{ Hz}$) instead of `1–10 Hz`.
- **Quick sanity check**: $C = 6$ channels, $B = 25\text{ Hz}$, $T = 0.8\text{ s}$ gives $2 C B T = 240$ ($\sigma_{\text{noise}} \approx 0.065$), so `8 * MAD` sits near `~0.35`, giving crystal-clear separation even for tiny low-SNR stick-slip pulses!

### Rule 3 — Prevent `MAD` Self-Contamination
- **Continuous Batch Runs (`TimeWindowLooper`)**: Always use **`window_length = 86400 s` (24 h)** (or at least `6–12 h` if bursts last `< 30 min`) so background noise occupies `> 85–90%` of every MAD window.
- **Short `TraceDisplay` Tuning Windows**: When zoomed into a 5-minute active burst, `threshold_mode = 'mad_and_floor'` sees a burst-dominated MAD. Either switch temporarily to `threshold_mode = 'fixed'` (`min_score_floor = 0.35–0.45`) while inspecting the 5-minute burst, or zoom out to a 2–6 hour window to verify `mad_multiplier`.

### Rule 4 — Keep Units Matched (Raw Counts vs. Physical `m/s`)
`psysmon_matchfilter` v0.2.0 works seamlessly in **either** raw digitizer counts (`~50–5000`) **or** instrument-restituted velocity (`m/s`, down to nanometric `1e-9 m/s`, guarded by `1e-18` norm floors and `:.6e` cache keys):
- **Never mix units**: If templates were built on raw counts, run continuous detection on raw counts; if templates were built after `Convert to Units` (`m/s`), run detection with the exact same `Convert to Units` node upstream.
- **Automatic Safety Net**: If continuous stream amplitudes differ from template `ref_amp` by $> 10^5\times$ (typical signature of comparing `m/s` templates against raw counts), `MatchedFilterDetectorNode` logs an explicit **units-mismatch warning** once per run.
- **Scientific Notation Support**: All amplitude limit fields (`max_peak_amp`, `min_peak_amp`, `pre_amp_mask_limit`) use `TextEditPrefItem` accepting both plain counts (`800`) and scientific `m/s` (`5e-6`).

---

## 3. Amplitude & Transient Limiting Strategies — Scientific Evaluation

Why did `psysmon_matchfilter` v0.2.0 implement **Strategy A (primary)** and **Strategy B (optional synergy)** while explicitly **rejecting** hard clipping (Strategy C) and Running-Absolute-Mean / RAM normalization (Strategy D)?

| Strategy | Mechanism | Effect on Small Stick-Slip Bursts | Verdict in v0.2.0 |
|---|---|---|---|
| **Strategy A: Post-Detection Physical Amplitude Metrics & Gates** | Computes exact physical amplitudes at every correlation peak (`median_peak_amp`, `max_peak_amp`, noise-unbiased coherent `coh_peak_amp`, `rel_amp_ratio`, `delta_ml`, `amp_ratio_spread`) and optionally filters via `max_peak_amp`, `min_peak_amp`, `max_rel_amp_ratio`, `amp_gate_stat` | **100% distortion-free**: preserves exact linear NCC math, exact template waveforms, and zero false sidelobes; cleanly excludes oversized events while recording `n_amp_rejected` in `mf_template_summary.csv` and the `TraceDisplay` HUD | **IMPLEMENTED (Primary Recommendation)** |
| **Strategy B: Optional Pre-Correlation High-Amplitude Masking** | Masks samples exceeding `pre_amp_mask_limit` (absolute units via `'abs_amp'` or factor of template `ref_amp` via `'rel_template'`) with a symmetric `pre_amp_mask_pad_sec` buffer **per channel** into a zero-copy boolean validity mask before FFT | Prevents giant earthquakes/glitches from inflating window `MAD` or generating correlation sidelobes; **single-station glitches mask only that station**, so remaining channels (`>= min_chans_active`) still detect simultaneous stick-slip events! | **IMPLEMENTED (Optional Synergy — default `'off'`)** |
| **Strategy C: Hard Amplitude Clipping** | Caps trace samples at `±A_max` before correlation | **Scientifically flawed**: turns large earthquakes into flat-topped square waves rich in high-frequency harmonics that can spuriously correlate with short HF templates AND corrupts true physical peak & $\Delta M_L$ amplitudes | **REJECTED** |
| **Strategy D: Running Absolute Mean (RAM) / Temporal Whitening** | Divides continuous trace by sliding `|x|` envelope | Destroys true relative amplitudes across bursts (breaking `amp_trend_ratio` & `delta_ml`) and amplifies background noise right before/after each burst pulse; note that sliding NCC already normalizes local window RMS automatically | **REJECTED** *(use optional `use_1bit=True` only for heavily clipped spikes)* |

### Understanding the v0.2.0 Amplitude Columns in `mf_detections.csv`

For every detected event, `psysmon_matchfilter` computes **both** raw peak amplitudes (used by Strategy A gates) and noise-unbiased coherent least-squares amplitudes (used for physical scaling & $\Delta M_L$):

1. **`median_peak_amp` & `max_peak_amp`** *(Strategy A Gate Metrics)*:
   The median (default `amp_gate_stat='median'`, immune to a single noisy station spike) and maximum (`amp_gate_stat='max'`, strict all-channel cap) of the demeaned physical peak $\max_n |\tilde{x}_c[n]|$ across all unmasked active channels at the detection window.
2. **`coh_peak_amp`, `rel_amp_ratio`, `delta_ml`** *(Unbiased Low-SNR Scaling)*:
   At low SNR (`SNR ~ 2`), raw peak ratios overestimate small-event magnitudes because background noise inflates $\max|\tilde{x}_c|$. v0.2.0 aligns each channel segment to sub-sample precision via Fourier phase shift $e^{+i 2\pi f \delta}$ and solves the exact coherent least-squares projection onto the physical unit-norm template $\mathbf{u}_c$ (or $k \times k$ normal equations $\mathbf{G}_{\text{active}}\mathbf{p} = \mathbf{r}$ in `joint_network` SVD subspace):

   $$\hat{\alpha}_c = \frac{\langle \mathbf{u}_c, \tilde{\mathbf{x}}_c \rangle}{\|\mathbf{t}_c\|_2}, \qquad \text{rel\_amp\_ratio} = \operatorname{median}_{c,\;\langle\mathbf{u}_c,\tilde{\mathbf{x}}_c\rangle > 0} \hat{\alpha}_c, \qquad \Delta M_L = \log_{10}(\text{rel\_amp\_ratio})$$

   - Works accurately down to `SNR ~ 1.5–2`, even when `use_1bit = True` (always projects onto the physical `phys_unit_norm_data` template and physical `raw_amp_cache` stream!).
   - **`amp_ratio_spread`**: Robust inter-station scatter $\operatorname{median}_c |\log_{10}(\hat{\alpha}_c / \text{rel\_amp\_ratio})|$ (in decades / magnitude units). A true repeating stick-slip source at the same patch has tight `amp_ratio_spread` (`< 0.15–0.25`), whereas a localized single-station cultural transient shows large spread (`> 0.5`).

### Practical Recipe for Combining Strategy A + Strategy B
1. **Start with Strategy A only** (`pre_amp_mask_mode = 'off'`): Run once with no amplitude ceiling (`max_peak_amp = ''`) on a test day containing both stick-slip bursts and big unrelated events, then inspect `median_peak_amp` in `mf_detections.csv` (or via `TraceDisplay` + `ALT+M`) to observe the clean amplitude gap between small stick-slip bursts and giant unrelated events.
2. **Set Strategy A ceiling**: Put `max_peak_amp` just above the stick-slip burst distribution (e.g. `2–3x` the largest genuine stick-slip burst amplitude, or set `max_rel_amp_ratio = 3.0–5.0`), keeping `amp_gate_stat = 'median'`.
3. **Add Strategy B ONLY if giant events corrupt the detection curve**: Enable `pre_amp_mask_mode = 'abs_amp'` (with `pre_amp_mask_limit` set `2–3x` higher than Strategy A's `max_peak_amp` so genuine stick-slip events are never accidentally masked) or `'rel_template'` (e.g. `pre_amp_mask_limit = '5.0'`, `pre_amp_mask_pad_sec = 0.5 s`). Watch the log: `psysmon_matchfilter` automatically warns if Strategy B masks `> 50%` of any channel.

---

## 4. Parameter Cheat Sheets (Two Stick-Slip Regimes)

| Parameter | Regime 1: HF Micro-Stick-Slip (`0.3–1.0 s` pulses, $\Delta t_{\text{rec}} = 0.8\text{–}3\text{ s}$) | Regime 2: Local Stick-Slip (`1.0–3.0 s` pulses, $\Delta t_{\text{rec}} = 3\text{–}15\text{ s}$) |
|---|---|---|
| **Passband (`ProcessingStack`)** | `8–35 Hz` or `10–45 Hz` (`sr >= 100–200 Hz`) | `3–20 Hz` or `5–25 Hz` (`sr >= 100 Hz`) |
| **Template Crop (`crop_pre_sec` / `crop_post_sec`)** | `0.10 s` / `0.50–0.70 s` ($T = 0.6\text{–}0.8\text{ s}$) | `0.20 s` / `1.20–2.00 s` ($T = 1.4\text{–}2.2\text{ s}$) |
| **`TimeWindowLooper` `window_length`** | `86400 s` (24 h, `chunked = False`) | `86400 s` (24 h, `chunked = False`) |
| **`detection_mode`** | `'mfd'` (Pass 1) → `'subspace'` (`max_dim = 2–3`, Pass 2) | `'mfd'` (Pass 1) → `'subspace'` (`max_dim = 2–3`, Pass 2) |
| **`threshold_mode`** | `'mad_and_floor'` | `'mad_and_floor'` |
| **`mad_multiplier`** | `8.0 – 9.5` | `8.0 – 9.0` |
| **`min_score_floor`** | `0.35 – 0.45` (`0.28–0.35` if $C \ge 9$) | `0.32 – 0.40` |
| **`min_chans_active`** | `4 – 6` (use 3C `Z/N/E`!) | `3 – 6` |
| **`trig_int_sec`** | `0.40 – 0.60 s` | `1.50 – 2.50 s` |
| **`known_event_tol_sec`** | `0.25 – 0.40 s` | `0.50 – 1.00 s` |
| **`amp_gate_stat`** | `'median'` | `'median'` |
| **`max_peak_amp`** | `2–3x` max stick-slip burst amp (counts or `m/s`) | `2–3x` max stick-slip burst amp (counts or `m/s`) |
| **`pre_amp_mask_mode` / `pad_sec`** | `'off'` (or `'abs_amp'` / `0.3–0.5 s` if giant transients dominate) | `'off'` (or `'abs_amp'` / `0.5–1.0 s`) |
| **`subspace_aggregation`** | `'per_channel'` | `'per_channel'` |
| **`subspace_energy_threshold` / `max_dim`** | `0.85` / `2 – 3` | `0.90` / `3` |
| **`n_workers`** | `0` (`auto -> min(4, CPUs)`) | `0` (`auto -> min(4, CPUs)`) |
| **`export_burst_episodes`** | **`True`** | **`True`** |
| **`episode_max_gap_sec` / `min_events`** | `30.0 – 60.0 s` / `5 – 10` | `120.0 – 300.0 s` / `5` |

---

## 5. Interpreting Episode / Burst Diagnostics (`mf_burst_episodes.csv` & `ep_0001`)

When **`export_burst_episodes = True`** on Tab 4 of `MatchedFilterDetectorNode`, detections separated by at most `episode_max_gap_sec` (with at least `episode_min_events` hits) are automatically grouped into numbered episodes (`ep_0001`, `ep_0002`, …).

### Key Diagnostic Columns in `mf_burst_episodes.csv`

| Column | Mathematical Definition | Physical Interpretation for Stick-Slip |
|---|---|---|
| **`cv_iet`** | $\sigma(\Delta t) / \mu(\Delta t)$ (coefficient of variation of inter-event times) | **`cv_iet < 0.30`** = strongly periodic / clock-like stick-slip tremor!<br>**`cv_iet ~ 0.3–0.7`** = quasi-periodic burst (possibly accelerating/decelerating).<br>**`cv_iet >= 1.0`** = Poisson / clustered Omori-like swarm. |
| **`median_iet_sec` & `mad_iet_sec`** | Median and robust MAD of inter-event times | Characteristic recurrence interval (immune to a single missed low-SNR pulse that doubles one gap). |
| **`iet_trend_ratio`** | $\operatorname{median}(\text{IET}_{\text{2nd half}}) / \operatorname{median}(\text{IET}_{\text{1st half}})$ | **`< 0.7`** = accelerating stick-slip (shortening recurrence, e.g. sliding speed-up / run-up to failure).<br>**`> 1.4`** = decelerating / dying-out burst. |
| **`amp_trend_ratio`** | $\operatorname{median}(A_{\text{2nd half}}) / \operatorname{median}(A_{\text{1st half}})$ | Tracks whether event amplitudes systematically grow (`> 1.3`) or decay (`< 0.7`) across the episode (uses noise-unbiased `coh_peak_amp` when finite, else `median_peak_amp`). |
| **`median_peak_amp` & `max_peak_amp`** | Episode-level physical amplitude distribution | Confirms that the entire episode lies within the small-amplitude stick-slip regime. |
| **`median_score` & `max_score`** | Episode-level correlation / subspace quality | Quickly separates ultra-clean repeating episodes (`median_score > 0.6`) from marginal bursts. |

### Visualizing & Re-Stacking Individual Episodes
- **`plots/mf_timeline.png`**: Automatically shades each episode span with translucent bands so distinct stick-slip periods stand out immediately against quiet intervals.
- **`mf_detections.csv`**: Every detection carries its `episode_id` (`ep_0001`, or blank for isolated detections) for one-line pandas/Excel filtering.
- **SQL `EventCatalog` Tag (`ep_0001`)**: Every exported SQL event belonging to an episode receives both `fam_00001` and `ep_0001` tags. You can inspect a specific episode directly in `TraceDisplay` or pass it through **`EventLooper → REDPy Family Stacker`** to stack and compare waveforms **between early and late episodes**!
