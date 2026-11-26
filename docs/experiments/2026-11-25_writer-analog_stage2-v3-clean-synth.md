---
date: 2026-11-25
line: writer-analog
arm: stage2-v3-clean-synth
status: running
result: unknown
topics: writer, architecture, analogs, generation, c3-absent-truth, np-chemistry, likelihood-q, eval-protocol
---

## 2026-11-25: stage2-v3-clean-synth (writer-analog)

### Question

In `2026-11-24_writer-analog_stage2-v2-clean-certified.md`, 100% V3 copy-closed `analog_v2_clean` (from-scratch, `synth=""`) proved huge standalone analog-conditioning gains across every panel and every C3 de novo metric (`clean_z` `.4414` [+.0226 vs `lossless_s0`, +.0379 vs blind]; `H1` `.1984` fused / `.0762` Top-1 [2.67x]; `clean_z` C3 MRR@25 `.0316` [1.89x], `z_np` PMI C3 MRR@25 `.0282` [3.62x]; `np500` C3 MRR@25 `.0911` [+.0176 vs none, +.0205 vs placebo, +.0096 vs `lossless_s0`]).

However, dropping legacy `data/aligned/synth2` (banned due to `runs/forward/v2/best.pt` teacher leakage and unguarded E180 conditions) caused `np500 blind` to drop `-0.0458` (`0.3591` vs `lossless_s0` `0.4049`, concentrated in unmeasured scaffolds `Tani < 0.3`: `-0.0577`) and `boardw pub/C2` `-0.0230`.

**Experiment (`analog_v3_synth`):** Build a **100% V3 copy-closed synthetic evidence store (`synth_v4_clean`)** from our cleanest, highest-fidelity guarded kinetic forward teacher (`runs/omni/omni-np/v4-mle/ema_16477.pt`) and stack it with `analog_v2_clean`'s verified analog conditioning + near-mass hard-negative distractor regularization (now also applied to `synth` context slots with self-key exclusion) in a 12,000-step from-scratch writer (`analog_v3_synth`).

#### Strict Zero-Leak & Physics Design
1. **Guarded Forward Teacher (`runs/omni/omni-np/v4-mle/ema_16477.pt`):**
   - Cryptographically verified via `scripts.omni_np.v4_likelihood.completed_archive`: **7/7 zero overlap counters**, full V3 copy-closure (`sha256: 85236609...`), `initializer=None`, `stage_complete=True`, `neutral_domain=True`, `library=False`, trained on `17.36M` scan draws (`4.99M` public, `975k` public NP, `158k` public heavy `>= 550 Da`), holding `np500 MRR@25 = 0.5854` (`+0.0506` over `simdata-rearrangement-v1`, `+0.0627` on `>= 550 Da` NPs) and `H1 = 0.1543`.
   - `simdata/guard-v2` was explicitly audited and rejected (`325` scans overlapping V3 `copy_guard blocked_roots` + weaker `np500 0.5348`).
   - Strict load via `casmi.omni.train.load_kinetics`: `180/180` tensors loaded (`dropped=[]`, `fresh=[]`).
2. **Guarded E180 Condition Pool (`wpack2_p128_guarded`, `cohort_sha256: 9d905f2a...`):**
   - Drawn strictly from overlaid `pack.s_role` (`786,782` singly-charged `enveda-180` `timstof` `ROLE_TRAIN` spectra), hard-asserted `0` overlap against `guard_rows.npy` and V3 `copy_guard blocked_roots`.
3. **Target Subset (`eligible.npy` + `rows.npy`, `1,429,378` structures x `2` conditions = `2,858,756` acquisitions, `K=96`):**
   - 100% of all unheld `prior_np` structures (`355,088` NPs: `236,042` B0 + `99,694` B1 + `19,352` B2) + 100% of unheld heavy Bucket-2 non-NPs (`74,290`) + `700,000` B0 + `300,000` B1 uniformly sampled non-NPs.
   - Hard-asserted `0` overlap against `pack.prior_held` (`57,957` rows) and `guard_keys.parquet`.
   - Fits in `~3.2 GiB` total disk (`~1.55 GiB` compact `c_ion_*`) so the entire synthetic store stays warm in OS page cache during training!
4. **Monoisotopic Kinetic Emission (default, `--with-isotopes` off):**
   - Adversarial physics review caught that `wdata.py::synth_peaks` applies independent `Gumbel(0, 1)` draws + independent template `t_err` per ion, which would corrupt coupled `(M, M+1, M+2)` isotope intensity ratios, parent/satellite ordering (~17% `M+1 > M` inversions), and relative mass calibration, while `MERGE_PPM = 10` would smear `13C` vs `+H` (`4.47 mDa`) above `447 Da`.
   - Monoisotopic `v4-mle` stepped-CE Arrhenius kinetics (`K=96`, capturing `>99%` kinetic mass) preserves exact physical mass calibration and fragment intensity ordering on synthetic rows, while measured lossless scans + `drop_iso` teach true isotope patterns cleanly.
5. **Writer Recipe (`analog_v3_synth`, 12,000 steps from scratch, `4 x 3,000` slices <= 15m):**
   - `steps = 12000`, `schedule = "cosine"`, `lr = 0.0003`, `muon_lr = 0.005`, `warmup = 500`, `min_lr_frac = 0.1`, `weight_decay = 0.01`, `muon_wd = 0.05`, `optimizer = "normuon"`, `ema_steps = 500`, `eval_every = 3000`, `log_every = 100`, `workers = 3`, `synth = "data/tmp/writer_analog_20261124/synth_v4_clean"`, `np_share = 0.85`, `holdout = ""` (enforced via signed `wpack2_p128_guarded/fit_guard.json`), `lossless = true`, `context = 4`, `analog_store = "data/tmp/writer_analog_20261124/analog_store_v4_clean"`, `seed = 0`, with self-key-excluded near-mass `+-30 Da` hard-negative distractors on `synth` context slots (`wdata.py`).

### Pre-Registered Predictions and Probabilities

Before any `synth_v4_clean` or `analog_v3_synth` GPU step (baselines: `lossless_s0` 9k w/ `synth2`, and `analog_v2_clean` 12k w/ `synth=""`):
- **`np500` DB same-formula MRR@25 (`lossless_s0` `.4049`, `analog_v2_clean` `.3832` mixed / `.3591` blind):**
  - Predicted `analog_v3_synth` `blind` **`.405–.425`** (recovering the full `-.0458` synthetic gap + `v4-mle` kinetic fidelity upgrade over legacy `fwd-v2`, `P(>= .405) = 0.80`).
  - Predicted `analog_v3_synth` `analog_mixed` **`.435–.460`** (`+.030 to +.055` over `lossless_s0`, `+.052 to +.077` over `analog_v2_clean`, `P(>= .430) = 0.75`, `P(> lossless_s0) = 0.90`), with `mixed - blind >= +.020` and `mixed - placebo >= +.020` (`P = 0.85`) and `top30 < 0.05 SD` (`P = 0.90`).
  - On `Tani < 0.3` unmeasured scaffolds (`analog_v2_clean` `.2513` vs `lossless_s0` `.3090`), predicted `>= .310–.335` (`P(> lossless_s0) = 0.80`).
- **`clean_z` RR@25 (`lossless_s0` `.4188` all / `.2695` `z_np`; `analog_v2_clean` `.4414` all / `.2690` `z_np`):**
  - Predicted `analog_v3_synth` `analog_mixed` **`.455–.478`** all (`+.036 to +.059` over `lossless_s0`, `+.014 to +.037` over `analog_v2_clean`, `P(> analog_v2_clean) = 0.80`), `z_np` **`.290–.318`** (`+.020 to +.048` over both baselines, `P(>= .285) = 0.80`).
- **S1 `own.rr.sel` @ 12k (`lossless_s0` `.6935`, `analog_v2_clean` `.7152`):** predicted **`.722–.740`** (`P(> analog_v2_clean) = 0.75`).
- **`boardw +2q` (`lossless_s0` `.7616`, `analog_v2_clean` `.7509`):** predicted **`.764–.776`** (full recovery of `pub/C2` `-.0230` + analog lift, `P(> lossless_s0) = 0.80`).
- **`H1` (`lossless_s0` `.1891` fused / `.0286` Top-1; `analog_v2_clean` `.1984` fused / `.0762` Top-1):** predicted fused **`.195–.210`**, Top-1 **`.070–.095`**, `top30 < 0.01 SD` (`P(> lossless_s0) = 0.85`).
- **Stage 2 Clean C3 De Novo Generation (`w = 0.0`, `draws = 512`, canonical rescore vs DB decoys excluding truth):**
  - **`np500` C3 (`lossless_s0` `r@25 .1980`, C3 MRR@25 `.0815`; `analog_v2_clean` `r@25 .2000`, C3 MRR@25 `.0911`):** predicted `analog_mixed` `r@25` **`.240–.285`** (`+.040 to +.085`, `P(>= .235) = 0.75`), C3 MRR@25 **`.108–.135`** (`P(> analog_v2_clean) = 0.85`).
  - **`clean_z` C3 (`lossless_s0` `r@25 .0786`, C3 MRR@25 `.0167`; `analog_v2_clean` `r@25 .1016`, C3 MRR@25 `.0316`, `z_np` PMI `.0282`):** predicted `analog_mixed` `r@25` **`.115–.145`**, C3 MRR@25 **`.036–.050`**, `z_np` PMI C3 MRR@25 **`.030–.042`** (`P(> analog_v2_clean) = 0.75`).

### Compute, Memory, and Analytic Minimum Estimates

- **GPU synthetic build (`build_synth_v4_clean.py`, `1,429,378` structures x `2` conds = `2.86M` acquisitions, `--memory-max 8G --vram 12 --cpus 4`, `--flush-hold 1_000_000`):**
  - `v4-mle` (`d=256`, `pair_budget=1.2M`) runs ~3–5k structures/s on 5090 -> analytic minimum `~5–8 min` GPU + ~2 min cold compile/compaction (`~10–14 min` total, 1–2 slices at `--minutes 12`, `--time-limit 16m`).
  - Peak host anon RSS: ~4–5 GiB base + ~1.3 GiB flush peak = **~5.5–6.5 GiB** (`8G` cap). Peak VRAM: **~6–8 GiB** (`12G` cap). Disk: **~3.2 GiB** total (`~1.55 GiB` compact `c_ion_*`).
- **GPU training (`analog_v3_synth`, `12,000` steps in `4 x 3,000`-step slices, `--memory-max 9G --vram 23 --cpus 4`, `17m` limit, `--minutes 14`):**
  - With `SYNTH_BUCKETS` (`sources=2`, 144/80/40 rows/batch vs `BUCKETS` `sources=1` in `analog_v2_clean`), `analog_s0` measured `5.5–5.6 steps/s`, `6.7–6.8 GiB` anon, `22.2 GiB` VRAM, `83–90%` GPU busy -> analytic minimum `~9.5–10.5 min` per warm 3,000-step slice (`<= 15m` limit).
- **GPU 5-panel scoring (4 single-mode leases, `20m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~12–16 min` each (`2.7–2.9 GiB` anon, `2.85 GiB` VRAM).
- **GPU Stage 2 C3 de novo decode (`--q-batch 2`, `compact_cross=True`, 6 leases, `18m`, `--memory-max 3G --vram 7 --cpus 2`):** `~8–12 min` each (`2.1 GiB` anon, `4.8–5.2 GiB` VRAM — `7G` VRAM allows 3–4 concurrent leases!).
- **GPU Stage 2 C3 canonical rescore (1 lease, `8m`, `--memory-max 3500M --vram 4 --cpus 2`):** `~70 s` (`1.6 GiB` anon, `2.6 GiB` VRAM).
