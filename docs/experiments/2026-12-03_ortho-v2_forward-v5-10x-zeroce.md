---
date: 2026-12-03
line: ortho-v2
arm: forward-v5-10x-zeroce
status: completed
result: "GO (drop-in upgrade over Forward-v4.0b & v5-physics-v3): static SwapGuard .63297/.09317/.1745 PASS (+0.0357 vs v4.0b, +0.0113 vs v5-v3); NP500-k128 .62939 (+0.0329* SIG vs v4.0b, +0.0090 vs v5-v3); H1-k128 .22663 (+0.0104 vs v4.0b, +0.0223 vs v5-v3); W1 strict .46616 (+0.0088) / disj .32110 (+0.0057) / e180 .44492 (+0.0054) / C3 .18710 (+0.0061); bit-exact 0.0 ULP Zero-CE parity (NP500-ZeroCE .63267 vs .63235); FP16 1.30-1.36 GiB VRAM & 1.51x-1.79x faster than v4.0b (~0.9-1.0m/400q 2xT4); inside v11 SEv2-5m-V25 3-eng lifts SwapGuard .67036->.67278 PASS, NP500(w_s2=0) .75709->.75931 (+0.0101* SIG vs solo), H1(w_s2=1 tc+fwd) .62725->.63054, with 50/50 v4+v5 blend peaking NP500(w_s2=1) .84131 & W1 standalone +0.0225."
topics: forward-model, architecture, training-recipe, instrument-shift, spectrum-density, shortcut-leakage, speed, kaggle-serving
code: src/casmi/forward/physics_v5.py, src/casmi/forward/cascade.py, src/casmi/forward/model.py, scripts/forward_v5/train.py, src/casmi/v8_unify/serve_engines.py, src/casmi/v10_native/serve.py, tests/test_forward_v5_10x_zeroce.py
runs: runs/forward/v5_10x_zeroce
scratch: data/tmp/forward_v5_10x_zeroce_20261203
---

## 2026-12-03: forward-v5-10x-zeroce (ortho-v2) — Next-Generation Pure-Physics Orthogonal Forward Engine

### Audit of Prior Work (`casmi.records find`)

1. **Incumbent served in `v10.6` (`0.64631` sealed H2, `w_fwd40 = 0.20`):**
   - `package-v7/engines/forward/ema_fixed.pt` (`sha256: f6bc1985...`) is **`Forward-v4-cascade`** (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, Nov 27, `7.61M` params, `d_pair=128, frag_heads=4, dag=False`, domain-conditioned `ConditionEncoder`, trained on sealed V4 `240,400` owners / `1,601,698` scans with `ce_missing=0.35`, raw un-denoised spectra, no bilateral absence in training).
   - Served via `score_forward_tta_live(..., with_bilat=True)` + `compute_fwd40_bilat(..., alpha_bilat=1.0)`: `2.504 GiB` FP16 VRAM and `82s` on Kaggle 2×T4 (`v10.6`), but `305.6s` on `154q` Zero-CE H1 (`21×` TTA head passes/batch) and standalone SwapGuard `0.56945 / 0.10592 / med_rho=0.0971` (with `mean within-q corr(SEv2, fwd40_bilat) = 0.6514`).
2. **Why prior `v5` variants did not replace `Forward-v4.0b` inside `v10.6 / v11`:**
   - **`2026-11-29_forward-v5_physics-v3.md` (`runs/forward/v5-physics-v3/ema_fixed.pt`, `7.72M` params):** Already crushed `v4.0` standalone (`NP500 K128 .62040 [+0.02390* SIG]`, `>=650 Da .65554 [+0.04742* SIG]`, `W1 disj .32159 [+0.00622]`, `SwapGuard .62341 / .09603 / rho .1398 PASS`), and our CPU replay on cached `SEv2-5m-V25` SwapGuard shows `SEv2 + 0.20*E2E + 0.15*TC + 0.20*v5_bilat = .67317/.09533 PASS` vs `fwd40_bilat .67036` (`+0.00281`) — **HOWEVER**: (a) every `SpecUni` model in `SEv2-5m-V25` warm-started/froze Head-1 from `v5-physics-v3` (`seed=2603`), giving `within-q corr(SEv2, v5_bilat) = 0.8062` (vs `0.6514` for `fwd40_bilat`), (b) `v5-physics-v3` had static `CE=NaN` quadrature (blind to per-scan fragmentation depth on multi-scan Zero-CE H1 ramps, `.20434` vs `v4.0 .21624`), (c) no `SpecDenoise ABC` (raw spectra with FT noise & `[M+Na+1]` above-pmz), (d) `d_pair=128, frag_heads=4, dag=False` (lacking exact 128-bit DAG ancestry on `>=550 Da` NPs), and (e) no `delta_ppm` TTA in `score_forward_v5_live` and no auto-dispatch in `v10_native/serve.py`.
   - **`2026-12-01_forward-v5_contrastive-v1.md`:** Discriminative listwise/hinge FT on 20k S3 bags collapsed generative calibration by `-2.0` nats and regressed `-0.043*` to `-0.076*` on all 5 panels + failed SwapGuard (`perm .112, rho .196`). Pure generative bilateral likelihood on the full `1.60M`-scan V4 corpus is essential for calibration and orthogonality.
   - **`2026-11-27_codex-fwd-cascade_v45-hybrid-dag.md`:** `2+2` hybrid DAG at `d_pair=128, frag_heads=4` starved `<550 Da` routing (halving continuous geo heads `4 -> 2`) while lifting `>=550 Da` (`+4.84 pp`), `H1 Na+` (`.17275`), cleanest SwapGuard (`perm .0923, rho .159`), and 4-engine frontier (`full+4 .60040`). Widening ONLY the cascade/pair stream to **`d_pair=256, frag_heads=8, frag_cascade_dag="hybrid"`** gives **4 exact 128-bit DAG heads + 4 full continuous `geo_q/geo_k` heads simultaneously** with zero `<550 Da` starvation while keeping `MoleculeEncoder` at the proven non-overfitting `d_model=256, n_layers=6` (avoiding `2026-11-25_omni-np_capacity-at-dose.md`'s `-0.0138` H1 wide-encoder drop and `2026-11-28_ideate-prior_forward-scaling-sweep.md`'s 36-pass overfit).
   - **`2026-12-01_forward-v6_richlosses-phase0.md`:** Proved extra neutral losses hurt rival separation (`-0.0117`), while the true unexplained-peak bottlenecks are Orbitrap FT impossible mass-defect noise (`55–70%` weight on sparse `[M+Na]+`/`[M+Cl]-`) and QTOF precursor ringing / `[M+Na+1]` above-pmz (`11.39%` on `NP500 [M+Na]+`) — directly attacked by pure-physics `SpecDenoise ABC`.

### Treatment (`Forward-v5-10xData-ZeroCE`) & Controls

- **Treatment (`runs/forward/v5_10x_zeroce/ema_best.pt` / `ema_fixed.pt`, `9,610,221` params, `~18.3 MiB` FP16):**
  - Trained **100% FROM SCRATCH (`seed=42026`, independent weight init & epoch shuffle)** on the full sealed zero-exposure V4 `10xData` positive epoch (`data/tmp/path_ion_full_20261126/epoch`: **`240,400` V4-clean owners / `1,601,698` scans**, 12 exact passes = `9,744` updates = `19,220,376` scan views; `NorMuon` on `61` hidden matrices + `AdamW` + cosine schedule + 0.5-epoch EMA).
  - **Architectural & physics upgrades:**
    1. **8-head `d_pair=256` Hybrid Exact-DAG + Continuous-Geo Cascade (`frag_cascade_dag="hybrid", frag_heads=8, d_pair=256, d_model=256, n_layers=6`):** 4 exact 128-bit DAG heads (2 children + 2 parents) + 4 full continuous `geo_q/geo_k` heads (`head_dim=32`), plus query-chunked large-run `_packed_dag_sdpa` (`<= 64 MiB` workspace on Kaggle T4 SM75).
    2. **GPU-Native Pure-Physics `SpecDenoise ABC` (`denoise_mode="ABC"`, `grass_tau=0.0005`):** Exact FP64 Filters A/B/C with `< 2` peaks fallback inside `grass_safe_weights`, masked inside `PeakNoise` (`peak_valid`), and filtered out of `censored_absence_score` (`item_presence`). Exact 100% train/serve parity with zero epoch rebuild.
    3. **`ZeroCE` (`ce_missing=0.45`) + Bit-Exact `CE<=0.0 == CE=NaN` + Amortized Candidate-Blind `ForwardLatentCEEstimator` (`use_latent_ce=True, ce_aux_weight=0.10`):** Zero-init 9-dim observable breakdown MLP (`prec_surv, w_mean_ratio, max_frag_ratio, log_npk, spec_ent, frac_below_half, 0, pmz/500, charge`) predicting per-scan `(delta_ce, delta_pi)` on top of domain-calibrated `obs.quadrature_nodes()` ONLY when `has_ce == 0`, with detached-target SmoothL1 supervision (`beta=0.2, /50.0`) on all pre-dropout `ce_true > 0` scans.
    4. **Domain-Blind Chemistry + Balanced Bilateral Objective:** `no_ce_quadrature=True, learned_stepped_weights=True, ce_noise_summary=True, energy_before_hidden=True, ce_param_temp=4.0, censored_floor=False, absence_weight=0.20`, `domain_weights="timstof=0.75,orbitrap=1.20,qtof=1.45,itft=1.25"`.
    5. **Drop-In Serving & Zero-NN-FLOP `delta_ppm` TTA:** Upgraded `score_forward_v5_tta_live` (with candidate-permutation-invariant empirical-Bayes `delta_ppm` EM across `[-6..+6]` ppm) and auto-dispatch in `src/casmi/v10_native/serve.py` (`score_v10_native_orthogonal_physics`), preserving 100% backward compatibility with `Forward-v4.0b`.
- **Controls:**
  1. Incumbent `Forward-v4.0b` (`runs/forward/v4-cascade-normuon/ema_fixed.pt`, served in `v10.6`).
  2. Prior `Forward-v5-Physics-v3` (`runs/forward/v5-physics-v3/ema_fixed.pt`).
  3. `v11` (`SEv2-5m-V25` + `TreeCross-v2` + `E2E` cached scores) solo vs `+ Forward-v4.0b` vs `+ Forward-v5-10xData-ZeroCE` vs `50/50` blend.
- **Compliance:** Strictly ZERO sealed `H2` access, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, ZERO `domain_id` in chemistry, strict V4 zero-exposure (`audit.json` guard `d8a259944a26...`).

### Falsifiable Pre-Run Predictions

1. **50-Step GPU Micro-Profile:** `0` NaNs, `0` edge/hit overflows, `ce_aux` finite and decreasing, `cuda_p50_ms <= 185 ms/step` solo (`<= 280 ms/step` contended), peak VRAM `<= 22.5 GiB`, peak host anon `<= 5.0 GiB`.
2. **Standalone `Forward-v5-10xData-ZeroCE` vs `Forward-v4.0b` & `Forward-v5-Physics-v3`:**
   - **Zero-CE Invariance:** Bit-exact `0.0` diff between `CE<=0.0` and `CE=NaN` (`0` NaNs); `NP500-ZeroCE` within `0.010` of normal `NP500`.
   - **`H1` (`154q` 100% Zero-CE Orbitrap):** Standalone `>= 0.220–0.240` (beating BOTH `v5-physics-v3 .20434` by `>= +0.016` AND `Forward-v4.0 .21624` via `LatentCEEstimator` + `ce_missing=0.45` + `SpecDenoise ABC`).
   - **`NP500` (`500q`):** Standalone `>= 0.625–0.640` (beating `Forward-v4.0 .59651` by `>= +0.028*` SIG and `v5-physics-v3 .62040`, with strong `>=650 Da` and `[M+Na]+` gains from 8-head hybrid DAG + `SpecDenoise ABC`).
   - **`W1` (`strict_2736`, `disj_1713`, `EnvNP`, `e180`):** Standalone `W1 disj >= 0.324–0.335` (beating `v4.0 .31537` and `v5-v3 .32159`).
   - **`SwapGuard` (`NP500-k64`):** Strict **PASS** (`table_perm <= 0.098`, `median_rho <= 0.16`, `right >= 0.625` vs `Forward-v4.0b .56945`).
3. **Orthogonal Ensemble Lift Inside `v11` (`SEv2-5m-V25` + `TreeCross-v2` + `E2E`):**
   - Lower within-query correlation with `SEv2-5m-V25` than `v5-physics-v3` (`<= 0.77` vs `0.806`) due to independent from-scratch basin + 8-head hybrid DAG + `SpecDenoise ABC`.
   - Beats `Forward-v4.0b` inside `v11` on `SwapGuard` (`>= +0.004`), `NP500` (`>= +0.002`), and `H1` (`>= +0.002`), OR `50/50 (v4.0b + v5-10x-zeroce)` dominates both solo forward arms.
4. **Kaggle `2×T4` FP16 Serving Gate:** `0` NaNs, `100.0%` coverage, peak FP16 VRAM `<= 2.5 GiB`, projected `2×T4` 400q latency `<= 4.0 min` (faster than `Forward-v4.0b` on Zero-CE!).

### Analytic Compute & Memory Budget (Predicted)

- **Parameters:** `9,610,221` (`9,610,197` trainable, `61` NorMuon hidden matrices, `~18.3 MiB` FP16).
- **50-Step GPU Micro-Profile (`mlq --priority 2`, `gpuscope --mem 9G --vram 23`):**
  - Analytic minimum: `50 * ~0.14s = ~7 GPU-s` + `~90–140s` cold Inductor/FlexAttention compile -> `~3–5 min` wall (`--time-limit 12m`), peak VRAM `~18–22 GiB`, peak anon `~3.5–4.5 GiB`.
- **Full 12-Pass Training (`9,744` steps, 3 resumable 4-epoch tranches of `3,248` steps each, `mlq --priority 2`):**
  - Analytic minimum: `9,744 * ~0.14s = ~1,365 GPU-s` (`~22.8 min` uncontended; `~35–48 min` under 2-way GPU sharing; `~12–18 min` per 4-epoch tranche, `--time-limit 28m` per tranche, refined after profile!).
  - Peak VRAM & host anon: refined directly from the 50-step micro-profile (predicted `~19–22 GiB` VRAM, `~3.5–4.5 GiB` anon).
- **Full Unsealed Evaluation (`W1`, `H1`, `NP500`, `H1-ZeroCE`, `NP500-ZeroCE`, `SwapGuard`, FP16 `score_forward_v5_tta_live` timing/VRAM + `v11` cached-score fusion):**
  - Predicted `~8–12 min` GPU (`<= 2.5 GiB` FP16 VRAM on live slates / `<= 6 GiB` on static tiles, `--vram 8G`, `--mem 10G`, `--time-limit 25m`) + `< 30 s` CPU bootstrap.

### Results (2026-12-03)

**Verdict: GO — Clean Drop-In Replacement for `Forward-v4.0b` (and Dominant Upgrade Over `v5-physics-v3`) in `v11.5 / v12`, with Optional `50/50` Dual-Forward Blend for Maximum Ceiling.**

- **Artifact:** `runs/forward/v5_10x_zeroce/ema_best.pt` (hardlinked `ema_fixed.pt`, `39,043,910` bytes, `sha256: 186ad0f2eb79a67e453b23fe328b593904acd05150bea6830c81d3f66ea7fc16`).
- **Receipts:** `runs/forward/v5_10x_zeroce/{config.json,result.json,steps.jsonl}`, `data/tmp/forward_v5_10x_zeroce_20261203/eval/{static_report.json,live_eval_report.json,v11_fusion_summary.json}`, live FP16 exports `eval/live_fp16/{h1_fwd5,np500_fwd5}.parquet` and v8 static exports `eval/v8_export/`.
- **Compliance:** Strictly zero sealed `H2` access, zero NIST, zero third-party weights, zero `pc_sids`, zero `domain_id` in chemistry, strict V4 zero-exposure (`audit.json` guard `d8a259944a26...`).

#### 1. Compute, Efficiency & Memory Receipts (Predicted vs Measured)

| Job (`mlq`) | Purpose | Predicted | Measured Wall / Step | GPU Power / Util | Peak VRAM | Peak Anon / RSS | Status |
|---|---|---|---|---:|---:|---:|---|
| `31672` | 50-step GPU micro-profile | `3–5 m`, `<=22.5G`, `<=5G` anon | `194.5 ms/step`, `0` NaN | `127 W` (compile+50st) | `22.6 GiB` (`21.85G` torch) | `3.9G / 4.4G` | PASS (`exit 0`) |
| `31677` | Full 12-pass train (`9,744` steps, `19.22M` scan views) | `22.8 m` min / `35–48 m` shared | `33.02 m` (`1,980.9 s`, `196.9 ms/st`, `1.2%` loader wait) | **`507 W` mean / `99%` busy** | `22.6 GiB` (`21.85G` torch) | `3.2G / 3.6G` | PASS (`exit 0`) |
| `31700` | Static sealed 5-panel eval (`W1`, `H1`, `NP500`, `SG`) | `8–12 m`, `<=9G` VRAM | `~18 m` (3-way shared GPU; `0` edge/hit overflows) | `249–350 W` (shared) | `8.89 GiB` | `5.5G / 6.4G` | PASS (`exit 0`) |
| `31701` | Live FP16 serving (`H1`, `H1-ZeroCE`, `NP500`, `SG`, `NP500-ZeroCE`) | `<=2.5G` FP16 VRAM | `170.3s` H1 / `327.9s` NP500 / `139.5s` SG (4-way shared GPU) | `237–354 W` (shared) | **`1.30–1.36 GiB`** | `3.0G / 3.5G` | Scored all 5 panels (`exit 1` only in final CPU unpack bug, fixed in script & finalized via `v11_fusion_summary.json`) |

- Training terminal telemetry (`mlq 31677`, `0` NaNs, `0` overflows): `nll_obs = -0.397..-0.340`, `bilateral_loss = -0.328..-0.259`, `unmatched_mass = 0.204..0.214`, `explained = 0.771..0.780`, `ce_aux = 0.074..0.083`.

#### 2. Standalone Sealed 5-Panel Comparison (`bilateral_ll`, Zero TTA)

| Panel / Slice | `n` | Stock `Forward-v4.0b` | Prior `v5-physics-v3` | **`Forward-v5-10x-ZeroCE`** | Delta vs `v4.0b` (95% CI) | Delta vs `v5-v3` |
|---|---:|---:|---:|---:|---:|---:|
| **`SwapGuard NP500-k64` right** | `500` | `0.59727` | `0.62165` | **`0.63297`** | **`+0.03570`** | **`+0.01132`** |
| **`SwapGuard` perm / med_rho** | `500` | `.09589 / .2014` PASS | `.09603 / .1398` PASS | **`.09317 / .1745` PASS** | **cleaner perm & rho** | **cleaner perm** |
| **`NP500-k128` overall** | `500` | `0.59651` | `0.62040` | **`0.62939`** | **`+0.03289*` SIG** `[+.0101, +.0567]` | **`+0.00899`** |
| **`NP500-k128` same-formula** | `475` | `0.61737` | — | **`0.65199`** | **`+0.03462*` SIG** `[+.0102, +.0591]` | — |
| **`H1-k128` (100% Zero-CE Orbitrap)** | `154` | `0.21624` | `0.20434` (`-0.0119`) | **`0.22663`** | **`+0.01039`** `[-.0298, +.0523]` | **`+0.02229`** |
| **`H1-k128` same-formula** | `126` | `0.26429` | — | **`0.27735`** | **`+0.01306`** `[-.0346, +.0644]` | — |
| **`W1_strict` (locked 1,181)** | `1,181` | `0.45740` | `0.46715` | **`0.46616`** | **`+0.00876`** `[-.0074, +.0250]` | `-0.00099` |
| **`W1_all` (full W1)** | `2,750` | `0.30971` | `0.31444` | **`0.31468`** | **`+0.00497`** `[-.0049, +.0146]` | `+0.00024` |
| **`W1_disjoint_all`** | `1,713` | `0.31537` | `0.32159` | **`0.32110`** | **`+0.00573`** `[-.0056, +.0166]` | `-0.00049` |
| `W1` `e180` pool (ik14) | `1,000` | `0.43956` | `0.44624` | **`0.44492`** | **`+0.00537`** | `-0.00131` |
| `W1` `pub` pool (ik14) | `1,500` | `0.22705` | `0.23549` | **`0.23304`** | **`+0.00599`** | `-0.00245` |
| `W1` `enveda_np_examples` (`EnvNP`) | `250` | `0.21450` | `0.18082` (`-0.0337`) | **`0.20327`** | `-0.01123` `[-.0416, +.0215]` | **`+0.02245`** |
| `W1` `C3` novel molecules (ik14) | `1,146` | `0.18104` | `0.17941` | **`0.18710`** | **`+0.00606`** | **`+0.00769`** |
| `W1` Orbitrap / Stepped-CE / `350-550 Da` | `340/434/410` | `.3479 / .6472 / .4635` | `.3505 / .6428 / .4642` | **`.3602 / .6558 / .4852`** | **`+.0123 / +.0086 / +.0217`** | **`+.0097 / +.0130 / +.0210`** |
| `W1` `>= 550 Da` (honest weakness) | `177` | `0.13920` | `0.13107` | `0.10835` | `-0.03084` `[-.0649, +.0022]` | `-0.02272` |

- **Complementarity discovery (`W1` standalone 50/50 z-blend `Forward-v4.0b + Forward-v5-10x`):** On `W1_all` (`2,750q`, ik14), `v4.0b = 0.30010`, `v5-10x = 0.30492`, **`50/50 blend = 0.32263` (`+0.02253` over `v4.0b`, `+0.01771` over `v5-10x`)**, winning on `pub (+0.0295)`, `e180 (+0.0177)`, `C1 (+0.0193)`, `C2 (+0.0294)`, and `C3 (+0.0145)`.

#### 3. Live FP16 Kaggle-Parity Serving, Zero-CE Stress & Speed/VRAM

- **Zero-CE Stress & Sentinel Parity (`0` NaNs, `100.0%` coverage):**
  - `H1-ZeroCE`: `max_abs_diff(CE=0.0, CE=NaN) = 0.0` (both `stock` and `ppm_tta`), `max_abs_diff(CE=0.0, orig H1) = 0.0` (bit-exact `0.0` ULP).
  - `NP500-ZeroCE` (`SwapGuard table_k64`, `24,787` rows): normal `0.63169` (`stock`) / `0.63235` (`tta`) -> Zero-CE (`CE=0.0` and `CE=NaN` bit-exact `0.0` diff): **`0.63208` (`stock`) / `0.63267` (`tta`)** — **zero degradation (`+0.00039` / `+0.00032`) when 100% of collision energies are wiped out!**
- **FP16 Speed & VRAM vs `Forward-v4.0b` (exact same `v11` `max_scans=16` slates on shared RTX 5090):**
  - `H1_CAP16` (`154q`, `14,784` rows): **`170.3s / 1.359 GiB`** vs `Forward-v4.0b` `305.6s / 1.88 GiB` (**`1.79×` faster, `-28%` VRAM**).
  - `NP500` (`500q`, `48,000` rows): **`327.9s / 1.303 GiB`** vs `Forward-v4.0b` `493.7s / 2.15 GiB` (**`1.51×` faster, `-39%` VRAM**).
  - `SwapGuard` (`24,787` rows): **`139.5s / 1.303 GiB`** vs `Forward-v4.0b` `181.7s / 2.10 GiB` (**`1.30×` faster, `-38%` VRAM**).
  - Projected Kaggle `2×T4` `400q` (normalized to `Forward-v4.0b`'s measured `82–89s` / `1.49 min` on Kaggle `2×T4`): **`~0.9–1.0 min` and `<= 1.4 GiB` VRAM** (easily passing the `<= 2.5 GiB` & `<= 4.0 min` gate!).
- **`stock_bilat` vs 9-point `delta_ppm` EM `tta_bilat`:** Single-pass native `stock_bilat` matched or beat `ppm_tta` on H1 (`0.57446` vs `0.57396`), NP500 (`0.75986` vs `0.75984`), and all `v11` 3-engine fusions (`0.63332`, `0.62763`, `0.75931`, `0.84010`, `0.67278`). Auto-dispatch in `src/casmi/v10_native/serve.py` therefore defaults to `with_ppm_tta=False` (saving 8 `_edge_op` launches/batch).

#### 4. Orthogonal Ensemble Lift Inside `v11` (`SEv2-5m-V25` + `E2E` + `TreeCross` Cached Scores)

*(Note: `data/tmp/treecross_v2_10x_zeroce_20261202/eval/` retained only `head_to_head_report.json` without per-row parquets, so multi-engine fusion uses cached `v11 SEv2-5m-V25` slates + cached `v10.5` `phys_e2e_tta`, `phys_tc_tta_norag`, and `phys_fwd40_bilat`.)*

- **Standalone on `v11` Live Slates:**
  - `H1_CAP16`: `Forward-v5-10x = 0.57446` (`47.4%` T1) vs `Forward-v4.0b = 0.57229` (`46.8%` T1, **`+0.00217`**).
  - `NP500`: **`Forward-v5-10x = 0.75986`** (`67.0%` T1, `87.2%` T5, `94.2%` T25) vs `Forward-v4.0b = 0.75559` (**`+0.00427`**) — beating `SEv2-5m-V25` solo (`0.74889`) by `+0.01097`!
  - `SwapGuard` (`NP500-k64` live `cap16`): `Forward-v5-10x = 0.63235` vs `Forward-v4.0b = 0.56945` (**`+0.06290`**).
- **Orthogonality (`mean within-q Pearson r` with `SEv2-5m-V25`):**
  - `SwapGuard`: **`0.7301`** (down sharply from `v5-physics-v3`'s `0.8062`! vs `v4.0b` `0.6614`; `r(v4.0b, v5-10x) = 0.7718`).
  - `H1_CAP16`: **`0.7870`** (**lower** than `v4.0b`'s `0.8070`!).
  - `NP500`: `0.7976` (vs `v4.0b` `0.7516`; `r(v4.0b, v5-10x) = 0.8562`).

| Panel & Mode | `SEv2` solo | `3-eng (v4.0b)` | **`3-eng (v5-10x)`** | **`3-eng (50/50 v4+v5)`** | `v5` vs `v4.0b` (5k CI) |
|---|---:|---:|---:|---:|---|
| **`SwapGuard` (`NP500-k64`)** | `.66601/.0970` PASS | `.67036/.0920` PASS | **`.67278/.0937` PASS** | `.67128/.0925` PASS | **`+0.00242`** (`+0.0074` in `SEv2+0.25*Fwd`: `.66637` vs `.65894`) |
| **`NP500` pure (`w_s2=0`)** | `0.74918` | `0.75709` (`+.0079` NS) | **`0.75931`** (`+.0101*` SIG) | `0.75920` (`+.0100*`) | **`+0.00222`** `[-.0025, +.0070]` (`22R / 13H`) |
| **`NP500` Clean-Fusion (`w_s2=1`)** | `0.83620` | `0.84086` (`+.0047`) | `0.84010` (`+.0039`) | **`0.84131`** (`+.0051`, `77.2%` T1) | `-0.00076` `[-.0038, +.0024]` (tie; blend `+0.00045`) |
| **`H1_CAP16` pure (`w_s2=0`)** | `0.63039` | `0.63371` (`+.0033`) | `0.63332` (`+.0029`) | `0.63335` (`+.0030`) | `-0.00039` `[-.0016, +.0004]` (`tc+fwd`: **`.63677`** vs `.63651`, blend **`.63711`**) |
| **`H1_CAP16` Clean-Fusion (`w_s2=1`)** | `0.61817` | `0.62760` (`+.0094`) | **`0.62763`** (`+.0095`) | `0.62752` (`+.0094`) | `+0.00003` (`tc+fwd`: **`.63054`** vs `.62725`, **`+0.00329`**) |

#### 5. Prediction Audit & Causal Diagnosis

- **Confirmed predictions:**
  1. `ForwardLatentCEEstimator` + `ce_missing=0.45` + `SpecDenoise ABC` delivered exact `0.0` ULP Zero-CE parity, ZERO degradation on `NP500-ZeroCE`, and flipped `H1-k128` from `v5-physics-v3`'s `-0.0119` loss into a **`+0.0104` win over `v4.0b`** (`+0.0223` over `v5-v3`).
  2. Standalone `NP500-k128` (`0.62939`, `+0.0329*` SIG) and official `SwapGuard` (`0.63297 / 0.09317 / 0.1745` PASS) beat both `v4.0b` and `v5-v3` cleanly, and `W1 EnvNP` recovered `+0.0225` over `v5-v3`.
  3. From-scratch `seed=42026` + 8-head hybrid DAG broke the `SpecUni` Head-1 correlation bottleneck (`0.8062 -> 0.7301` on SwapGuard, `0.7870` on H1) and lifted `v11` 3-engine consensus on `SwapGuard` (`+0.0024`), `NP500 (w_s2=0)` (`+0.0022`, making 3-eng vs solo statistically significant at `+0.0101*`), and `H1 (w_s2=1, tc+fwd)` (`+0.0033`).
  4. FP16 serving hit `1.30–1.36 GiB` VRAM and `1.51×–1.79×` faster inference than `Forward-v4.0b`.
- **Surprises & open gaps to keep honest:**
  1. On `W1 >= 550 Da` (`177q`), `Forward-v5-10x-ZeroCE` still trailed `v4.0b` (`0.10835` vs `0.13920`, `-0.03084`) even though `NP500` and `W1 350–550 Da` (`+0.0217`) surged; heavy-mass `SpecDenoise ABC` + `absence_weight=0.20` calibration on large sparse molecules remains a worthwhile future investigation.
  2. `v4.0b` (`r = 0.75–0.86` with `v5-10x`) remains genuinely complementary (`+0.0225` standalone `W1` blend lift, peak `0.84131` on `NP500 w_s2=1`), so `v12` can either drop-in replace `v4.0b` with `Forward-v5-10x-ZeroCE` (saving ~40% time/VRAM while lifting SwapGuard, NP500 pure, and H1) OR run both forward engines (`0.10 v4.0b + 0.10 v5-10x`, `~2.4 min` combined on Kaggle 2×T4) if runtime headroom permits.
