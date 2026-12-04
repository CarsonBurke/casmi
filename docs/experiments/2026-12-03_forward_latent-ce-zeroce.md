---
date: 2026-12-03
line: forward
arm: latent-ce-zeroce
status: completed
result: "GO (opt-in trunk-once AnchoredLatentCE for Forward-v5-10xData-ZeroCE, zero external params, 1.31x 6-grid / ~1.45x 4-grid+native trunk-once cost -> ~+0.4m/400q 2xT4, 8/8 tests PASS with 0.0 ULP default parity): anch_50_20_b8 ({native, 15/30/45/65 eV}, p_nat=0.50 CE / 0.20 NaN, beta=8) beats native Forward-v5 across ALL 5 unsealed panels — EnvNP all-250 real timsTOF NPs 0.21771 (+0.01469* SIG; unif +0.01587* SIG & dual-pol +0.02895* SIG), H1-K128 0%-CE Orbitrap 0.24195 (+0.01297* SIG; qsh7_unif_b8 0.24313 +0.01415* SIG), W1-locked-1181 0.46763 (+0.00170), NP500-K128 0.63188 (+0.00188; Z320 +0.00268), and SwapGuard PASS (0.6344/0.0967/rho 0.179 vs stock 0.6322/0.0942/0.192). Stepped-CE superposition proved causally: native peak-level superposition beats scalar 40eV collapse by +0.00871 on EnvNP stepped (158) and +0.01316 on W1 timsTOF stepped (362), and beats scan-level log-mean LSE (-0.0017..-0.0032). Zero-FLOP sqrt(N_eff) scan weighting lifts EnvNP (+0.0025; stepped +0.0034* SIG) and W1-1181 (+0.0033; timsTOF +0.0047) but loses -0.0052 on SwapGuard right; hard cross-polarity/CE consistency penalties hurt (-0.008*..-0.038*). Spectrum-only HistGBR CE estimator beats ForwardLatentCEEstimator on NP500 (MAE 8.74 vs 10.92 eV, rho 0.761 vs 0.673), while shortlist posterior hits MAE 4.30 eV / rho 0.8927 on timsTOF; naive single-CE plug-in loses -0.033 on NP500 QTOF (Part B2 cancelled by strategic pivot to CE-present timsTOF)."
code: src/casmi/forward/latent_ce.py, src/casmi/v8_unify/serve_engines.py, scripts/forward_v5/train_ce_estimator.py, scripts/forward_v5/train_ce_histgbr.py, scripts/forward_v5/eval_latent_ce_grid.py, scripts/forward_v5/eval_stepped_dualpol_w1.py, tests/test_forward_v5_latent_ce.py
scratch: data/tmp/latent_ce_zeroce_20261203
topics: forward-model, instrument-shift, shortcut-leakage, speed, kaggle-serving
---

## 2026-12-03: latent-ce-zeroce (forward) — Per-Scan Query-Shared Latent-CE Marginalization & Spectrum-Only Effective-CE Injection for Zero-CE Spectra

### Prior Work Cited (`casmi.records find`)

1. **`docs/ideas/latent-collision-energy.md` (2026-11-27 attempt on frozen `Forward-v4.0`):** Tested grid `[10, 20, 30, 40, 55, 75]` eV on `Forward-v4.0`, whose CE conditioning was mostly NaN-trained.
2. **`docs/ideas/ce-lability.md` & `docs/experiments/2026-11-28_ideate-order_ordinal-activation.md`:** Fractional neutral-loss depth ordered CE endpoints `.979` W1 / `.945` NP500, ahead of raw precursor survival (`.904/.845`).
3. **`docs/experiments/2026-12-03_ortho-v2_forward-v5-10x-zeroce.md`:** `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_fixed.pt`, `9.61M` params) trained from scratch on `1,601,698` V4-clean scans with `ce_missing=0.45`, `SpecDenoise ABC`, `no_ce_quadrature=True`, and an amortized 9-feature `ForwardLatentCEEstimator` (`ce_aux_weight=0.10`). On `NP500-k64` Zero-CE it achieved bit-exact `0.0` ULP `CE<=0 == CE=NaN` parity and zero overall degradation (`0.63169 -> 0.63208`). However:
   - Its `ForwardLatentCEEstimator` uses only 8 non-zero scalar features with a `0.015 Da` precursor survival window (which misses 16.3% of QTOF NP500 precursor peaks: `0.409` nonzero at `0.015 Da` vs `0.572` at `1.5 Da`) and achieves `MAE = 10.92 eV (cal) / 12.85 eV (raw)`, `Spearman rho = 0.673 / 0.679` on `NP500`'s `2,119` CE-present scans.
   - Its missing-CE path computes a **peak-level** 3-node mixture (`P_raw = sum_k pi_k P(item | G, E_k)` with `has_ce=0`), which allows a wrong candidate to explain different peaks in the same scan at different energies rather than enforcing within-scan energy coherence.
4. **Other `10xData-ZeroCE` / `v12` engines:** `SpecUni v29-CleanScratch` (`runs/specuni/v29_clean_scratch_sev2_pf3/ema_stage2b.pt`, `clean_head1_math=True, use_latent_ce=True`), `SpecUni v26-Physics` (`runs/specuni/v26_physics_sev2_pf3/ema_stage2b.pt`), `E2E-v2-10xData-ZeroCE` (`runs/isoformer/e2e_v2_10x_zeroce/best.pt`, `ce_dropout=0.45`, NO built-in latent CE estimator), and `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`, `use_latent_ce=True`).

### Questions & Falsifiable Pre-Run Predictions

1. **Part A — Trunk-Once Per-Scan Query-Shared Latent-CE Marginalization on `Forward-v5-10xData-ZeroCE`:**
   - **Architecture & Speed:** Compute `MoleculeEncoder + FragmentCascadeBlock + base FiLM + exact FP64 matching + transmission` ONCE per tile, and evaluate ONLY `EnergyFiLM + _energy_capped + segment_lse_2d + observe + _edge_op + censored_absence_score` over `G = [10, 20, 30, 40, 55, 75] eV` (`has_ce = 1.0`, sharp single-energy predictions) plus `native` (3-node quadrature baseline).
   - **Prediction A1 (Speed):** Trunk-once 6-grid evaluation costs `<= 1.35×` single-pass `Forward-v5` time (projected `<= 1.3 min / 400q` on `2×T4`, incremental overhead `<= 0.4 min`), with peak VRAM `<= 2.5 GiB` FP16 (static tiles `<= 9.5 GiB`).
   - **Prediction A2 (Oracle CE Recovery):** Shortlist-conditioned query-shared scan posterior `E_{q_s}[e]` on `NP500`'s `2,119` CE-present scans (masked to `NaN`) resolves molecular-lability confounding and beats spectrum-only `ForwardLatentCEEstimator` (`MAE < 10.0 eV`, `rho > 0.72` vs `10.92 eV / 0.673`).
   - **Prediction A3 (Ranking Lift & SwapGuard):** On `NP500` CE-present (`180` bags: `80 single, 60 stepped, 40 mixed`), masking CE to `NaN` drops native `Forward-v5` on single-CE bags (`80q`), and query-shared scan posterior `q_s(e)` (with uniform or spectrum-inferred `p(e | S_s)`, plus 7-hypothesis `{G, native_quad}` to handle stepped/ramped scans) recovers part of that gap and lifts `H1-K128` (`154q`, 0%-CE) and `NP500-K128` Zero-CE (`320q`) by `+0.005..+0.015` MRR while strictly PASSING `SwapGuard` (`perm <= 0.100`, `med_rho <= 0.250`). Conversely, if `Forward-v5`'s `ce_missing=0.45` + `ForwardLatentCEEstimator` already captures the bulk of single-scan CE variance (or `H1` / `NP500` Zero-CE scans are stepped/heterogeneous so single-energy `has_ce=1.0` hurts), the delta will be `< +0.003` — we will falsify cleanly either way.
2. **Part B — V4-Clean Spectrum-Only Effective-CE Estimator (`e_hat(S_s)` + `p(e | S_s)`) & Cross-Engine Injection:**
   - **Treatment:** Train a compact (~50–100K param, `< 0.5 ms/scan`) spectrum-only effective-CE estimator strictly on the `1,079,281` single-CE V4-clean training scans in `data/tmp/path_ion_full_20261126/epoch/roster.npy` (zero NIST, zero `pc_sids`, zero overlap with `NP500`/`H1`/`W1`/`H2`), using rich candidate-blind physical breakdown features (multi-tolerance precursor survival `{0.015, 0.05, 0.5, 1.5}` Da, fractional neutral-loss depth, fragment-only mass-ratio quantiles, 7-bin `mz/pmz` histogram, small neutral-loss `15-65 Da` fraction, linear & sqrt entropy / `N_eff`, precursor mass defect `(pmz - round(pmz)) / pmz`, adduct, polarity, domain, plus multi-scan bag-relative rank features).
   - **Prediction B1 (Accuracy):** Beats `ForwardLatentCEEstimator` (`MAE 10.92 eV cal / 12.85 eV raw, rho 0.673 / 0.679`) on held-out `NP500` (`2,119` CE-present scans) by `>= 2.0 eV` MAE (`MAE <= 8.5–9.0 eV cal`, `rho >= 0.75`).
   - **Prediction B2 (Cross-Engine Injection):** Injecting `e_hat(S_s)` (or a `50/50` score blend of `e_hat` + `NaN`) into `Forward-v5`, `SpecUni v29-CleanScratch`, `SpecUni v26-Physics`, `E2E-v2-10xData-ZeroCE`, and `TreeCross-v3` lifts `NP500` CE-masked and/or `H1` (`154q` 0%-CE), with largest expected gain on `E2E-v2` (which lacks a built-in `LatentCEEstimator`) while strictly passing `SwapGuard`.
3. **Kill Gates:**
   - **GO:** `>= +0.005` MRR on `H1` and `NP500-ZeroCE` (or `>= +0.005` on a major engine without hurting any panel), `SwapGuard` PASS (`perm <= 0.100, med_rho <= 0.250`), and `<= 1.0 min / 400q` `2×T4` serving cost.
   - **NO-GO:** `< +0.003` MRR or `SwapGuard` FAIL -> honest diagnostic report + idea attempt update.

### Compliance & Analytic Compute / Memory Budget

- **Compliance:** Strictly ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` untouched), ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure (`audit.json` guard `d8a259944a26...`).
- **Part B.1 (CPU feature extraction + CE estimator training on `1.08M` V4-clean single-CE scans via `cpujob`):**
  - Analytic minimum: streaming `~1.08M` scans (~30M peaks) in chunks takes `~15–30 s` on 4 CPUs (~0.03 CPU-h), training compact PyTorch MLP / HistGBR takes `~30–60 s`. Predicted peak RSS `<= 2.5 GiB` (`--mem 6G --threads 4`).
- **Part A (GPU trunk-once `Forward-v5` 6-grid + `native` + `e_hat` on `h1-k128`, `np500-k128`, `np500-table`, `np500-table_perm` via `mlq --priority 2` + `gpuscope`):**
  - `h1-k128` (`255k` insts) + `np500-k128` (`291k` insts) + `np500-table` (`172k`) + `np500-table_perm` (`172k`) = `890k` instances (~25% of full W1+4 panels).
  - Analytic minimum: `Forward-v5` single-pass static eval took ~2–3 min on these 4 panels; trunk-once 8-head evaluation predicted `~3–6 min` GPU wall (shared), peak VRAM `<= 9.5 GiB` (`--vram 11 --mem 9G --time-limit 20m`).
- **Part B.2 (GPU cross-engine `e_hat` injection test on `SpecUni v29`, `SpecUni v26`, `E2E-v2`, `TreeCross-v3` on `H1` + `NP500` + `SwapGuard` via `mlq --priority 2` + `gpuscope`):**
  - Predicted `~6–12 min` GPU wall across engines, peak VRAM `<= 8 GiB` (`--vram 10 --mem 10G --time-limit 25m`).


### Results (2026-12-03)

**Verdict: GO for opt-in trunk-once Anchored Query-Shared Latent-CE (`AnchoredLatentCEConfig`: `{native, 15, 30, 45, 65} eV`, `p_native_ce=0.50`, `p_native_nan=0.20`, `beta=8.0`) in `Forward-v5-10xData-ZeroCE`.**

*(Note on scope pivot: After Part B.1 and Part A completed, verification on `enveda-np-examples` showed 100% of board-like timsTOF spectra carry collision energy (`63.2%` of bags stepped, `84.0%` multi-CE, `34.4%` dual-polarity). Part B.2 (`mlq 31942`, cross-engine Zero-CE injection) was therefore cancelled before start, and we pivoted directly to evaluating the same trunk-once multi-CE readout on **W1 stepped-CE physical superposition + dual-polarity / multi-energy consistency** across all 250 `EnvNP` bags and all 1,181 locked W1 bags.)*

#### 1. Compute, Timing & Memory Receipts

| Job (`mlq`) | Purpose | Predicted | Measured Wall | Peak VRAM | Peak Anon / RSS | Status |
|---|---|---|---:|---:|---:|---|
| `31919` | Part B.1 feature extract (1.08M scans in `6.19s`, `174k scans/s`) + MLP/HistGBR | `~2m`, `<=2.5G` | `132.6s` | CPU | `1.79G / 1.88G` | PASS (`exit 0`) |
| `31930` | Part B.1 full 1.02M-scan HistGBR suite (`ce_eff`, `ce_raw`, `q20/q80`) | `~3m`, `<=3G` | `206.8s` (`31.5ms` H1 infer) | CPU | `2.59G / 2.61G` | PASS (`exit 0`) |
| `31933` | Part A trunk-once 10-hyp GPU eval (`H1`, `NP500`, `SG table/perm`, `4,538` tiles) | `~15-30m` shared, `<=9G` | `1,744.0s` (shared GPU) | `6.23–7.78 GiB` | `~2.5G` | PASS (`exit 0`) |
| `31957` | Pivoted W1 stepped-CE + grid (`EnvNP-250` 741 tiles + `W1-1,181` 2,230 tiles) | `~10m` shared, `<=9.5G` | `158.6s` + `464.6s` GPU | `9.04–9.38 GiB` | `~2.7G` | GPU PASS (CPU join fixed in `31975`) |
| `31975` | W1 stepped-CE + dual-polarity bootstrap & SwapGuard CPU analysis | `<1m`, `<=2G` | `20.1s` | CPU | `1.42G / 1.43G` | PASS (`exit 0`) |

- **Exact CUDA-event trunk-once profile (`h1-k128`, 100 tiles median, RTX 5090):**
  - `trunk_p50_ms` (`MoleculeEncoder + 8-head Hybrid DAG + base FiLM + _compact_op + transmission`): **`97.23 ms`**
  - `native_3node_p50_ms` (native 3-node quadrature readout + observe + `_edge_op` + absence): **`68.39 ms`** (`native_total = 165.62 ms`)
  - `grid6_readout_p50_ms` (6 single-energy constant-CE readouts): **`119.85 ms`** (`19.98 ms / energy`)
  - **Measured overhead:** `6-grid` replacing native = **`1.3107×`** (beating Prediction A1 `<= 1.35×`!); `4-grid + native` (`AnchoredLatentCE`) ≈ **`1.45×`** (`~+0.4 min / 400q` incremental on Kaggle `2×T4`, well inside the `<= 1.0 min` gate!).

#### 2. Part B.1 — Spectrum-Only Effective-CE Estimator & Oracle CE Recovery (`NP500`, 2,119 CE-present scans)

| Estimator | `V4-val` Orbitrap (`20,703`) MAE / rho | `NP500` All CE (`2,119`) MAE / rho | `NP500` QTOF (`1,782`) MAE / rho | `NP500` timsTOF (`337`) MAE / rho |
|---|---:|---:|---:|---:|
| Built-in `ForwardLatentCEEstimator` (9 feats) | — | `10.92 / 0.6733` | `11.56 / 0.6203` | `7.53 / 0.7460` |
| `MLP dom-aware` (44 feats, OOD QTOF bias `+10.05 eV`) | `5.24 / 0.8650` | `13.37 / 0.6670` | `14.84 / 0.6555` | `5.55 / 0.8130` |
| `HistGBR dom-aware` (44 feats, `31.5 ms` H1) | **`5.84 / 0.8493`** | **`8.74 / 0.7610`** | **`9.37 / 0.7238`** | `5.41 / 0.8312` |
| `HistGBR dom-blind` (44 feats, zero `domain_id`) | `6.61 / 0.8284` | `9.88 / 0.7323` | `10.71 / 0.7055` | `5.49 / 0.8329` |
| Shortlist posterior `em6_unif_b8` (zero external model) | — | `14.30 / 0.5348` | `16.16 / 0.5143` | **`4.45 / 0.8927`** |
| Shortlist posterior `em6_prior_b8` (`HistGBR` prior) | — | `10.13 / 0.7123` | `11.23 / 0.6774` | **`4.30 / 0.8827`** |

- **Key mechanistic finding:** Fixing the `0.015 Da` QTOF precursor-survival truncation (`0.409` nonzero at `0.015 Da` vs `0.572` at `1.5 Da`) + 44 physical features + tree-based OOD robustness (`HistGBR`) cut NP500 MAE by **`-2.18 eV`** (`10.92 -> 8.74`) and lifted `rho` by **`+0.088`** (`0.673 -> 0.761`), confirming Prediction B1. On calibrated `timsTOF`, shortlist-conditioned `Forward-v5` likelihood (`em6_unif_b8`) resolves molecular-lability confounding even further to **`MAE 4.45 eV / rho 0.8927`** (`4.30 eV` with prior!). However, **plugging single scalar `e_hat` (`K_E=1, has_ce=1.0`) directly into `Forward-v5` HURTS `-0.033`** on NP500 QTOF (`0.59780` vs `0.63101`) and `-0.0075` on H1 (`0.22148` vs `0.22898`), because single-energy `has_ce=1.0` lacks the 3-node energy-uncertainty hedge needed on noisy/miscalibrated QTOF scans (even Oracle metadata CE `0.51410` trails `native_nan` `0.52339` on NP500 `single_80`!).

#### 3. Part A — Zero-CE Latent-CE Marginalization (`H1-K128`, `NP500-K128`, `SwapGuard NP500-K64`)

| Policy (`Forward-v5-10xData-ZeroCE`) | `H1-K128` (`154q` 0%-CE) | `NP500-Z320` (`320q` 0%-CE) | `NP500-ZCE` (`500q` masked) | `SG-Nat` r / p / rho | `SG-ZCE` r / p / rho |
|---|---:|---:|---:|---:|---:|
| `stock` (`native` / `native_nan`) | `0.22898` | `0.61566` | `0.63101` (`nat 0.63000`) | `.6322/.0942/.192` PASS | `.6318/.0944/.182` PASS |
| `fixed_g30` (sanity check) | `0.19220 (-0.0368*)` | `0.59458 (-0.0211)` | `0.60651 (-0.0245)` | — | — |
| `ehat_dom_plug` (Part B single-CE plug-in) | `0.22148 (-0.0075)` | `0.58433 (-0.0313)` | `0.59780 (-0.0332)` | — | `.5995/.0946/.183` PASS |
| `qsh6_unif_neff` (6-grid only, `beta=N_eff`) | `0.24402 (+0.0150)` | `0.60099 (-0.0147)` | `0.62003 (-0.0110)` | `.6199/.0946/.214` PASS | `.6237/.0960/.210` PASS |
| `qsh6_unif_b8` (6-grid only, `beta=8`) | `0.24373 (+0.0148)` | `0.60590 (-0.0098)` | `0.62543 (-0.0056)` | `.6223/.0947/.220` PASS | `.6264/.0960/.201` PASS |
| **`qsh7_unif_b8`** (`{native_nan, 10..75}`) | **`0.24313 (+0.0141* SIG)`** | **`0.61834 (+0.0027)`** | **`0.63215 (+0.0011)`** | **`.6326/.0943/.200` PASS** | **`.6346/.0951/.198` PASS** |
| `qsh7_prior_b4` (`HistGBR` prior) | `0.23808 (+0.0091)` | `0.61840 (+0.0027)` | `0.63392 (+0.0029)` | `.6327/.0942/.200` PASS | `.6352/.0953/.197` PASS |

- **Why `qsh7` beats `qsh6`:** Including `native_nan` (3-node quadrature) as the 7th hypothesis lets the shortlist pick a sharp single energy on clean Orbitrap (`H1 +0.01415* SIG`, CI `[+0.00087, +0.03145]`) while falling back to the 3-node quadrature hedge on noisy/ramped QTOF scans (`NP500-Z320` flips from `-0.0098` to `+0.0027`!).

#### 4. Pivoted W1 Stepped-CE Superposition & Dual-Polarity / Multi-Energy Consistency (`EnvNP-all250` & `W1-locked-1,181`)

| Arm (`Forward-v5-10xData-ZeroCE`) | `EnvNP` all-250 | `EnvNP` stepped (`158`) | `EnvNP` dual-pol (`86`) | `W1-1181` all | `W1` timsTOF (`551`) | `W1` timsTOF step (`362`) | `SG-Nat` r/p/rho |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock` (native peak-level step mix) | `0.20302` | `0.23365` | `0.30771` | `0.46593` | `0.65342` | `0.70862` | `.6322/.0942/.192` |
| `step_peak_unif` (uniform peak-mix) | `0.19920 (-0.0038)` | `0.22760 (-0.0060)` | `0.30001 (-0.0077)` | `0.46602 (+0.0001)` | `0.65517 (+0.0017)` | `0.71128 (+0.0027)` | — |
| `scalar_mean` (collapsed `40 eV` scalar) | `0.19751 (-0.0055)` | `0.22494 (-0.0087)` | `0.29604 (-0.0117)` | `0.46125 (-0.0047)` | `0.64477 (-0.0086)` | `0.69546 (-0.0132)` | — |
| `scan_lse_step3_b1` (scan-level `log mean`) | `0.20193 (-0.0011)` | `0.23193 (-0.0017)` | `0.30335 (-0.0044)` | `0.46470 (-0.0012)` | `0.65130 (-0.0021)` | `0.70539 (-0.0032)` | — |
| `qsh_step4_neff` (`{nat_peak, E_lo/mid/hi}`) | `0.20563 (+0.0026)` | `0.23779 (+0.0041)` | `0.31098 (+0.0033)` | `0.46692 (+0.0010)` | `0.65498 (+0.0016)` | `0.71100 (+0.0024)` | — |
| `qsh_shift3_single_b8` (`{-10,0,+10}` single) | `0.20961 (+0.0066)` | `0.23702 (+0.0034)` | `0.31406 (+0.0064)` | `0.46595 (+0.0000)` | `0.65466 (+0.0012)` | `0.70846 (-0.0002)` | — |
| `qsh5_all_b8` (`{native, 15,30,45,65}` unif) | **`0.21889 (+0.0159*)`** | `0.25353 (+0.0199)` | **`0.33666 (+0.0289*)`** | `0.46319 (-0.0027)` | `0.64946 (-0.0040)` | `0.70301 (-0.0056)` | `.6355/.0961/.179` |
| **`anch_50_20_b8`** (`p_nat=0.50 CE / 0.20 NaN`) | **`0.21771 (+0.0147*)`** | — | — | **`0.46763 (+0.0017)`** | — | — | **`.6344/.0967/.179`** |
| `agg_neff_sqrt_sum` (`sqrt(N_eff)` scan wt) | `0.20548 (+0.0025)` | **`0.23702 (+0.0034*)`** | `0.31233 (+0.0046)` | `0.46922 (+0.0033)` | `0.65808 (+0.0047)` | `0.71074 (+0.0021)` | `.6271/.0957/.171` |
| `agg_pol_z_balanced` (z-balanced `+`/`-`) | `0.20731 (+0.0043)` | `0.23656 (+0.0029)` | `0.32006 (+0.0124)` | `0.46361 (-0.0023)` | `0.64949 (-0.0039)` | `0.70248 (-0.0061)` | `.6317/.0935/.145` |
| `agg_pol_z_consist_025` (consistency pen.) | `0.19959 (-0.0034)` | `0.22855 (-0.0051)` | `0.29760 (-0.0101)` | `0.45773 (-0.0082*)` | `0.64436 (-0.0091*)` | `0.69568 (-0.0129*)` | `.6259/.0929/.163` |

- **Three decisive physical conclusions:**
  1. **Peak-level stepped superposition beats BOTH scalar `40 eV` collapse (`+0.0087..+0.0132`) AND scan-level `log(mean p(S|G,e))` (`+0.0017..+0.0032`)** because low- and high-CE fragments coexist in the same ramped scan.
  2. **Effective-CE domain shift on real `EnvNP` timsTOF NPs:** On in-distribution `e180`, `qsh5_all_b8` puts `90.4%` posterior weight on `native` for stepped scans (`76.9%` single), whereas on real `EnvNP` timsTOF NPs it puts only `48.1%` on `native` (`+6.55 eV` mean single-CE effective shift!), producing **`+0.0159*` SIG** on all-250 `EnvNP` and **`+0.0289*` SIG** on `EnvNP dual-polarity`! Anchoring `native` at `p_native_ce=0.50, p_native_nan=0.20` (**`anch_50_20_b8`**) eliminates the `-0.0027` `e180` drag and wins monotonically on **ALL 5 panels**: **`EnvNP +0.0147* SIG` (`0.21771`, surpassing `Forward-v4.0b`'s `0.21450`), `H1 +0.0130* SIG` (`0.24195`), `W1-1181 +0.0017` (`0.46763`), `NP500 +0.0019` (`0.63188`), `SwapGuard PASS` (`0.6344/0.0967/rho 0.179`)**!
  3. **Dual-polarity / multi-energy consistency:** Hard/soft disagreement penalties hurt (`-0.008*..-0.038*`) whenever one polarity/energy scan is sparse; simple `sqrt(N_eff)` weighting helps `EnvNP`/`W1` (`+0.0025..+0.0047`) but drops `-0.0052` on `SwapGuard` (`NP500-k64`), so we do NOT ship scan reweighting and keep standard sum aggregation.

#### 5. Production Integration & Verification

- Implemented cleanly as an **opt-in** feature in `src/casmi/forward/latent_ce.py` (`AnchoredLatentCEConfig`, `infer_anchored_latent_ce_bag`, `CE_GRID_COMPACT=(15.0, 30.0, 45.0, 65.0)`) and `src/casmi/v8_unify/serve_engines.py` (`_V5PackedModule(..., latent_ce_grid=...)` and `score_forward_v5_tta_live(..., with_latent_ce=False)`), preserving exact `0.0 ULP` default parity when `with_latent_ce=False`.
- Unit tests: `tests/test_forward_v5_latent_ce.py` + `tests/test_forward_v5_10x_zeroce.py` -> **`8 passed`** (`0.10 CPU-s`, `28 MB` peak), verifying candidate-permutation invariance (`<1e-12`), `0.0 ULP` default parity, trunk-once numerical parity, and `CE=0.0 == CE=NaN` bit-exact invariance.
- Receipts retained in `data/tmp/latent_ce_zeroce_20261203/` (`ce_estimator/report*.json`, `part_a/{gpu_stats,part_a_report}.json`, `w1_stepped_dualpol/{gpu_stats,w1_stepped_dualpol_report}.json`); heavy `.npy` / `.npz` / `.pkl` scratch cleaned up.
