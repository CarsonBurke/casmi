---
date: 2026-12-04
line: v13
arm: cross-engine-lce
status: completed
result: NO-GO on v13_hyb_ep1_bundle: cross-engine Forward-v5 LCE transfer gives noise-level full-stack deltas (best arms: f45_qse_exp BMG +0.00012, H1 +0.00070 [-0.0001,+0.0020], W1 0%-CE -0.00045 [-0.0012,+0.0003]; su_d10x_v1_only BMG +0.00026, H1 +0.00011 [-0.0001,+0.0004], W1 0%-CE +0.00066 [-0.0002,+0.0021], SG right -0.0027; su_d10x_v1_v3 H1 -0.00104) because ZeroCE-3/TreeCross-v3/Forward-v4.5 already handle missing CE natively and ce=NaN acts as an in-distribution GNPS/SpectraVerse/merged token on W1 0%-CE (data10x_v1 standalone crashes -0.02825 on W1 0%-CE despite gaining +0.01235 on H1 and +0.00890 on NP500-Z320)
topics: forward-model, instrument-shift, shortcut-leakage, kaggle-serving, speed
scratch: data/tmp/v13_cross_engine_lce_20261204
---

## 2026-12-04: cross-engine-lce (v13) — Cross-Engine Latent-CE Transfer from Forward-v5 Anchored LCE to Forward-v4.5, TreeCross-v3, and SpecUni on Missing-CE Scans

### Prior Work Cited (`casmi.records find`)

1. **`docs/experiments/2026-12-03_forward_latent-ce-zeroce.md`:** `Forward-v5-10xData-ZeroCE` (`runs/forward/v5_10x_zeroce/ema_best.pt`) with `AnchoredLatentCEConfig` (`{native, 15, 30, 45, 65} eV` in `CE_eff` space, `p_native_ce=0.50`, `p_native_nan=0.20`, `beta=8.0`) produces strictly candidate-permutation-invariant per-scan posteriors `q_se` (`(S_q, 5)`), lifting `H1` by `+0.0130*` SIG and `EnvNP` by `+0.0147*` SIG while strictly passing `SwapGuard`. Crucially, naive single-CE plug-in hurt `Forward-v5` on noisy QTOF (`-0.033` on `NP500` QTOF) because it removed `Forward-v5`'s 3-node quadrature hedge; Part B2 (cross-engine injection) was cancelled before execution.
2. **`docs/experiments/2026-12-02_specuni_v26-physics-upgrade.md` & `docs/experiments/2026-12-03_ortho-v2_treecross-v4-10x-zeroce-rag.md`:** Inspection of live `v13` (`configs/v13_hyb_ep1_bundle.json`) checkpoints confirms:
   - `SpecUni` Legacy-3 (`data10x_v1_sev2_pf3`, `data10x_v3_sev2_pf3`, `v7_arch_sev2_pf3`): `use_latent_ce=False, ce_drop_prob=0.0`, trailing `v26_physics` by `-0.028..-0.058` MRR@25 on `H1` (`0.2675/0.2835/0.2975` vs `0.3259` RAG; `0.2557/0.2691/0.2831` vs `0.3067` NoRAG).
   - `SpecUni` ZeroCE-3 (`v25_freshtrunk`, `v26_physics`, `v28_scratch_v26`): `use_latent_ce=True, ce_drop_prob=0.45` (spectrum-only `LatentCEEstimator`).
   - `Forward-v4.5-Hybrid-DAG` (`runs/forward/v45-hybrid-dag/ema_fixed.pt`): `ce_missing=0.35`; on `H1`, its own `NAN_CE_GRID` EM+LSE (`fwd45_tta_ll 0.23385`) actually trails stock NaN (`fwd45_stock_ll 0.24002`) by `-0.00617` and `Forward-v5 LCE` (`0.27044`) by `-0.03659`!
   - `TreeCross-v3` (`runs/treecross/v3_sev2_rag/ema_best.pt`): `use_latent_ce=True, ce_dropout=0.45` (spectrum-only 4-feature `s_energy` estimator).
3. **Critical CE calibration finding (checkpoint audit):** `Forward-v5`'s `ce_grid = (15, 30, 45, 65)` lives in calibrated `CE_eff` space where `ce_eff = scale[d] * (pmz/500)^(-gamma[d]) * ce_raw + shift[d]` (`orbitrap: scale=1.006, gamma=0.075, shift=+0.13`; `qtof: scale=0.793, gamma=0.437, shift=-0.40`; `timstof: scale=0.810, gamma=0.161, shift=+0.45`). Passing un-inverted `ce_eff` to `SpecUni` / `Forward-v4.5` / `TreeCross-v3` on QTOF would mis-scale CE by up to 55% at high m/z; inverting `obs.calibrate_ce` recovers native raw instrument CE (`ce_raw_hat`).

### Question, Treatment, Control & Falsifiable Predictions

- **Treatment (strictly on missing-CE `has_ce == False` scans ONLY; exact `0.0 ULP` invariance on all `has_ce == True` scans):**
  1. Extract candidate-permutation-invariant per-scan posterior `q_se[s]` (`(S_q, 5)` over `[native, 15, 30, 45, 65]`) from `Forward-v5-10xData-ZeroCE` (`with_latent_ce=True`).
  2. Compute `ce_eff_hat = E_{q_grid}[ce_grid]` and inverse-calibrated `ce_raw_hat = inv_calibrate_ce(ce_eff_hat, domain_id, pmz)` (clamped to `[5, 150]`).
  3. Test each target engine independently and combined:
     - **(a) `Forward-v4.5`:** compare stock TTA (`NAN_CE_GRID` EM+LSE) vs `ce_raw_hat` plug-in vs `ce_eff_hat` plug-in vs trunk-once `q_se`-expected (`sum_g q_se[s,g] L_v45(k,s,e_g)`) & `q_se`-LSE (`beta in {1, 4, 8}`) over `[NaN, ce_raw(15..65)]` (sharing trunk once: 5 head evals vs current 7!).
     - **(b) `SpecUni` Legacy-3 (`data10x_v1`, `data10x_v3`, `v7_arch`) + ZeroCE-3 (`v25`, `v26`, `v28`) ablation:** compare baseline (`ce=NaN`) vs `ce_raw_hat` (and `ce_eff_hat` on NP500 QTOF) injected ONLY on `has_ce == False` scans (also testing `q_se[0]`-confidence gating if QTOF shows single-CE overconfidence).
     - **(c) `TreeCross-v3`:** compare baseline vs `ce_raw_hat` injected ONLY on `has_ce == False` scans.
- **Predictions:**
  - **P1 (`Forward-v4.5`):** Trunk-once `q_se`-weighted/LSE mixture on `Forward-v4.5` beats `fwd45_tta_ll` (`0.23385`) and `fwd45_stock_ll` (`0.24002`) on `H1` by `+0.010..+0.025` MRR@25 and beats `fwd45_tta_ll` on `NP500` QTOF `0%-CE`, while `ce_raw_hat` plug-in alone may gain on Orbitrap (`H1`) but underperform `q_se`-mixture on noisy QTOF (`NP500`).
  - **P2 (`Legacy-3 SpecUni`):** Injecting `ce_raw_hat` lifts Legacy-3 (`data10x_v1`, `data10x_v3`, `v7_arch`) on `H1` (`154q` 0%-CE Orbitrap) by `+0.010..+0.030` standalone MRR@25 (closing ~half the gap to `v26/v25`), with neutral-to-positive effect on `NP500` QTOF (`ce_raw_hat` beating un-inverted `ce_eff_hat` on QTOF).
  - **P3 (`ZeroCE-3 SpecUni` & `TreeCross-v3`):** Smaller or mixed deltas (`-0.005..+0.010`) since they already have `use_latent_ce=True, ce_drop=0.45`; empirical test decides whether to include or restrict to `Legacy-3`.
  - **P4 (Full `v13_hyb_ep1_bundle.json` & Safety):** Winning subset lifts `v13` on `H1` (`154q`) by `>= +0.005` MRR and `W1 0%-CE` (`736q`/`904q`) by `>= +0.003` MRR, preserves exact `0.0 ULP` on all known-CE scans (`NP500` known-CE `140q` and `W1` known-CE `1,831q`), strictly passes `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`), keeps T4 FP16 peak VRAM `<= 6.0 GiB`, and adds `<= 0` extra `Forward-v5` passes (reordered before `SpecUni`).

### Compliance & Analytic Compute / Memory Budget

- **Compliance:** Strictly ZERO sealed `H2` (`data/splits/h2_frozen_20261127/` never touched; `check_unsealed` on all paths), ZERO NIST, ZERO third-party weights, ZERO `pc_sids`, strict V4 zero-exposure.
- **Stage 1 GPU (`H1 154q` + `NP500 500q` natural/masked + `SwapGuard 500q` right/perm):**
  - `Forward-v5 LCE` `q_se` extraction (4 panels): ~90s total GPU wall, peak VRAM `<= 3.0 GiB`.
  - `Forward-v4.5` trunk-once multi-variant (`H1`, `NP500` natural & masked, `SG` right & perm): ~80s total GPU wall, peak VRAM `<= 2.0 GiB`.
  - `SpecUni` (6 models on `H1`, 3–6 models on `NP500` 360 missing-CE + `SG` 360 missing-CE): ~180–260s total GPU wall (with Make-Fast v3 FP16), peak VRAM `<= 4.5 GiB`.
  - `TreeCross-v3` (`H1`, `NP500` 360 missing-CE, `SG` 360 missing-CE): ~120s total GPU wall, peak VRAM `<= 3.0 GiB`.
  - Analytic total Stage 1: `~8-10 min` GPU wall on RTX 5090 (`--vram 7 --mem 10G --time-limit 25m`, priority 2).
- **Stage 2 GPU (`W1 0%-CE` `904q` on exact `W1 K=96`, winning engines ONLY):**
  - `Forward-v5 LCE` `q_se` (`904q`): ~60s; winning engines on `904q`: ~4-8 min GPU wall (`--vram 7 --mem 10G --time-limit 25m`, priority 2).
- **CPU analysis (full `v13` stack replay + 5,000-draw paired family-cluster bootstraps):** `< 30s`, peak RSS `<= 2.5 GiB` (`cpujob --mem 6G --threads 4`).

---

### 2026-12-04 Results & Causal Diagnosis — **NO-GO**

Receipts:
- `data/tmp/v13_cross_engine_lce_20261204/final_v13_gate_report.json`
- `data/tmp/v13_cross_engine_lce_20261204/stage1b/stage1b_report_h1.json`
- `data/tmp/v13_cross_engine_lce_20261204/stage1b/stage1b_report_np500_sg.json`
- `data/tmp/v13_cross_engine_lce_20261204/stage2_w1/stage2_su_telemetry.json`

#### 1. CE Recovery & Domain Calibration Verification (NP500 Masked `timsTOF`, `n=337` scans)
- Inverting `Forward-v5`'s learned `obs.calibrate_ce` (`ce_raw_hat`) recovered masked `timsTOF` raw CE to **`MAE = 5.63 eV, bias = -0.40 eV, Spearman rho = 0.8719`** (vs un-inverted `ce_eff_hat`: `MAE = 6.69 eV, bias = -5.47 eV`).
- Physics check on `W1 0%-CE` (`n=1,731` patched scans): `corr(precursor_survival, ce_raw_hat) = -0.4845` (physically consistent: higher inferred CE corresponds to lower surviving precursor).
- **Domain decalibration (`ce_raw_hat` vs un-inverted `ce_eff_hat`) is a `+0.018..+0.020` MRR factor on QTOF (`NP500-Z320`):**
  - `Forward-v4.5`: `0.17042 (eff)` vs `0.18876 (raw)` (`+0.01834`)
  - `SpecUni data10x_v1` RAG: `0.28521 (eff, -0.01155)` vs `0.30566 (raw, +0.00890)` (`+0.02045`)
  - `SpecUni data10x_v3` RAG: `0.26371 (eff, -0.01446)` vs `0.28230 (raw, +0.00413)` (`+0.01859`)

#### 2. Standalone Per-Engine Results Across `H1` (`154q`), `NP500-Z320` (`320q`), `NP500-mask180` (`180q`), `W1 0%-CE` (`878q`), and `SwapGuard` (`500q`)

| Target Engine (CE config) | `H1` (0%-CE Orbitrap, `154q`) | `NP500-Z320` (0%-CE QTOF, `320q`) | `NP500-mask180` (timsTOF) | `W1 0%-CE` (`878q`: 441 Orbi / 437 QTOF) | Standalone SwapGuard (`right / perm / rho`) | Standalone Verdict |
|---|---|---|---|---|---|---|
| `SpecUni v26` (`use_latent_ce=True, drop=0.45`) | RAG `0.32585 -> 0.31768` (`-0.00817`), FWD `-0.01115` | skipped (hurt H1) | skipped | skipped | — | **NO-GO** (native LCE better) |
| `SpecUni v25` (`use_latent_ce=True, drop=0.45`) | RAG `0.30798 -> 0.28780` (`-0.02018`), NoRAG `-0.01362` | skipped | skipped | skipped | — | **NO-GO** (native LCE better) |
| `SpecUni v28` (`use_latent_ce=True, drop=0.45`) | RAG `0.28856 -> 0.28190` (`-0.00665`), NoRAG `-0.02780` | skipped | skipped | skipped | — | **NO-GO** (native LCE better) |
| `TreeCross-v3` (`use_latent_ce=True, drop=0.45`) | RAG `0.23934 -> 0.23797` (`-0.00137`), NoRAG `+0.00499` | RAG `0.28897 -> 0.29482` (`+0.00585`) | RAG `+0.00549` | skipped | `0.53360 / 0.11174 / 0.011` **FAIL** | **NO-GO** (SG FAIL, native LCE) |
| `SpecUni v7_arch` (`denoise='raw', drop=0.0`) | RAG `0.29749 -> 0.30157` (`+0.00408`) | RAG `0.32922 -> 0.31277` (**`-0.01645`**), NoRAG **`-0.02678`** | RAG `+0.00152`, FWD `-0.02423` | skipped | `0.63068 / 0.09128 / 0.026` PASS | **NO-GO** (QTOF crash) |
| `Forward-v4.5` (`ce_missing=0.35`, live `NAN_CE_GRID` EM) | `f45_qse_exp`: `0.23385 -> 0.24728` (`+0.01343`); `raw_hat`: `0.24306` (`+0.00921`) | `qse_exp`: `0.17412 -> 0.17964` (`+0.00552`); `raw_hat`: `0.18876` (`+0.01464`) | `qse_exp`: `+0.00979`; `raw_hat`: `+0.01493` (all 500q mask0) | `cached_tta 0.28890` BEATS all (`qse_lse_b1 0.28419`, `qse_exp 0.28211`, `raw_hat 0.26856`; loses on both Orbi & QTOF) | `0.59621 / 0.09129 / 0.033` PASS | **NO-GO** (loses on W1 0%-CE) |
| `SpecUni data10x_v1` (`denoise='ABC', drop=0.0`) | RAG `0.26754 -> 0.27989` (`+0.01235`), FWD **`+0.01484`**, NoRAG `-0.00377` | RAG `0.29676 -> 0.30566` (`+0.00890`), FWD `+0.00523` | RAG `0.34485 -> 0.35313` (`+0.00828`) | RAG `0.40259 -> 0.37434` (**`-0.02825`**), NoRAG **`-0.02514`**, FWD **`-0.03092`** | `0.63736 / 0.09503 / 0.024` PASS | **NO-GO** (W1 0%-CE crash) |
| `SpecUni data10x_v3` (`denoise='ABC', drop=0.0`) | RAG `0.28350 -> 0.28578` (`+0.00228`), NoRAG `+0.00658`, FWD `+0.00990` | RAG `0.27817 -> 0.28230` (`+0.00413`), FWD `+0.00486` | RAG `0.32340 -> 0.34912` (`+0.02572`), NoRAG `+0.01458` | RAG `0.38470 -> 0.36195` (**`-0.02276`**), NoRAG **`-0.02309`**, FWD **`-0.03213`** | `0.63690 / 0.09609 / 0.017` PASS | **NO-GO** (W1 0%-CE crash) |

- **Exact 150-query W1 `0%-CE` A/B control check** (same `w1_0ce_pack` pipeline, swapping ONLY `spectra` vs `spectra_patched` on `data10x_v1`): `UNPATCHED` got `rag=0.44767, norag=0.39526, fwd=0.31776` (matching `V11_CACHED` `0.45245 / 0.39890 / 0.31770`, `fwd corr=0.999928`), while `PATCHED` dropped to `rag=0.41359, norag=0.36123, fwd=0.27680` (`-0.034` RAG / `-0.041` FWD). The W1 `0%-CE` degradation is 100% real, not a comparison artifact.

#### 3. Full-Stack `configs/v13_hyb_ep1_bundle.json` Gate (5,000-draw Paired Family-Cluster Bootstraps)

| Arm | BMG (`delta`) | W1 ALL (`2,736q`) | W1 0%-CE (`878q`, 95% CI) | H1 (`154q`, 95% CI) | NP500 ALL (`500q`, `Z320`) | Known-CE max diff (`W1 / NP`) | Full-Stack SwapGuard (`right / perm / rho`) |
|---|---|---|---|---|---|---|---|
| **`v13_base`** | `0.77760` | `0.74169` | `0.70955` (Orbi `0.75745`, QTOF `0.66122`) | `0.60198` | `0.83134` (`0.82903`) | `0 / 0` | `0.68432 / 0.09502 / 0.143` PASS |
| `f45_qse_exp` | `0.77772` (`+0.00012`) | `0.74154` (`-0.00015`) | `0.70910` (`-0.00045` `[-0.0012,+0.0003]`) | `0.60268` (`+0.00070` `[-0.0001,+0.0020]`) | `0.83156` (`-0.00122` Z320) | `0.0 / 0.0` | `0.68614 / 0.09456 / 0.150` PASS |
| `f45_qse_exp_tta` | `0.77773` (`+0.00013`) | `0.74155` (`-0.00014`) | `0.70912` (`-0.00043` `[-0.0012,+0.0003]`) | `0.60268` (`+0.00070` `[-0.0001,+0.0020]`) | `0.83156` (`-0.00122` Z320) | `0.0 / 0.0` | `0.68614 / 0.09456 / 0.150` PASS |
| `f45_ce_raw_hat` | `0.77737` (`-0.00023`) | `0.74141` (`-0.00027`) | `0.70870` (`-0.00086` `[-0.0028,+0.0004]`) | `0.60090` (`-0.00108` `[-0.0034,+0.0001]`) | `0.83126` (`-0.00142` Z320) | `0.0 / 0.0` | `0.68629 / 0.09431 / 0.154` PASS |
| `su_d10x_v1_v3` | `0.77763` (`+0.00003`) | `0.74169` (`+0.00001`) | `0.70962` (`+0.00007` `[-0.0017,+0.0018]`) | `0.60095` (`-0.00104` `[-0.0034,+0.0002]`) | `0.83364` (`+0.00048` Z320) | `4.2e-2* / 0.0` | `0.68164 / 0.09510 / 0.144` PASS |
| `su_d10x_v1_only` | `0.77786` (`+0.00026`) | `0.74188` (`+0.00020`) | `0.71022` (`+0.00066` `[-0.0002,+0.0021]`) | `0.60210` (`+0.00011` `[-0.0001,+0.0004]`) | `0.83267` (`+0.00052` Z320) | `4.2e-2* / 0.0` | `0.68164 / 0.09510 / 0.144` PASS |
| `f45_qse_exp + su_d10x_v1_v3` | `0.77761` (`+0.00001`) | `0.74158` (`-0.00011`) | `0.70927` (`-0.00029` `[-0.0021,+0.0015]`) | `0.60177` (`-0.00021` `[-0.0030,+0.0019]`) | `0.83287` (`-0.00047` Z320) | `4.2e-2* / 0.0` | `0.68186 / 0.09513 / 0.152` PASS |
| `f45_qse_exp + su_d10x_v1` | `0.77766` (`+0.00006`) | `0.74177` (`+0.00008`) | `0.70985` (`+0.00030` `[-0.0007,+0.0018]`) | `0.60171` (`-0.00028` `[-0.0031,+0.0018]`) | `0.83187` (`-0.00047` Z320) | `4.2e-2* / 0.0` | `0.68186 / 0.09513 / 0.152` PASS |

*\*Note on `W1 known-CE max diff = 4.2e-2` on SpecUni arms:* per-model raw scores on all 1,831 known-CE W1 queries had exact `0.0 ULP` difference (`overlap(patched_qids, known_qids) == 0`); the `1/24 = 0.0417` single-query rank flip arose solely because `combine_specuni_ensemble(..., mode="global_sd")` divides by the panel-wide standard deviation across all 2,736 queries (a 0.4% global-SD shift from the 904 patched queries shifted known-CE ensemble scores by `4.2e-3`).

#### 4. Causal Diagnosis (Why Cross-Engine Scalar/Posterior LCE Transfer Failed)
1. **Premise falsified on 5 of 8 target models:** `SpecUni ZeroCE-3` (`v25/v26/v28`) and `TreeCross-v3` ALREADY have native `use_latent_ce=True, ce_dropout=0.45`, and `Forward-v4.5` ALREADY runs a 6-point `NAN_CE_GRID=(10,20,30,40,50,65)` + `stock NaN` hierarchical EM+LSE in `score_forward_tta_live`. Replacing native energy-uncertainty marginalization with a scalar point estimate from `Forward-v5` strictly hurts (`v25 -0.020`, `v26 -0.008`, `v28 -0.007` on H1; `TreeCross-v3` SwapGuard FAIL `perm=0.1117`).
2. **The `ce=NaN` Library-Conditioning Trap (explains the opposite signs between `H1`/`NP500` and `W1 0%-CE`):**
   - In `corpus/spectra_store`, `enveda-180` (`822k` scans) and `pluskal_ms2` (`528k` scans) have `0.0%` missing CE, while `gnps` (`214k` scans, `100%` missing CE), `spectraverse` (`51k`, `92.4%` missing CE), and merged `massbank`/`riken` (`2.3-3.0x` median peak count when missing CE) supply nearly all naturally missing-CE training scans.
   - Therefore, legacy non-`ce_dropout` trunks (`data10x_v1`, `data10x_v3`) learned `ce=NaN` as an **in-distribution conditioning token for GNPS / SpectraVerse / merged-energy spectra**, NOT an unconditioned OOD fallback.
   - On **true single-CE Enveda scans with stripped CE** (`H1`, `NP500-Z320`, `NP500-mask180`), `ce=NaN` misrouted single-CE scans into the merged-GNPS distribution, so injecting `ce_raw_hat` gave `+0.009..+0.026` standalone gains.
   - On **`W1 0%-CE` (`878q`: 591 GNPS, 128 SpectraVerse, 110 MoNA, 43 RIKEN)**, overwriting `ce=NaN` with a sharp single-energy scalar destroyed the learned merged/GNPS conditioning (`data10x_v1`: `-0.0247` on GNPS, `-0.0602` on SpectraVerse, `-0.0336` on RIKEN; `-0.0640` on `4+`-scan bags), and `Forward-v4.5` also fell below its own `NAN_CE_GRID` EM (`0.28890` vs `0.28211`/`0.26856`).
3. **Full-stack `v13` attenuation:** Because `v13` already combines `Forward-v5 LCE`, `ZeroCE-3 SpecUni`, `E2E-v2-ZeroCE`, and native-LCE `TreeCross-v3`, patching the 1–2 remaining legacy trunks yields at most `+0.00011..+0.00070` on H1 (`95% CI` spanning 0) and `+0.00012..+0.00026` on BMG — nowhere near justifying the standalone W1 `0%-CE` regression, SwapGuard right-MRR dip (`-0.0027`), and serving complexity of splitting `SpecUni`'s shared chunk-packing cache.
4. **Actionable takeaway:** Lifting `H1` (`0.602`) and `H2-ExtZeroCE` (`0.517`) requires replacing legacy `ce_drop=0.0` trunks (`data10x_v1`, `data10x_v3`, `v7_arch`) with genuinely `ce_dropout + LatentCE`-trained trunks (e.g., `v29-CleanScratch` / `ZeroCE` retrains) rather than post-hoc scalar CE transfer from `Forward-v5`.

#### 5. Compute, VRAM & Peak RSS Receipts (vs Predictions)
- **Stage 1A (`Forward-v5` `q_se` + `Forward-v4.5` trunk-once, 5 panels):** ~20 min GPU wall total (note: discovered and fixed a 50x `Forward-v4.5` slowdown caused by `configure_fp16()` setting `torch.use_deterministic_algorithms(True)` -> `2.56 s/batch` vs `0.13 s/batch`), peak VRAM `<= 4.0 GiB`.
- **Stage 1B (`SpecUni` + `TreeCross-v3`, H1 + NP500 + SwapGuard):** H1 `468s` (`peak_anon 3.33 GB`), NP500+SG `1,490s` (`peak_anon 4.33 GB`); raw `score_specuni_panel_multi` peaked at `15.5-16.9 GiB` VRAM without `max_frags_per_unit=120_000`.
- **Stage 2 (`W1 0%-CE` `904q`, `86,697` rows, clean CPU/GPU split):**
  - `Forward-v5 q_se`: `227.0s`, `3.74 GiB` VRAM; `Forward-v4.5`: `155.8s`, `4.04 GiB` VRAM.
  - `prep`: `21.7s` CPU (`peak_anon 1.72 GB` of `12G`); `union_ann`: `10s` GPU; `pack_lib`: `170.4s` CPU (`peak_anon 9.56 GB` of `12G` — separating CPU `pack_lib` from the GPU lease fixed an earlier 9G host-memory thrash on `mlq 32432`).
  - `score_su` (`data10x_v1 + data10x_v3` via `score_v10_native_specuni`, `max_frags_per_unit=120_000`): `170.9s` (`85.1s`/model), **`peak_vram_gib = 2.981 GiB`** (T4-safe).
- **Full-stack `v13` gate (`eval_v13_final_gate.py`, 10 arms + 5,000-draw bootstraps):** `274s` CPU, `peak_anon 7.79 GB` of `10G`.
- Scratch cleaned from `3.9 GB` to `48 KB` (retaining only the 4 cited JSON receipts); zero production code modified on this NO-GO branch.
