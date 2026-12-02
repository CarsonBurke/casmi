---
date: 2026-12-01
line: v10-native
arm: top1-calib
status: completed
topics: decision-layer-2q, neural-ranker, kaggle-serving, c3-absent-truth
code: src/casmi/v10_native/serve.py, scripts/v10_native/eval_h1_np500_w1.py, tests/test_v10_native.py
result: "v10-top1-calib (shift-centered global-sd ensembling replacing per-query unit-variance z-scoring in combine_specuni_ensemble + Bayesian prior-shift pi_bias=-2.40 / w_hm_adv=0.35 in V10NativeDecisionParams, ZERO extra models/DOF/LightGBM/s2/pc_sids) STRICTLY DOMINATES v10-Native Arm D baseline across ALL 3 unsealed panels: H1 (154q, 100% Zero-CE) 0.61816->0.62570 (+0.00754, Top-1 53.25%->53.90% +0.65pp, Top-5 73.38%->74.03% +0.65pp, R@25 83.77%->84.42%, +0.06497 vs v9.1), NP500 (500q) 0.73602->0.75204 (+0.01602, Top-1 63.20%->65.60% +2.40pp, Top-5 86.60%->87.00% +0.40pp), SwapGuard (NP500-k64) 0.66375/0.09538/rho 0.11421 -> 0.66472/0.09592/rho 0.11352 PASS. Autopsy of Top-5-not-Top-1 gaps (H1 32q, NP500 115q) isolated: (1) hyp (written/edit) stealing Rank-1 on 100% wrong calls (3/3 H1, 16/16 NP500; 2/32 H1 & 8/115 NP500 Top-5-not-Top-1) due to log(80/16)=+1.61 softmax denominator asymmetry canceling pi_bias=-1.60; (2) per-query z-scoring in combine_specuni_ensemble flattening confident Rank-1 margins (global_sd alone adds +0.00334 H1 / +0.00546 NP500 / +0.00097 SwapGuard right); (3) DB-vs-DB NP500 gap (106/115) is 59.4% c2-right / SpecUni-overturned, whereas preserving global scale inside allocate_v10_native_slots or adding Head-1 ll_fwd trades H1 for NP500 and was rejected. Zero-CE audit: v21_zeroce_peakduel_c1rag is #1 solo on Zero-CE H1 (0.63485 RAG / 0.65056 NoRAG, SwapGuard 0.64809/0.09746/rho 0.12118 PASS)."
---

## 2026-12-01: top1-calib (v10-native) — Top-1 Sharpness & Zero-CE Resilience Autopsy + Low-DOF Calibration

### Question & Prior Context
From `casmi.records find v10`:
- `2026-12-01_v10-native_v2.md` & `v10-release rc1` (`data/tmp/v10_release_rc1_20261201/unsealed_arms/eval_summary.json`): Pure `v10-Native` `Arm D` (`v19_peakduel_s3_c1rag + data10x_v3_c1rag + data10x_v1_c1rag + v7_arch_c1_unified_v3`, zero LightGBM/`s2`/`e0`/`Fwd`/`pc_sids`) achieves `H1 0.61816` (`+0.05743` vs `v9.1`), `SwapGuard 0.66381 / 0.09537 / rho 0.11724 PASS`, yet on `NP500` achieves `0.73596` (`Top-1 0.632, Top-5 0.866`) vs `v9.1` `0.83070` (`-0.09474`).
- Why is `v10-Native` losing Top-1 sharpness relative to its strong Top-5 on unsealed `NP500` (`500q`) and `H1` (`154q`)?

### Pre-Run Hypotheses & Predictions
1. **Autopsy of Top-1 vs Top-5 gap (`rank in [2..5]`):**
   - Hypothesis (a): `edit`/`written` hypotheses (`hyp=True`) may steal Rank-1 from true DB members on some queries when `pi(q)` is elevated (`p_absent_mean ~ 0.48`), or conversely `tau_m`/`tau_h` miscalibration distorts cross-channel Rank-1.
   - Hypothesis (b): Within DB members (`member=True`), `w_c2 * c2_sig` (`w_c2_p50 ~ 1.21`, with `c2_sig = 0.8*z_q + 0.2*z_pmi`) vs `z_su` (`_z_col(specuni_rag, ("qid", "hyp"))`) may over-promote or under-promote competing DB members, OR `z_su` clipping/normalization flattens sharp Rank-1 vs Rank-2 `SpecUni` margins (`_z_col` divides by within-channel std and clips at 5.0; `combine_specuni_ensemble` also z-scores per query before averaging).
   - Hypothesis (c): `specuni_fwd` (Head-1 `ll_fwd` already computed inside `SpecUni` at zero extra GPU cost!) and `specuni_norag` are currently unused in `allocate_v10_native_slots`. Adding a clean low-DOF physics term (`specuni_fwd`) or replacing per-query variance normalization with shift-centered / temperature-scaled logits may sharpen Top-1 without hurting `H1` or `SwapGuard`.
2. **Predicted outcomes:**
   - On `NP500` (`500q`), we predict the majority (>70%) of Top-5-not-Top-1 losses are DB-vs-DB member swaps rather than `hyp` steals, because `pi_p50 ~ 0.10`, and that `w_c2` / `z_q` vs `specuni_rag` / `specuni_fwd` / margin-preserving scaling will explain a substantial share of the Top-1 gap.
   - On `H1` (`154q`), `hyp` steals may be non-trivial or `w_c2` may actively hurt Top-1 (since `w_c2=0` previously lifted `H1` by `+0.024`).
   - Any candidate fix must be low-DOF, strictly zero `pc_sids`/LightGBM/`s2`/`e0`/`Fwd-v4/v5`, improve BOTH unsealed `H1` and `NP500` Top-1 & MRR@25, and keep `SwapGuard PASS` (`perm <= 0.100, median_rho <= 0.250`).
3. **Compute & Memory Estimate:**
   - Phase 1 (CPU autopsy & decision-layer sweeps on cached `data/tmp/v10_release_rc1_20261201/unsealed_arms/{h1,np500}/scored_slate.parquet`): `< 10 s` wall, `< 0.5 GiB` peak RSS (analytic minimum: ~50 MB parquet read + numpy ops over 62.8k rows).
   - Phase 2 (if per-model raw logits or Zero-CE scoring is needed on GPU): bounded to unsealed `H1` + `NP500` only, never touching sealed `H2`.


### 2026-12-02 · Measured Results (Unsealed Panels ONLY: `H1`, `NP500`, `SwapGuard`; ZERO sealed `H2` access)

#### 1. Top-1 vs Top-5 Autopsy on Cached `v10-release rc1` Slates (`H1` 154q, `NP500` 500q)
- **Baseline (`rc1` 5-model slate):**
  - `H1` (`154q`, 100% Zero-CE): `MRR@25 = 0.61465`, `Top-1 = 52.60% (81/154)`, `Top-5 = 73.38% (113/154)`, `R@25 = 83.77%` (`32` queries in `rank 2..5`).
  - `NP500` (`500q`): `MRR@25 = 0.73814`, `Top-1 = 63.60% (318/500)`, `Top-5 = 86.60% (433/500)`, `R@25 = 94.00%` (`115` queries in `rank 2..5`).

| Autopsy Breakdown (`truth_rank in [2..5]`) | `H1` (`n = 32`) | `NP500` (`n = 115`) |
| :--- | :---: | :---: |
| (a) `hyp` (`written`/`edit`) stole Rank-1 from DB member | `2/32 (6.2%)` | `8/115 (7.0%)` (5 written, 3 edit) |
| Total queries where `hyp` took Rank-1 (all wrong steals) | `3/154 (1.9%)`, `3/3` wrong (`-0.0075` MRR) | `16/500 (3.2%)`, `16/16` wrong (`-0.0079` MRR) |
| (b) DB member beat DB member | `30/32 (93.8%)` | `106/115 (92.2%)` |
| — same formula as Rank-1 | `29/30 (96.7%)` | `98/106 (92.5%)` |
| — `c2` overturned `specuni_rag` (`truth > R1` on `specuni_rag`) | `6/30 (20.0%)` | `3/106 (2.8%)` |
| — `specuni_rag` overturned `c2` (`truth > R1` on `c2 q`) | `8/30 (26.7%)` | `66/106 (62.3%)` (`63/106 = 59.4%` raw `q`) |
| — both `specuni_rag` and `c2` lost to Rank-1 | `15/30 (50.0%)` | `37/106 (34.9%)` |
| — `truth > R1` on `specuni_fwd` (Head-1 `ll_fwd`) | `8/30 (26.7%)` | `32/106 (30.2%)` |
| (c) DB member beat true `hyp` (`edit`/`written`) | `0/32 (0.0%)` | `1/115 (0.9%)` |

**Root causes isolated:**
1. **Cross-channel denominator & prior-shift bias:** `log_softmax` over `m_cnt = 80` vs `h_cnt = 16` gives `hyp` a `~log(80/16) = +1.61` nat boost that cancels `pi_bias = -1.60`, while 50/50-trained `specuni_p_absent` has mean `~0.48–0.50` on DB-present panels and `h1_su > m1_su` on `53.2%` of queries. Setting `pi_bias = -2.40` (matching ~8% DB-absent base rate `logit(0.08) = -2.44`) and `w_hm_adv = 0.35` eliminates false Rank-1 steals while preserving `hyp` promotion when `p_absent` is genuinely high.
2. **Per-query unit-variance z-scoring in `combine_specuni_ensemble`:** Each checkpoint has a nearly panel-invariant logit scale `global_sd` (`v19`: `3.13/2.89`, `d10x_v3`: `4.16/3.88`, `d10x_v1`: `3.96/3.88`, `v7`: `2.87/2.90`, `v15`: `3.01/2.80`, `v21`: `3.23/3.13` on `H1`/`NP500`). Dividing by per-query `std_q` amplifies uncertain models on sharp queries and flattens confident Rank-1 margins. Replacing `_z_per_group` with shift-centered global-scale normalization (`(x - mean_q(x)) / global_sd`) preserves exact per-model affine invariance while sharpening Top-1 on all three panels.
3. **Rejected trade-offs:** Removing the second per-query variance norm inside `allocate_v10_native_slots` (`lam_glob > 0`) or adding a direct `specuni_fwd` term (`w_fwd = 0.15`) lifted `NP500` further (up to `0.7695`, Top-1 `67.8%`) but traded `H1` (`0.6257 -> 0.6142`), so both were rejected to prevent panel trade-offs.

#### 2. Per-Model 6-Checkpoint GPU Dump & Before/After Validation (`mlq 31395` + `mlq 31397`)
- Solo member-only raw-logit performance + SwapGuard (`NP500-k64`):
  - `v19_peakduel_s3_c1rag`: `H1 0.59837` (`NR 0.62207`) | `NP500 0.64315` | `SG 0.63211 / 0.09603 / rho 0.13535 PASS`
  - `data10x_v3_c1rag`: `H1 0.62832` (`NR 0.63993`) | `NP500 0.64479` | `SG 0.65593 / 0.09560 / rho 0.12338 PASS`
  - `data10x_v1_c1rag`: `H1 0.61732` (`NR 0.65219`) | `NP500 0.64515` | `SG 0.65792 / 0.09811 / rho 0.14342 PASS`
  - `v7_arch_c1_unified_v3`: `H1 0.59934` (`NR 0.60032`) | `NP500 0.62859` | `SG 0.64927 / 0.09632 / rho 0.12682 PASS`
  - `v15_clean_ce_rag6ep`: `H1 0.61229` (`NR 0.61223`) | `NP500 0.61766` | `SG 0.64860 / 0.09378 / rho 0.12164 PASS`
  - `v21_zeroce_peakduel_c1rag`: **`H1 0.63485` (#1 solo Zero-CE!, `NR 0.65056`)** | `NP500 0.63371` | `SG 0.64809 / 0.09746 / rho 0.12118 PASS`

| Configuration (`Arm D`: `v19 + d10x_v3 + d10x_v1 + v7`) | `H1` MRR@25 (T1 / T5) | `NP500` MRR@25 (T1 / T5) | `SwapGuard` (`right / perm / rho`) |
| :--- | :---: | :---: | :---: |
| Baseline (`z_per_query` + `pi_bias=-1.60, w_hm_adv=0.65`) | `0.61816` (`53.25% / 73.38%`) | `0.73602` (`63.20% / 86.60%`) | `0.66375 / 0.09538 / 0.11421 PASS` |
| + `global_sd` only (`combine_specuni_ensemble`) | `0.62150` (`53.90% / 72.73%`) | `0.74148` (`64.00% / 86.80%`) | `0.66472 / 0.09592 / 0.11352 PASS` |
| + `global_sd` + `pi_bias=-2.40, w_hm_adv=0.35` (**Shipped**) | **`0.62570` (`53.90% / 74.03%`)** | **`0.75204` (`65.60% / 87.00%`)** | **`0.66472 / 0.09592 / 0.11352 PASS`** |
| **Delta vs Baseline (4-model, zero extra GPU cost)** | **`+0.00754` (`+0.65pp / +0.65pp`)** | **`+0.01602` (`+2.40pp / +0.40pp`)** | **`+0.00097 right / -0.00069 rho PASS`** |
| Diagnostic: `Arm D + v21_zeroce` (5-model, `global_sd` + `cal_pi`) | `0.62731` (`53.90% / 74.03%`) | `0.74772` (`64.80% / 87.60%`) | `0.66443 / 0.09670 / 0.11677 PASS` |

#### 3. Verification & Cleanup
- Implemented `_center_global_scale` (`mode="global_sd"` default in `combine_specuni_ensemble`) and calibrated `pi_bias=-2.40`, `w_hm_adv=0.35` in `src/casmi/v10_native/serve.py`, plus `--save-per-model` in `scripts/v10_native/eval_h1_np500_w1.py` and unit tests in `tests/test_v10_native.py`.
- Scratch under `data/tmp/v10_top1_calib_20261201/` deleted after recording.
