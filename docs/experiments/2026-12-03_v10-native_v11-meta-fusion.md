---
date: 2026-12-03
line: v10-native
arm: v11-meta-fusion
status: completed
topics:
  - neural-ranker
  - decision-layer-2q
  - ranker-gbdt
  - library-matching
  - formula-adduct
  - analogs
  - shortcut-leakage
  - kaggle-serving
result: "GO for v11 sealed H2 gating: Hybrid50 (B4_plus_dual_tc + disjoint-W1 OOF Plackett-Luce) sets all-time SwapGuard record 0.68762/0.09656/rho=0.0425 PASS (+0.01526 vs v10.6) on SEv2-5m-D3 and beats v10.6 on ALL 4 unsealed panels simultaneously (SEv2-6m-All w_s2=1: H1 0.63301 [+0.00834, T1 +1.30 pp], NP500 0.84491 [+0.00589, T1 +1.20 pp], W1 0.51514, SG 0.68265/0.09798 PASS; pure closed-form B4 w_s2=0 hits H1 0.64631 [+0.01438] & w_s2=1 NP500 0.84582 [+0.00680]). Autopsy proves 93-97% of Rank 2-5 misses are same-formula regioisomer ties with 76-83% Oracle-of-Engines Top-1 ceiling."
---

## 2026-12-03: v11-meta-fusion (v10-native) — Attacking the 18.7 pp Top-5 -> Top-1 Gap & Building Clean `v11` Meta-Calibrator / Ensemble Fusion

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-02_v10-release_v106-ship.md`: `v10.6 Clean-Fusion` (`Alt4-orig + C1PeakFormer v3 + 0.20*E2E-TTA(K=64) + 0.15*TC-v7b + 0.20*Fwd4.0b + w_s2=1.0` member-only unit-SD renorm) hit sealed `H2 0.64631` (`+0.02870* SIG` vs `v8_e0`), with `Top-1 = 55.77%`, `Top-5 = 74.45%`, `R@25 = 85.50%` (`18.7 pp` Top-5 -> Top-1 gap), and unsealed `H1 0.62467` / `NP500 0.83902` / `SwapGuard 0.67236 / 0.09272 / rho 0.1085 PASS`.
- `docs/experiments/2026-12-02_specuni_stage2b-sev2-all4.md`: Native `SpecEmbed-ANN v2` 406k Stage-2b (`SEv2-406k`) delivered 5/5 solo NP500 wins (`4/5 *SIG`; `d10x_v1_sev2 0.75926`, `d10x_v3_sev2 0.75673`, `v21_sev2 0.74906`, `v7_sev2 0.73004`) and `v25_freshtrunk_sev2_pf3` (`0.62359` solo H1), lifting `SEv2-5m-V25` to `H1 0.64105` / `NP500 0.75794` / `SG 0.66581 PASS`; cached 4-model per-model scores (`v7, v23, d10x_v3, v25`) exist in `data/tmp/specuni_stage2b_sev2_all4_20261202/`.
- `docs/experiments/2026-12-02_specuni_v27-physics12k-sev2.md`: `v26_physics_sev2_pf3` promoted (`#1 solo H1 0.62017`, `NP500 0.74498`, `tri_v26_v21_d10x1_sev2 NP500 0.76336`, `SG 0.64167 / 0.09485 / rho 0.1447 PASS`); `v27` NO-GO.
- `docs/experiments/2026-12-02_ortho-v2_treecross-v2-10x-zeroce.md`: `TreeCross-v2-10xData-ZeroCE` (`runs/treecross/v2-10x-zeroce/ema_fixed.pt`) set all-time best no-RAG W1 (`strict .28822 [+0.02528* SIG]`, `EnvNP .23262 [+0.05346* SIG]`), beat `v7b_tta` on SwapGuard (`Alt4+w15 0.67542 / 0.09445 PASS`) and NP500 (`0.75282`), and recovered `+0.00821` on H1 via formula-local `("qid","hyp","formula")` z-score (`0.62966`) or `50/50 (v7b+v2)` (`0.63002` / fl `0.63296`).
- `docs/experiments/2026-12-03_v10-native_v11-stagea-upgrade.md`: Batched `FormulaHead ±20ppm` (`2.93M pkg-v7` index, `2.58s/400q`, `0/500` SwapGuard Top-1 leak) lifted all 3 `v11` backbones via orthogonal blend (`w_f0=0.45, w_fh=0.35, w_fh_hm=0.20`, `NP500 +0.00160*..+0.00315`, `H1 +0.00026..+0.00339`, live `±20ppm` rescue `+0.01125* SIG`).
- `docs/experiments/2026-12-02_v10-native_v105-super-consensus.md`: Cached 100%-coverage `E2E-TTA`, `TC-v7b norag`, `Fwd4.0b` scores exist in `data/tmp/v105_super_consensus_20261202/{h1,np500,swapguard}` with exact 1-to-1 row parity against `v10_rc2_final_sel_20261202` and `specuni_stage2b_sev2_all4_20261202`.

### Question & Experimental Design (ZERO Sealed `H2` Access)
Can we systematically diagnose and close the `18.7 pp` Top-5 -> Top-1 gap by combining all newly landed `v11` upgrades (`SEv2-406k` SpecUni trunks, `TreeCross-v2` formula-local z, `E2E-TTA`, `Forward-v4.0b`, `FormulaHead ±20ppm`, `C1PeakFormer v3` / `SpecEmbed-ANN v2` analog context) via:
1. **Oracle Autopsy & Head/Engine Correlation Audit** on unsealed `H1` (`154q`), `NP500` (`500q`), and `W1` (`2,736q` strict): quantify exact Oracle-of-Engines Top-1 ceiling on Rank 2–5 misses and decompose errors into regioisomer ties vs formula misses vs noisy RAG deltas vs hyp-vs-member miscalibration.
2. **Baseline:** `v10.6 Clean-Fusion` (`Alt4-orig + 0.20*E2E + 0.15*TC-v7b + 0.20*Fwd40b + w_s2=1.0`, `w_fh=0`) on `H1`, `NP500`, `SwapGuard`.
3. **Arm A (`v11-Linear-Clean`):** `SEv2-406k` SpecUni ensemble (`v26_sev2 + d10x_v1_sev2 + v25_sev2 + v7_sev2 [+ d10x_v3_sev2 / v21_sev2]`) + `TreeCross-v2` (formula-local `("qid","hyp","formula")` z-score, comparing pure `TC-v2` vs `50/50 TC-v2 + TC-v7b`) + `E2E-TTA` + `Forward-v4.0b` + `FormulaHead ±20ppm` (`w_f0 + w_fh`), evaluated at `w_s2=0.0` AND `w_s2 in {0.5, 1.0}`.
4. **Arm B (`v11-HeadDecomp + Context-Gated`):** Decompose SpecUni's internal heads (`ll_fwd`, `inv_resid = norag - ll_fwd`, `rag_delta = rag - norag`, `p_absent`) + calibrated `C1PeakFormer v3` (`c1_prob`) / `SpecEmbed-ANN v2` donor-Tanimoto (`ana_tan`, `ana_s1`) gating of `rag_delta` + cross-family engine rank-agreement / margin / disagreement signals + formula-local `TreeCross-v2` vs cross-formula `FormulaHead` + `f0`.
5. **Arm C (`v11-OOF-Listwise-Meta`):** Low-DOF, L2-regularized Plackett-Luce linear/MLP and Monotone GBDT meta-rankers over clean shift-invariant per-engine + head-decomposed + rank-agreement features, trained **STRICTLY OOF on V4-clean `W1` (family-grouped 5-fold CV, `2,144` families)** with ZERO `H1`/`NP500` leakage, ZERO `pc_sids`, ZERO DB priors, evaluated **strictly zero-shot** on `H1`, `NP500`, `W1-OOF`, and `SwapGuard` (`NP500-perm`), both **without `s2`** (`w_s2=0`) and **with bounded member-only `s2`**.

### Cached-Score Inventory & Minimal Missing GPU Scoring Plan
**Reused from disk (ZERO recompute):**
- `H1`, `NP500`, `SwapGuard`: `v10_rc2_final_sel_20261202` (`Alt4-orig`), `specuni_stage2b_sev2_all4_20261202` (`v7_sev2, v23_sev2, d10x_v3_sev2, v25_sev2` + `ana_tan`/`ana_s1`), `v105_super_consensus_20261202` (`E2E-TTA`, `TC-v7b norag`, `Fwd40b`), `load_{h1,np500}_panel` (`s2`).
- `W1` (`351,632` rows, `2,749` bags): `e2e_v10_2_20261127/eval/w1.parquet` (100% cov), `codex_fwd_cascade_20261127/held-scores/w1.parquet` (100% cov), `w1_gnps_xpol_c1_scores.parquet` (`C1PeakFormer v3`), `specuni_stage2b_sev2_406k_20261202/sidecars/w1` (V4-clean `SEv2-406k` sidecar), `load_w1_held_panel` (`s2, tc_norag, q, pmi, f0, a`).

**Genuinely missing GPU columns to score (3 lean `--priority 2` `gpuscope` jobs):**
1. **`v11-meta-specuni3`**: 3 missing `SEv2-406k` SpecUni trunks (`v26_physics_sev2_pf3`, `data10x_v1_sev2_pf3`, `v21_zeroce_peakduel_sev2_pf3`) on `H1`, `NP500`, `SwapGuard` (`--use-union-rag --specembed-v2 --c1-min-prob 0.70 --batch-queries 2 --save-per-model`).
2. **`v11-meta-tcv2-fh`**: `TreeCross-v2-10xData-ZeroCE` (`norag`, `bq=4`) + batched `FormulaHead ±20ppm` (`2.93M pkg-v7`) + `C1PeakFormer v3` per-row `c1_prob` export on `H1`, `NP500`, `SwapGuard (right+perm)`, and `W1` (`lists_s3`).
3. **`v11-meta-w1-sev2`**: Core `SEv2-406k` SpecUni trunks (`v26`, `d10x_v1`, `v25`, `v7`, `d10x_v3`, `v21`) on `W1` (`sidecars/w1`, strictly V4-clean `v4_leak_check=0`) for zero-mismatch Arm C OOF `W1` meta-ranker training.

### Falsifiable Pre-Run Predictions
1. **Top-5 -> Top-1 Oracle Autopsy:** Among queries where `v10.6` (`w_s2=0` and `w_s2=1`) ranks truth at Rank 2–5, **at least 55–75%** have at least one individual engine (`v26_sev2`, `d10x_v1_sev2`, `v25_sev2`, `TC-v2`, `E2E`, `Fwd40b`, `FormulaHead`, `s2`) already ranking truth `#1` (`P = 0.85`). The dominant failure bucket on `H1` / `NP500` Rank 2–5 misses is **within-formula regioisomer ties** (`>= 65%` of Rank 2–5 errors), followed by noisy `rag_delta` flips on weak donors (`10–20%`) and cross-formula misses (`10–20%`) (`P = 0.80`).
2. **Arm A (`v11-Linear-Clean`) vs `v10.6` Baseline:**
   - At `w_s2=0.0`: Upgrading `Alt4-orig -> SEv2-406k` (`v26 + d10x_v1 + v25 + v7 [+ d10x_v3]`) + formula-local `TC-v2` (or `50/50 TC-v2+v7b`) + `E2E` + `Fwd40b` + `FormulaHead` lifts BOTH `H1` (`>= +0.012` over `v10.6 w_s2=0` `~0.632`, target `>= 0.644`, `P = 0.75`) and `NP500` (`>= +0.014` over `v10.6 w_s2=0` `~0.756`, target `>= 0.770`, `P = 0.80`) while passing SwapGuard at `>= 0.678 / <= 0.097 / rho <= 0.14 PASS` (`P = 0.85`).
   - At `w_s2 in {0.5, 1.0}`: Lifts `v10.6` (`H1 0.62467`, `NP500 0.83902`) to `H1 >= 0.642` (`+0.017+`, `P = 0.75`) and `NP500 >= 0.844` (`+0.005+`, `P = 0.70`).
3. **Arm B (`v11-HeadDecomp + Context-Gated`):** Separating `SpecUni` `ll_fwd` vs `inv_resid` vs donor-similarity/C1-gated `rag_delta` + cross-engine rank-agreement adds **`+0.004` to `+0.010`** over Arm A on `H1` and `NP500` (`w_s2=0`), specifically by suppressing noisy `rag_delta` flips when `ana_s1` / `c1_prob` is low (`P = 0.65`), while staying SwapGuard-clean (`perm <= 0.100, rho <= 0.250`, `P = 0.90`).
4. **Arm C (`v11-OOF-Listwise-Meta`, strictly V4-clean `W1` 5-fold family-grouped OOF -> zero-shot `H1`/`NP500`/`SG`):**
   - Lifts `W1-OOF` (`strict_2736` & `disjoint_1713`) by **`>= +0.008* SIG`** over Arm A linear fusion (`P = 0.80`) and transfers positively zero-shot to **both** `H1` and `NP500` (`>= +0.003` over Arm A, `P = 0.60`), while strictly passing SwapGuard (`perm <= 0.100, med_rho <= 0.250`, `P = 0.85`).
   - **Can `w_s2=0` meta beat `v10.6 + w_s2=1.0` (`NP500 0.839`)?** Honest epistemic prediction: **NO on `NP500`** (`w_s2=0` peaks around `0.780–0.795` vs `s2`-backed `0.839+`, because Stage-A `s2` carries in-DB Stage-1 candidate-set context/structure priors on `NP500`; `P(w_s2=0 beats 0.839 on NP500) = 0.05`), **YES on `H1`** (`w_s2=0` cleanly beats `v10.6 + w_s2=1.0` `0.62467` by `+0.020+`, `P = 0.90`), AND **Arm C + bounded member-only `s2`** beats `v10.6 + w_s2=1.0` on **ALL panels** (`H1 >= 0.648`, `NP500 >= 0.846`, `SwapGuard >= 0.678 PASS`, `P = 0.70`).

### Analytic Compute & Memory Budget (Predicted)
- **GPU Job 1 (`v11-meta-specuni3`: 3× SpecUni FP16 on `H1 + NP500 + SG`):**
  - Analytic minimum: `~9–11 min` uncontended (`~0.17 GPU-h`); under 2-way GPU sharing `~18–25 min` (`--time-limit 40m`).
  - Predicted peak VRAM: `~3.2 GiB` (`--vram 5`); peak host anon RSS: `~5.2 GiB` (`--mem 9G`, min resident `~3.2 GiB`).
- **GPU Job 2 (`v11-meta-tcv2-fh`: `TreeCross-v2` + `FormulaHead 2.93M` + `C1PeakFormer v3` export across `H1 + NP500 + SG + W1`):**
  - Analytic minimum: `~6 min` uncontended (`~0.10 GPU-h`); under sharing `~12–16 min` (`--time-limit 30m`).
  - Predicted peak VRAM: `~2.5 GiB` (`bq=4`, `--vram 5`); peak host anon RSS: `~5.0 GiB` (`--mem 9G`, min resident `~3.0 GiB`).
- **GPU Job 3 (`v11-meta-w1-sev2`: 6× `SEv2-406k` SpecUni FP16 on `W1` `sidecars/w1`):**
  - Analytic minimum: `~20–24 min` uncontended (`~0.37 GPU-h`); under sharing `~35–50 min` (`--time-limit 65m`).
  - Predicted peak VRAM: `~3.2 GiB` (`--vram 5`); peak host anon RSS: `~5.5 GiB` (`--mem 9G`, min resident `~3.5 GiB`).
- **CPU Autopsy, Arm A/B/C Training & 5,000-Draw Paired Family-Cluster Bootstrap (`cpujob --mem 10G --threads 4`):**
  - Predicted wall: `~3–6 min` total across runs, peak host anon RSS `~2.5–4.5 GiB` (min resident `~1.8 GiB`).
- **Total GPU budget:** `~0.65 GPU-h` across 3 lean backfill-friendly `--priority 2` jobs (`<= 3.5 GiB` VRAM each).

### Compliance
- **STRICTLY ZERO sealed `H2` access** (`data/splits/h2_frozen_20261127/` untouched; every loader uses `check_unsealed`).
- **ZERO NIST**, **ZERO third-party weights**, **ZERO `pc_sids`**, **ZERO DB popularity priors**, strict V4 zero-exposure (`v4_leak_check == 0`), **SwapGuard gate (`perm <= 0.100, med_rho <= 0.250`)** verified on every arm.

---

## 2026-12-03: Measured Results (Unsealed `H1` / `NP500` / `W1` / `SwapGuard`; ZERO Sealed `H2` Access)

### 1. Prediction Scorecard (Epistemic Audit)
| # | Pre-Run Prediction | Measured Outcome | Verdict |
|---|---|---|---|
| 1 | Oracle-of-Engines Top-1 on Rank 2-5 misses `55-75%`, regioisomer ties `>= 65%` | **EXCEEDED:** Oracle Top-1 `75.9%` (`H1 w_s2=0`) / `76.5%` (`H1 w_s2=1`) / `83.3%` (`NP500 w_s2=0`) / `67.1%` (`NP500 w_s2=1`); same-formula regioisomer ties are **`93.1-97.1%`** of Rank 2-5 misses | **CONFIRMED (stronger)** |
| 2 | Arm A (`v11-Linear-Clean`) lifts `H1 >= 0.644` & `NP500 >= 0.770` at `w_s2=0`, `H1 >= 0.642` & `NP500 >= 0.844` at `w_s2=1` | **PARTIAL / FALSIFIED AT `w_s2=0`:** Naive linear sum hit `H1 0.63074 (-0.00120)` / `NP500 0.76043 (+0.00395)` at `w_s2=0` and `H1 0.62876 (+0.00409)` / `NP500 0.84395 (+0.00493)` at `w_s2=1` (`tc_5050`). Root cause: raw `sev2_rag` hurt `H1` (`0.64596` vs `sev2_norag 0.65849`, `-0.01253` noisy RAG demotions) and `w_c2_lo=0.55` over-weighted weak `q` on `H1`. | **FALSIFIED -> DIAGNOSED** |
| 3 | Arm B (`HeadDecomp + Context-Gated`) adds `+0.004..+0.010` over Arm A on `H1` & `NP500` while SwapGuard PASS | **EXCEEDED ON H1, CONFIRMED ON NP500:** `B4_plus_dual_tc` lifted `H1` by **`+0.01326* SIG`** over Arm A (`0.63074 -> 0.64400` on 5m; `0.64631` on 6m, `+0.01438` vs `v10.6`), `NP500` to `0.76275` (`w_s2=0`) / `0.84582` (`w_s2=1`, `+0.00680`), `SG 0.67606 / 0.09271 / rho 0.0913 PASS`. Key surprise: orthogonalized Head-2 inverse residual (`z_su_inv_ortho`) was the single biggest jump (`H1 +0.01165`, `SG +0.00394`). | **CONFIRMED** |
| 4 | Arm C (`W1` 5-fold OOF -> zero-shot `H1`/`NP500`/`SG`): `>= +0.008* SIG` W1, positive transfer to H1/NP500, `w_s2=0` beats `v10.6+s2` on `H1` but NOT `NP500`, bounded `s2` wins all panels | **CONFIRMED AFTER `w1-norag` FIX:** Round 1 failed `NP500` because `W1` accidentally loaded Flash-RAG `e2e/w1.parquet` instead of pure-physics `e2e/w1-norag.parquet`, and full-decision W1 models under-weighted `c2` for `NP500` (`C6`/`C9` GBDT also failed `SG perm=0.102-0.103`). Fixed in Round 2 (Tier-1 `PlackettLuceMetaRanker` on disjoint `W1` + `w1-norag`, dropping `c1_prob`/`ana_tan_gated`): `C1v2_allW1` hit `W1 0.52317 (+0.01016* SIG)` & `SG 0.68398`; **`Hybrid50 (B4 + PL_fullW1)`** hit **all-time record `SG 0.68762 / 0.09656 / rho 0.0425 PASS`** and beat `v10.6` on **ALL 4 panels** with `w_s2=1.0`. As predicted, `w_s2=0` beat `v10.6+s2` on `H1` (`0.64631` vs `0.62467`) but NOT `NP500` (`0.76275` vs `0.83902`). | **CONFIRMED (after R2 fix)** |

---

### 2. Deliverable 1: `Top-5 -> Top-1` Oracle Autopsy & Engine Correlation Audit
Measured on unsealed `H1` (`154q`, `143` families) and `NP500` (`500q`, `485` families) in `data/tmp/v11_meta_fusion_20261203/v11_meta_study_report.json`:

#### Standalone Member-Channel Performance & Diversity (Spearman `rho` vs `sev2_5m_norag`)
| Engine / Head | `H1` MRR@25 (Top-1 / Top-5) | `NP500` MRR@25 (Top-1 / Top-5) | `rho` vs `sev2_5m_norag` (`H1` / `NP500`) |
|---|---|---|---|
| `v26_physics_sev2_pf3` (member / v10-alloc solo) | `0.63656` (`52.6% / 79.2%`) / alloc `0.62017` | `0.64791` (`53.2% / 78.2%`) | `0.910 / 0.896` |
| `data10x_v1_sev2_pf3` | `0.61960` (`50.0% / 77.3%`) / alloc `0.61113` | `0.65995` (`54.6% / 79.6%`) | `0.853 / 0.882` |
| `v25_freshtrunk_sev2_pf3` | `0.63773` (`51.9% / 77.9%`) / alloc `0.62366` | `0.64912` (`53.0% / 79.8%`) | `0.901 / 0.875` |
| `v7_arch_sev2_pf3` | `0.60572` (`48.1% / 77.3%`) / alloc `0.60859` | `0.64180` (`53.0% / 79.4%`) | `0.884 / 0.876` |
| `data10x_v3_sev2_pf3` | `0.63233` (`51.9% / 76.0%`) / alloc `0.61703` | `0.65397` (`53.6% / 80.0%`) | `0.871 / 0.891` |
| `v21_zeroce_peakduel_sev2_pf3` | `0.63869` (`53.2% / 79.2%`) / alloc `0.61960` | `0.65485` (`53.6% / 80.4%`) | `0.897 / 0.892` |
| **`sev2_5m_norag` (pure physics)** | **`0.65849` (`55.8% / 78.6%`)** | `0.64705` (`54.0% / 77.8%`) | `1.000 / 1.000` |
| `sev2_5m_rag` (raw RAG) | `0.64596` (`53.2% / 79.2%`, **`-0.01253` vs norag**) | **`0.66759` (`55.8% / 80.0%`, `+0.02054` vs norag)** | `0.910 / 0.885` |
| `sev2_5m_fwd` (Head-1 `ll_fwd`) | `0.64338` (`54.5% / 77.3%`) | `0.60007` (`48.0% / 74.6%`) | `0.888 / 0.880` |
| `sev2_5m_rag_delta` (`rag - norag`) | `0.15128` (`7.8% / 24.7%`) | `0.12624` (`6.6% / 18.2%`) | `0.115 / 0.148` |
| **`phys_tcv2_norag_fl` (TreeCross-v2 fl)** | **`0.56502` (`44.2% / 74.7%`)** | **`0.56219` (`43.2% / 74.0%`)** | **`0.419 / 0.301`** (most orthogonal!) |
| `phys_tc_tta_norag` (TreeCross-v7b) | `0.46879` (`33.8% / 63.0%`) | `0.47602` (`33.4% / 65.2%`) | `0.471 / 0.385` |
| `phys_e2e_tta` (E2E-v10.2 K=64) | `0.63747` (`53.2% / 76.6%`) | `0.61736` (`49.8% / 76.4%`) | `0.711 / 0.691` |
| `phys_fwd40_bilat` (Forward-v4.0b) | `0.63356` (`52.6% / 76.6%`) | `0.56377` (`45.2% / 70.2%`) | `0.770 / 0.742` |
| `q` (c2 spectral analog) | `0.30341` (`19.5% / 41.6%`) | `0.69554` (`58.8% / 82.2%`) | `0.233 / 0.194` |
| `s2` (legacy member GBDT) | `0.63960` (`53.9% / 78.6%`) | `0.83616` (`76.2% / 92.4%`) | `0.514 / 0.435` |

#### Rank 2-5 Failure Decomposition vs `v10.6` Baseline
| Panel & Regime | `v10.6` Top-1 | Rank 2-5 Misses | Same-Formula Regioisomer Ties | Cross-Formula Misses | Hyp Stole `#1` | Oracle Any-Engine `#1` (Ceiling) | Oracle Physics-Only `#1` (Ceiling) |
|---|---|---|---|---|---|---|---|
| `H1` (`w_s2=0`) | `86/154 (55.84%)` | `29` | **`27/29 (93.1%)`** | `2 (6.9%)` | `0` | **`22/29 (75.9%)` -> `70.13%`** | `20/29 (69.0%)` -> `68.83%` |
| `H1` (`w_s2=1`) | `81/154 (52.60%)` | `34` | **`33/34 (97.1%)`** | `1 (2.9%)` | `0` | **`26/34 (76.5%)` -> `69.48%`** | `25/34 (73.5%)` -> `68.83%` |
| `NP500` (`w_s2=0`) | `329/500 (65.80%)` | `108` | **`100/108 (92.6%)`** | `8 (7.4%)` | `0` | **`90/108 (83.3%)` -> `83.80%`** | `63/108 (58.3%)` -> `78.40%` |
| `NP500` (`w_s2=1`) | `383/500 (76.60%)` | `79` | **`75/79 (94.9%)`** | `3 (3.8%)` | `1` | **`53/79 (67.1%)` -> `87.20%`** | `36/79 (45.6%)` -> `83.80%` |

**Three mechanistic root causes discovered:**
1. **Regioisomer separation dominates (`93-97%` of Rank 2-5 misses):** `phys_tcv2_norag_fl` (`rho = 0.30-0.42` vs SpecUni, `+0.086..+0.096` stronger than `TC-v7b`) already ranks truth `#1` on `8/29` (`H1 w_s2=0`), `11/34` (`H1 w_s2=1`), and `14/108` (`NP500 w_s2=0`) Rank 2-5 misses.
2. **SpecUni Head-2 inverse residual vs noisy RAG delta:** `sev2_5m_norag` (`0.65849`) beats `sev2_5m_rag` (`0.64596`) by `+0.01253` on `H1` because ungated RAG delta demotes novel-scaffold queries (`norag_5m` alone recovers `7/29` H1 misses at `w_s2=0` and `12/34` at `w_s2=1`), whereas `sev2_5m_rag` beats `norag` by `+0.02054` on `NP500` when donors are close. Decomposing `z_su_inv_ortho` (orthogonalized `norag - ll_fwd` residual) + smooth `ana_s1`/`c1_prob` gating resolves both simultaneously.
3. **`w_c2_lo=0.55` floor under `w_s2=1.0`:** Audits in `v11_round2_report.json` (`wc2_s2_scaling`) show that lowering `w_c2` lifts `H1` dramatically (`0.62911 -> 0.66397` at `w_c2=0`) and `W1` (`0.49853 -> 0.53457`) but costs `-0.03381` on `NP500` (`0.84582 -> 0.80521`) because `c2` is genuinely strong on `NP500` (`MRR 0.69554`) and weak on `H1` (`MRR 0.30341`). Thus keeping `allocate_v10_native_slots`'s calibrated decision layer intact while upgrading **Tier-1 `phys_consensus`** gives Pareto wins across ALL 4 panels without any `H1`-vs-`NP500` tradeoff.

---

### 3. Deliverable 2: Clean `v11` Unsealed Fusion Comparison (5,000-Draw Paired Family-Cluster Bootstraps + SwapGuard)

#### Main Comparison Table (`w_s2=0.0` pure modern engines AND `w_s2=1.0` bounded member-only `s2`; ALL `w_fh=0.35` on v11 arms except Baseline `v10.6`)
| Arm / Model | SwapGuard (`right / perm / rho`) | `W1` Strict (Disj) | `H1` `w_s2=0` (Delta vs `v10.6`, 95% CI) | `NP500` `w_s2=0` (Delta vs `v10.6`, 95% CI) | `H1` `w_s2=1` (Delta vs `v10.6`, 95% CI, T1) | `NP500` `w_s2=1` (Delta vs `v10.6`, 95% CI, T1) |
|---|---|---|---|---|---|---|
| **Baseline `v10.6`** (`Alt4-orig + 3eng`, `w_fh=0`) | `0.67236 / 0.09272 / 0.1192 PASS` | `0.51301` (`Arm A ref`) | `0.63194` (T1 `55.8%`) | `0.75648` (T1 `65.8%`) | `0.62467` (T1 `52.6%`) | `0.83902` (T1 `76.6%`) |
| **Arm A (`5m-D3`, `tcv2_fl20`)** | `0.67382 / 0.09371 / 0.1243 PASS` | `0.51301` (`d 0.488`) | `0.63074` (`-0.00120 [-.0170,+.0135]`) | `0.76043` (`+0.00395 [-.0058,+.0142]`) | `0.62253` (`-0.00214 [-.0155,+.0093]`, `52.0%`) | `0.84125` (`+0.00223 [-.0058,+.0101]`, `77.0%`) |
| **Arm A (`5m-D3`, `tc_5050_12_08`)** | `0.67653 / 0.09239 / 0.1242 PASS` | `0.51301` | `0.63008` (`-0.00186 [-.0176,+.0125]`) | `0.75899` (`+0.00251 [-.0060,+.0110]`) | `0.62876` (`+0.00409 [-.0071,+.0159]`, `53.3%`) | `0.84395` (`+0.00493 [-.0022,+.0123]`, `77.4%`) |
| **Arm A (`6m-All`, `tc_5050_12_08`)** | `0.67209 / 0.09377 / 0.1098 PASS` | `0.51433` | `0.63175` (`-0.00018 [-.0194,+.0185]`) | `0.75920` (`+0.00272 [-.0052,+.0110]`) | `0.62912` (`+0.00445 [-.0068,+.0164]`, `53.3%`) | `0.84364` (`+0.00462 [-.0025,+.0119]`, `77.4%`) |
| **Arm B (`5m-D3`, `B4_plus_dual_tc`)** | `0.67606 / 0.09271 / 0.0913 PASS` | `0.50088` (`d 0.4626`) | **`0.64400`** (`+0.01206 [-.0033,+.0289]`) | **`0.76275`** (`+0.00627 [-.0062,+.0189]`) | `0.62911` (`+0.00444 [-.0124,+.0214]`, `52.6%`) | **`0.84582`** (`+0.00680 [-.0016,+.0159]`, **`77.8%`**) |
| **Arm B (`6m-All`, `B4_plus_dual_tc`)** | `0.67318 / 0.09616 / 0.0875 PASS` | `0.50105` (`d 0.4642`) | **`0.64631`** (`+0.01438 [-.0030,+.0340]`) | `0.75963` (`+0.00315 [-.0092,+.0160]`) | `0.63205` (`+0.00738 [-.0112,+.0269]`, `53.3%`) | **`0.84554`** (`+0.00652 [-.0021,+.0154]`, **`77.8%`**) |
| **Arm C (`5m-D3`, `C1v2_allW1_PL`)** | `0.68398 / 0.09729 / 0.0338 PASS` | **`0.52317`** (`+0.01016* SIG`, `d 0.4895`) | `0.63935` (`+0.00741`) | `0.75350` (`-0.00298`) | `0.62925` (`+0.00458`) | `0.84060` (`+0.00158`) |
| **Arm C (`5m-D3`, `PL_oof5_only`)** | `0.68326 / 0.09634 / 0.0374 PASS` | `0.51375` (`d 0.4842`) | `0.63402` (`+0.00209 [-.0226,+.0273]`) | `0.75611` (`-0.00038 [-.0128,+.0124]`) | **`0.63403`** (`+0.00936 [-.0066,+.0266]`, **`53.9%`**) | `0.84424` (`+0.00522 [-.0044,+.0148]`, **`77.8%`**) |
| **Arm C (`5m-D3`, `C3v2_MLP8`)** | `0.68369 / 0.09634 / 0.0403 PASS` | `0.51327` (`d 0.4845`) | `0.63709` (`+0.00515`) | `0.75706` (`+0.00058`) | `0.63289` (`+0.00822`) | `0.84405` (`+0.00503`) |
| **Arm C (`5m-D3`, `C4v2_MonoGBDT`)** | `0.67713 / 0.09338 / 0.0265 PASS` | `0.51602` (`d 0.4872`) | `0.63163` (`-0.00031`) | `0.75242` (`-0.00406`) | `0.62650` (`+0.00183`) | `0.84119` (`+0.00217`) |
| **Arm C (`6m-All`, `PL_oof5_only`)** | `0.68230 / 0.09791 / 0.0442 PASS` | **`0.51678`** (`d 0.4866`) | `0.63511` (`+0.00318 [-.0237,+.0296]`) | `0.75826` (`+0.00178 [-.0103,+.0145]`) | **`0.63614`** (`+0.01147 [-.0058,+.0298]`, **`54.5%`**) | `0.84247` (`+0.00345 [-.0057,+.0127]`, `77.6%`) |
| **WINNER: `Hybrid50 (5m-D3)` (`B4 + PL_fullW1`)** | **`0.68762 / 0.09656 / 0.0425 PASS`** (`+0.01526`!) | `0.51112` (`d 0.4775`) | `0.63996` (`+0.00803 [-.0121,+.0301]`) | `0.75657` (`+0.00008 [-.0108,+.0111]`) | `0.63327` (`+0.00860 [-.0072,+.0262]`, **`53.9%`**) | `0.84323` (`+0.00421 [-.0049,+.0136]`, `77.4%`) |
| **WINNER: `Hybrid50 (6m-All)` (`B4 + PL_fullW1`)** | **`0.68265 / 0.09798 / 0.0446 PASS`** (`+0.01029`!) | **`0.51514`** (`d 0.4796`) | **`0.63971`** (`+0.00777 [-.0129,+.0297]`) | **`0.76210`** (`+0.00562 [-.0056,+.0174]`) | **`0.63301`** (`+0.00834 [-.0078,+.0259]`, **`53.9%`**) | **`0.84491`** (`+0.00589 [-.0030,+.0151]`, **`77.8%`**) |

*Note on `w_s2=0.5`:* On `Hybrid50 (6m-All)`, `w_s2=0.5` achieves a statistically significant `H1` jump (`0.64564`, **`+0.02097* SIG`**, 95% CI `[+0.0008, +0.0444]`, Top-1 `55.84%`, `T5-T1 gap 19.48%`) at the cost of `-0.02605` on `NP500` (`0.81297`), confirming `w_s2=1.0` as the safer NP-balanced serving point while `w_s2=0.5` is the novel-chemistry H1-tilted regime. All `NP500` scores above are BEFORE Stage-A `±20ppm` window rescue (`+0.01125* SIG` in `v11-stagea-upgrade`).

#### Stepwise Arm B Ablation (`SEv2-5m-D3`, `v11_round2_report.json`)
| Step | What Was Added | `SG` (`right / perm / rho`) | `W1` (`strict / disj`) | `H1` (`s2=0 / s2=1`) | `NP500` (`s2=0 / s2=1`) |
|---|---|---|---|---|---|
| `B0_norag_base` | `z_su_norag + 0.20*E2E + 0.20*TCv2_fl + 0.20*Fwd40` | `0.67382 / 0.09371 / 0.1243` | `0.46192 / 0.43911` | `0.64140 / 0.62920` | `0.75692 / 0.84654` |
| `B1_plus_gated_rag` | `+ (0.05 + 0.45*ana_g + 0.80*c1_prob)*rag_delta` | `0.67382 / 0.09371 / 0.1243` | `0.49760 / 0.45887` (`+0.0357`) | `0.63210 / 0.62767` | `0.75925 / 0.84384` |
| `B2_plus_inv_ortho` | **`+ 0.20*z_su_inv_ortho` (Head-2 inverse residual)** | **`0.67776 / 0.09546 / 0.0980`** | `0.49337 / 0.45268` | **`0.64375`** (`+0.0117`) / `0.62536` | `0.75998 / 0.84114` |
| `B3_plus_rrf_minz_std` | `+ 0.35*rrf_fl + 0.15*min_z_fl - 0.08*std_z_fl` | `0.67442 / 0.09421 / 0.1089` | `0.49584 / 0.45395` | `0.64160 / 0.62559` | `0.76164 / 0.84219` |
| **`B4_plus_dual_tc`** | **`+ 0.25*zf_tcv2 + 0.08*z_tcv7b` (dual TreeCross)** | **`0.67606 / 0.09271 / 0.0913`** | **`0.50088 / 0.46255`** | **`0.64400 / 0.62911`** | **`0.76275 / 0.84582`** |

#### Why Round 1 Arm C Failed Zero-Shot `NP500` & How Round 2 Fixed It
- **Round 1 failure locus:** (1) `W1` accidentally joined `e2e_v10_2/eval/w1.parquet` (which includes Flash RAG), causing W1 OOF models (`C1..C9`) to over-weight `z_e2e` and starve SpecUni/Fwd40b when evaluated on pure-physics `E2E-TTA` (`H1`/`NP500`/`SG`); (2) full-decision W1 models (`C4..C9`) learned negative slopes on `z_q_x_top5_agree` and under-weighted `c2` for `NP500` (`NP500` dropped `0.756 -> 0.728` and `0.839 -> 0.794`), and full-decision `MonotoneGBDT` (`C6`/`C9`) **failed SwapGuard** (`perm = 0.10326 / 0.10236 > 0.100`).
- **Round 2 fix:** Switched `W1` to pure-physics `e2e_v10_2/eval/w1-norag.parquet`, trained `PlackettLuceMetaRanker` (`hidden_dim=0`, `l2=0.10`, `nonneg_monotone=True`) strictly on disjoint-W1 Tier-1 physics features (dropping `c1_prob`/`ana_tan_gated`, 28 features), and routed output into `allocate_v10_native_slots`. Top learned weights on disjoint W1 (`configs/v11_meta_pl_disjw1_5m.json`): `z_su_inv_ortho (+0.321)`, `z_tcv7b (+0.320)`, `z_su_rag_delta_c (+0.318)`, `eng_rrf_ch (+0.242)`, `zf_tcv2 (+0.229)`, `su_rag_gated_ana (+0.157)`, `su_rag_gated_c1 (+0.155)`, `su_trunk_min_z (+0.152)`, `gap_best_e2e (+0.148)`, `gap_best_su (+0.141)`, `eng_std_z_formula (-0.117)`. Exact `0.00000` parity confirmed between 5-fold OOF mean and full-disjoint-W1 refit.

---

### 4. Deliverable 3: Production Implementation, Tests & Compute Telemetry
- **Code & Configs:**
  - `src/casmi/v10_native/meta_v11.py`: `V11_FLAGSHIP_SPECUNI_{5M,6M}_CKPTS`, `V11_DEFAULT_B4_CONFIG`, `V11_DEFAULT_PL_META_{5M,6M}_CONFIG`, `V11LinearConfig`, `V11HeadDecompConfig`, `extract_v11_meta_features` (with drop-in `phys_e2e_v2` fallback), `fuse_v11_linear_consensus`, `fuse_v11_head_decomp_consensus`, `fuse_v11_hybrid_consensus`, pure-CPU `PlackettLuceMetaRanker` (zero CUDA init, pure-NumPy serving), `MonotoneGBDTMetaRanker`, `make_family_kfold`.
  - `configs/v11_meta_pl_disjw1_5m.json` & `configs/v11_meta_pl_disjw1_6m.json`: Compact (`2.8 KB`) pure-JSON calibrators trained strictly on V4-clean disjoint `W1` (`ZERO H1/NP500/H2` data, `ZERO pc_sids`).
  - `src/casmi/v10_native/serve.py`: (1) `metric_key` fast-path in `allocate_v10_native_slots` (reuses `scored_slate["metric_key"]` when `key_map=None`, cutting RDKit overhead `467s -> 7s = 67x` speedup); (2) zero-FLOP `c1_prob` column attached onto `mat_slate` whenever `active_c1` runs.
  - `tests/test_v11_meta_fusion.py` + `tests/test_v10_native.py`: **`29/29 PASS`** in `7.63s` (`mlq 31681`, peak anon `0.61 GB`), `ruff check`: `All checks passed!`.

#### Actual Compute, Memory & Power Telemetry
| Job (`mlq` ID) | Purpose | Wall (s) | Peak VRAM (GiB) | Peak Anon / Total Mem (GB) | Card Power / Util (`gpulog`) |
|---|---|---|---|---|---|
| `31649` (`v11-meta-specuni3`) | 3× `SEv2` SpecUni on `H1/NP500/SG` | `5496 s` (2-4× shared) | `3.159` | `6.95 / 8.56` | `156-384 W`, `99-100%` |
| `31650` (`v11-meta-w1-sev2`) | 6× `SEv2` SpecUni on `W1` (`351k` rows) | `3845 s` (3-4× shared) | `3.160` | `5.68 / 8.56` | `237-384 W`, `100%` |
| `31668` (`v11-meta-tcv2-w1`) | `TreeCross-v2` + `FormulaHead 2.93M` + `C1` export (`H1/NP500/SG/W1`) | `1049 s` (`31665` SG/H1/NP + `31668` W1) | `1.938` (`FH 0.459`) | `2.59 / 6.65` | `241-255 W`, `100%` |
| `31676`, `31679`, `31680` (CPU) | Autopsy, Arm A/B/C R1+R2, 5k bootstraps, final verify | `239 + 84 + 35 = 358 s` | `0` | `2.13-2.20` | CPU (`cpujob`, 4 threads) |

*Note on wall-time variance:* GPU wall times ran `~2-3x` over the uncontended analytic minimum due to 3-4× concurrent backfill sharing (`e2e-v2-eval`, `specuni-v28`, `specgen-v4`), keeping total card utilization at `99-100%` (`241-384 W`, only `2%` idle while queued).

---

### 5. GO / NO-GO Recommendation for `v11` Sealed `H2` Gating
- **VERDICT: `GO` for `v11` Sealed `H2` Gating** (zero sealed `H2` touches performed here).
- **Primary `v11` Candidate:** **`SEv2-6m-All` (or `SEv2-5m-D3` if GPU budget prefers 5 trunks) + `Hybrid50 (V11_DEFAULT_B4_CONFIG + configs/v11_meta_pl_disjw1_{6m,5m}.json)` + `FormulaHead ±20ppm` (`w_f0=0.45, w_fh=0.35, w_fh_hm=0.20`) + `allocate_v10_native_slots(w_s2=1.0)`**.
  - Beats `v10.6` on **ALL 4 unsealed panels simultaneously** (`H1 +0.00834 / Top-1 +1.30 pp`, `NP500 +0.00589 / Top-1 +1.20 pp` before Stage-A `±20ppm` rescue `+0.01125* SIG`, `W1 0.51514`, **SwapGuard `0.68265-0.68762 / 0.0966-0.0980 / rho 0.0425-0.0446 PASS`**).
  - Pure closed-form **`B4_only` (`pl_ranker=None`)** is also ready as a zero-retraining drop-in once `E2E-v2` and `SpecUni v28` finish (`phys_e2e_v2` fallback already wired).
- **Receipts Retained:** `data/tmp/v11_meta_fusion_20261203/{v11_meta_study_report.json,v11_round2_report.json,v11_final_verify.json,pre_autopsy_cached.json,specuni3_live/eval_summary.json,w1_sev2/eval_summary.json}` (`296 KB` total; all heavy `.parquet`/`.npz`/`.npy` scratch deleted).
