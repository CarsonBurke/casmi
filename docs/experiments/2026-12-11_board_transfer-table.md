---
date: 2026-12-11
line: board
arm: transfer-table
status: completed
result: "Pre-registered BoardClassMix_v13cond (0 fitted weights: 0.85*v13_C1C2 + 0.15*v13_C3|v13_cond) strictly orders 10/10 (100%, rho=1.000, LOO RMSE 0.0186) clean systems (v13 > v8 > v7-fix > v31_f010 > v31_f035 > v28) and 151/155 (97.4%, rho=0.962) across 20 non-shortcut board pipelines; as_built np250/np_lowlit are inverted (0/9, rho=-0.90) from the 167-uid DB-coverage artifact. v28 (0.431) > v30 (0.406) is explained by v30's non-factorised SetAttention prior shortcut: zeroing DB priors on all candidates (zp) collapses v30 by -0.5055 on v13_C2_np (0.8150->0.3095) and flips BoardClassMix_v13cond (zp) to exact order v31 > v28 (0.4273) > v30 (0.4023) (5/5 pairs, r=0.9835, LOO RMSE 0.0138); prior-free v13_C2 orders all 5 core systems 9/9 (LOO RMSE 0.0174)."
topics: board-probes, eval-protocol, dev-panels, catalogue-prior, shortcut-leakage
scratch: data/tmp/t235_board_transfer_20261211/table.json
---

## 2026-12-11: Board-Transfer Table across all board-scored systems on `eval_1012`

### 1. Pre-registered primary gating metric (zero weights fitted to board scores)

To avoid forking-paths overfitting across a small set of modern board reads (`v13 = 0.529`, `v31_f010 = 0.494`, `v31_f035 = 0.488`, `v28 = 0.431`, `v30 = 0.406`), we **pre-registered** the primary gating metric before reading the transfer table, grounded directly in the board nonmember probe (`85.7%` member credit / `14.3%` nonmember credit) with **0 weights fitted to board scores**:

- **Primary Gating Metric (`E` scaling grid & Part 6 LOCO):**
  - **`BoardClassMix_v13cond`** = `0.85 * MRR(v13_C1 U v13_C2) + 0.15 * MRR(v13_C3 | v13_cond)` at `eval_f = 0.00`, evaluated with canonical tie-aware expected RR@25 (`casmi.metric.expected_rr`) after deduplicating `(uid, metric_key)` at `max(score)`.
  - **`v13_cond`** removes any DB-only true candidate (`route == "db"`) on the 167 `v13_C3` uids that modern slates (`v28`/`v30`/`v31`) resolved via DB, eliminating the `v13_C3 -> v31_C2` DB-coverage artifact (`167` uids: `158` in `v28`, `165` in `v30`, `165` in `v31`).
  - **Companions (also 0 fitted weights):**
    - **`BoardClassMix_exact`** = `0.85 * MRR(v13_C1 U v13_C2) + 0.15 * MRR(c3)` (`n = 607` exact DB + `n = 238` exact masked C3 = `845` distinct molecules; eliminates both the 58-molecule overlap between `w1:<id>` and `w1:<id>:c3` inside `v13_C3` and the generator-skip lower-bound bias on the 167 DB-present uids).
    - **`v13_C2`** (`n = 559`): pure C2 DB-truth ranking where both `v13` and modern slates hold the truth in DB (`as_built == v13_cond`).
- **Mandatory Prior-Shortcut Guardrail (required alongside the primary gate):**
  - **`BoardClassMix_v13cond (zp)`** and **`v13_C2 (zp)`** (all candidates' DB prior features zeroed; or pure `E`-alone for factorised `E` trunks), plus cleared-copy `eval_f = 0.22`. As shown below, raw `eval_f = 0.00` cannot catch a non-factorised ranker that embeds DB-prior shortcuts into its neural trunk (`v30`), whereas `zp` catches it decisively.

### 2. Systems & provenance (exact `eval_1012` roster, canonical `expected_rr`)

All 1,012 `eval_1012` uids map onto 954 distinct W1 `qid`s (`48` `v13_C1`, `559` `v13_C2`, `167` `v13_C3` unmasked in modern slates, `238` `v13_C3` masked in both = `58` mol_ids appearing as both `w1:<id>` and `w1:<id>:c3`). Every system below is scored on the exact same 1,012 uids:

- **`v13` (`LB = 0.529`):** frozen W1 5-fold OOF replay `data/tmp/v13_baselines_20261209/w1_v13_c2off_nowrites.parquet` (`v13_shipped` upper bound with `c2-served` writes; `v13_nowrites` lower bound `rr_v13_c2off_nowrites`; plus `v13_pure_phys_db` prior-free diagnostic).
- **`v8` (`LB = 0.526`):** `control_rr` from `data/tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/paired_vs_v8_526.parquet` (verified `0.0` max abs diff vs `v8_release_20261129/ablations/e0_all3_fast_lean/w1_paired_rr.parquet`).
- **`v7-fix` (`LB = 0.518`):** `rr_score_oof` from `data/tmp/serve_errors_20261128/w1_v7fix_oof_rr.parquet`.
- **`v15.9` (`LB = 0.495`):** `candidate_rr` from `data/tmp/issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri/paired_vs_v8_526.parquet` (SHA-256 `c6eaeee79df194bc` exact match to `data/tmp/v15_5_kaggle_dataset_20261208/issuer_v32/exact_key_meta.json`, shipped in `marvintmb/casmi-v15-clean-5eng`).
- **`v31_f010` (`LB = 0.494`, ref `59690969`) & `v31_f035` (`LB = 0.488`, ref `59690972`):** exact 5-fold OOF (`--v31-legacy --prune-loco-drags`, `c1_min_cos = 0.98`, `E1 = 0`, `train_f in {0.10, 0.35}` on `e_no_pretrain`), fold-mean `theta` within `0.048 / 0.056` of shipped full-fit bundles; OOF parquets saved in `data/tmp/t235_board_transfer_20261211/`.
- **`v28` (`LB = 0.431`):** exact 5-fold OOF `flat_k256_1R_bal_gamma_sret` Mode B (`b_c3_base = -0.1`, `ik14 -> mk` fix) on `data/tmp/serving_matched_v28_hybrid_k256_20261210/`.
- **`v30` (`LB = 0.406`):** exact 5-fold OOF inference of shipped `runs/set_attention_v3_4x/v3_40f_noc1_b1fixed/fold_{0..4}_ensemble_fp16.pt` + `80.0 * max(0, s_c1 - 0.98)` (with B1 BRICS `log_p_ppm` fix) on `data/tmp/serving_matched_v29_20261210/`.
- **Extended historical non-probe W1 cohort (14 systems, `rel510 = 0.510` down to `v2base = 0.320`):** `data/tmp/redteam_20261208/panel/w1_frame.parquet`.

### 3. Board-Transfer Table (`v13_cond`, `eval_f = 0.00`, canonical `expected_rr`)

| System | Public LB | `BoardClassMix_v13cond` | `BoardClassMix_exact` | `v13_C1C2` (607) | `v13_C2` (559) | `v13_C1` (48) | `v13_C3` (405) | `c3` (238) | `pub` (234) | `np250` (157) | `h550_nt` (126) | `cho_only` (348) | `overall_915q` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v13` (shipped) | **0.529** | **0.8014** | **0.8048** | 0.8265 | 0.8176 | 0.9299 | 0.6588 | 0.6818 | 0.6978 | 0.9070 | 0.6881 | 0.6973 | 0.7588 |
| `v13` (nowrites) | **0.529** | **0.7775** | **0.7667** | 0.8227 | 0.8152 | 0.9096 | 0.5216 | 0.4492 | 0.7067 | 0.9000 | 0.6743 | 0.7025 | 0.6950 |
| `v8` | **0.526** | **0.7998** | **0.8033** | 0.8244 | 0.8168 | 0.9128 | 0.6605 | 0.6842 | 0.6974 | 0.8986 | 0.6954 | 0.6971 | 0.7580 |
| `v7-fix` | **0.518** | **0.7600** | **0.7528** | 0.8148 | 0.8091 | 0.8816 | 0.4495 | 0.4011 | 0.7034 | 0.8405 | 0.6614 | 0.6538 | 0.6669 |
| `rel510` | **0.510** | **0.7554** | **0.7579** | 0.7982 | 0.7896 | 0.8991 | 0.5127 | 0.5293 | 0.6518 | 0.8204 | 0.6887 | 0.6073 | 0.6985 |
| `v15.9` *(outlier)* | **0.495** | 0.8241 | 0.8343 | 0.8518 | 0.8434 | 0.9497 | 0.6672 | 0.7347 | 0.7568 | 0.9079 | 0.6949 | 0.7153 | 0.7770 |
| `v31_f010` | **0.494** | **0.7325** | **0.7654** | 0.8064 | 0.7963 | 0.9247 | 0.3134 | 0.5332 | 0.6736 | 0.6178 | 0.5284 | 0.4762 | 0.6361 |
| `v31_f035` | **0.488** | **0.7248** | **0.7579** | 0.7971 | 0.7869 | 0.9158 | 0.3150 | 0.5360 | 0.6603 | 0.6064 | 0.5162 | 0.4749 | 0.6301 |
| `v28` | **0.431** | **0.6764** | **0.6818** | 0.7795 | 0.7664 | 0.9318 | 0.0927 | 0.1283 | 0.6647 | 0.6223 | 0.5251 | 0.4160 | 0.5520 |
| `v30` *(shortcut)* | **0.406** | 0.7429 | 0.7713 | 0.8264 | 0.8176 | 0.9285 | 0.2699 | 0.4593 | 0.7064 | 0.6242 | 0.5539 | 0.5099 | 0.6232 |

### 4. Modern 4 + `v13` under Cleared-Copy (`eval_f = 0.22`, `1.00`) and Prior-Free (`zp`)

| Condition / System | LB | `BoardClassMix_v13cond` | `BoardClassMix_exact` | `v13_C1C2` | `v13_C2` | `v13_C2_np` (381) | `v13_C2_nonnp` (178) | `v13_C1` (48) | `c3` (238) | `pub` (234) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`eval_f = 0.22` (truth DB priors cleared 22%)** | | | | | | | | | | |
| `v31_f010` | 0.494 | 0.6612 | 0.6942 | 0.7226 | 0.7167 | 0.6751 | 0.8057 | 0.7908 | 0.5332 | 0.5846 |
| `v31_f035` | 0.488 | 0.6785 | 0.7116 | 0.7426 | 0.7361 | 0.6972 | 0.8192 | 0.8193 | 0.5360 | 0.6064 |
| `v28` | 0.431 | 0.5725 | 0.5783 | 0.6577 | 0.6501 | 0.6148 | 0.7255 | 0.7466 | 0.1283 | 0.5453 |
| `v30` | 0.406 | 0.6352 | 0.6637 | 0.6997 | 0.6960 | 0.6659 | 0.7604 | 0.7434 | 0.4593 | 0.5810 |
| **`zp` (ALL candidates' DB priors zeroed; pure physics)** | | | | | | | | | | |
| `v13_pure_phys_db` *(DB only)* | 0.529 | — | — | **0.6620** | **0.6675** | **0.5778** | **0.8595** | **0.5982** | — | **0.5533** |
| `v31_f035 (zp)` | 0.488 | **0.6010** | **0.6363** | 0.6478 | 0.6523 | 0.5775 | 0.8125 | 0.5946 | 0.5714 | 0.5117 |
| `v31_f010 (zp)` | 0.494 | **0.5861** | **0.6255** | 0.6234 | 0.6283 | 0.5565 | 0.7820 | 0.5658 | 0.6378 | 0.4907 |
| `v31_E_alone` *(raw `log_L_E`)* | 0.494 | 0.5037 | 0.5385 | 0.5341 | 0.5394 | 0.4630 | 0.7030 | 0.4726 | 0.5636 | 0.3729 |
| **`v28 (zp)`** | **0.431** | **0.4273** | **0.4448** | **0.4705** | **0.4697** | **0.3883** | 0.6441 | **0.4795** | 0.2992 | **0.3076** |
| **`v30 (zp)`** | **0.406** | **0.4023** | **0.4352** | **0.4182** | **0.4203** | **0.3095** | 0.6575 | **0.3939** | 0.5312 | **0.2671** |
| `v28 - v30` (`zp`) | **+0.025** | **+0.0250** | **+0.0096** | **+0.0523** | **+0.0494** | **+0.0788** | -0.0134 | **+0.0855** | -0.2320 | **+0.0405** |

### 5. Metric Ranking & Pairwise Ordering Accuracy (`|ΔLB| >= 0.025`)

| Metric | `6_clean` (`v13,v8,v7f,v31x2,v28`) pair / rho / r / LOO | `core5` (`v13_cond, f00`) pair / rho / r / LOO | `core5` (`f22` modern) pair / rho / r / LOO | `modern4` (`zp`) pair / rho / r / LOO | `20_clean` (`all22 - v15.9,v30`) pair / rho / r / LOO | `all22` (incl. `v15.9,v30`) pair / rho / r / LOO |
|---|---|---|---|---|---|---|
| **`BoardClassMix_v13cond`** *(primary)* | **10/10 (1.00) / +1.00 / +0.955 / 0.0186** | 6/9 / +0.40 / +0.609 / 0.0507 | **8/9 / +0.80 / +0.818 / 0.0359** | **5/5 (1.00) / +0.80 / +0.984 / 0.0138** | **151/155 (0.974) / +0.962 / +0.932 / 0.0273** | **173/189 (0.915) / +0.879 / +0.859 / 0.0370** |
| `BoardClassMix_exact` | 9/10 (0.90) / +0.83 / +0.933 / 0.0187 | 6/9 / +0.40 / +0.558 / 0.0576 | 8/9 / +0.80 / +0.812 / 0.0396 | **5/5 (1.00) / +0.80 / +0.975 / 0.0167** | 148/155 (0.955) / +0.926 / +0.921 / 0.0286 | 168/189 (0.889) / +0.815 / +0.825 / 0.0405 |
| `v13_C2` | **10/10 (1.00) / +1.00 / +0.983 / 0.0128** | 6/9 / +0.40 / +0.206 / 0.0799 | **8/9 / +0.80 / +0.831 / 0.0347** | **5/5 (1.00) / +0.80 / +0.988 / 0.0119** | 149/155 (0.961) / +0.953 / +0.954 / 0.0224 | 168/189 (0.889) / +0.822 / +0.848 / 0.0380 |
| `v13_C1C2` | **10/10 (1.00) / +1.00 / +0.975 / 0.0147** | 6/9 / +0.40 / +0.198 / 0.0799 | **8/9 / +0.80 / +0.839 / 0.0348** | **5/5 (1.00) / +0.80 / +0.988 / 0.0116** | 147/155 (0.948) / +0.935 / +0.951 / 0.0230 | 166/189 (0.878) / +0.808 / +0.843 / 0.0385 |
| `BoardMix_15_70_15_v13cond` | **10/10 (1.00) / +1.00 / +0.953 / 0.0191** | 6/9 / +0.40 / +0.619 / 0.0499 | 8/9 / +0.80 / +0.825 / 0.0365 | **5/5 (1.00) / +0.80 / +0.985 / 0.0131** | 151/155 (0.974) / +0.962 / +0.931 / 0.0275 | 173/189 (0.915) / +0.879 / +0.857 / 0.0373 |
| `overall_915q` (`v13_cond`) | **10/10 (1.00) / +1.00 / +0.921 / 0.0227** | 8/9 / +0.90 / +0.754 / 0.0375 | 8/9 / +0.80 / +0.831 / 0.0377 | **5/5 (1.00) / +0.80 / +0.969 / 0.0185** | 148/155 (0.955) / +0.944 / +0.871 / 0.0366 | 173/189 (0.915) / +0.901 / +0.827 / 0.0402 |
| `overall_915q` *(as_built — BROKEN)* | — | **4/9 / 0.00 / +0.306 / 0.1438** | — | — | — | — |
| `np250` *(as_built — INVERTED)* | — | **0/9 / -0.90 / -0.814 / 0.0504** | — | — | — | — |
| `np_lowlit` *(as_built — INVERTED)* | — | **0/9 / -0.90 / -0.934 / 0.0247** | — | — | — | — |
| `heavy550_notwin` *(as_built — INVERTED)* | — | **1/9 / -0.70 / -0.831 / 0.0526** | — | — | — | — |

On all 5 core systems evaluated prior-free (`v13_pure_phys_db` + modern 4 `zp`), **`v13_C2 (zp)`** scores **9/9 (100%)** pairs (`|ΔLB| >= 0.025`), `rho = +0.9000`, `r = +0.9691`, **`LOO RMSE = 0.0174`** (`pub (zp)`: 9/9, `r = +0.9811`, `LOO RMSE = 0.0141`).

### 6. Critical Root-Cause Autopsy: Why `v28 (0.431) > v30 (0.406)` and Why `v31` Jumped `+0.088`

1. **Why raw `eval_f = 0.00` failed on `v30`:** At `eval_f = 0.00`, `v30` scores `0.7429` on `BoardClassMix_v13cond` (above `v31_f010 = 0.7325` and `+0.0664` above `v28 = 0.6764`), failing all three pairs involving `v30`.
2. **Stage 1 — Cleared-copy `eval_f = 0.22` catches `v31 > v30` immediately:** Clearing DB truths' curated+popularity priors at 22% drops `v30` by `-0.1077` (`0.7429 -> 0.6352`), placing `v31_f010 (0.6612)` and `v31_f035 (0.6785)` cleanly above `v30`. However, `eval_f = 0.22` alone still leaves `v30 (0.6352) > v28 (0.5725)` because `v28` also lacked cleared-copy training (so clearing only the truth row penalises `v28` too: `0.7537 -> 0.1225` on `v13_C2_np`) and `v28` has near-zero C3 (`0.1283` vs `0.4593`).
3. **Stage 2 — Zeroing DB priors on ALL candidates (`zp`) exposes `v30`'s collapsed spectral backbone and flips `v28 > v30` across EVERY DB cell:**
   - When DB prior contrast is removed (`zp`, mirroring hard curated-vs-curated NP isomer sets and obscure compounds on hidden test), **`v30` collapses by `-0.5055` on curated NP C2 (`v13_C2_np`: `0.8150 -> 0.3095`)**, falling **`-0.0788` BELOW `v28` (`0.3883`)** and **`-0.2470` BELOW `v31_f010` (`0.5565`)**!
   - On `BoardClassMix_v13cond (zp)`, `v28 (0.4273) > v30 (0.4023)` by **`+0.0250`** — exact sign and exact magnitude of the board gap (`0.431 - 0.406 = +0.025`)! Every DB cell (`v13_C1C2 +0.0523`, `v13_C2 +0.0494`, `v13_C2_np +0.0788`, `v13_C2_nplow +0.0741`, `v13_C1 +0.0855`, `pub +0.0405`, `np250 +0.1063`) flips to `v28 > v30`.
   - **Mechanism:** `v30` fed 6 DB prior columns *inside* its 2-layer SetAttention transformer with zero factorisation, so attention heads learned nonlinear prior-gated shortcuts that starved pure spectral discrimination (plus `v30` suffered `3.7x` higher `v13_C2` C3-theft than `v28`: `2.68%` vs `0.73%`, and serve-time skews: missing `pmz+2` cut, curated fallback instead of ranks 26+, missing `Heavy3CutMolStore`). Factorising `E` completely free of DB priors in `v31` restored `+0.2470` prior-free `v13_C2_np` (`0.3095 -> 0.5565`, approaching `v13_pure_phys_db = 0.5778`), driving the `+0.088` board jump (`0.406 -> 0.494`).
4. **Why `v31_f010 (0.494) > v31_f035 (0.488)`:** Sweeping `eval_f` on `BoardClassMix_v13cond` shows `v31_f010 > v31_f035` for `eval_f < 0.068` (`+0.0077` at `f = 0.00`, `-0.0173` at `f = 0.22`). Because `v31`'s cleared-copy zeroed *all* 8 DB prior columns (including literature/synonyms/CIDs, not just NP membership as in the historical `f = 0.22` probe), `train_f = 0.35` over-damped popularity on a test set that is ~86% member-dominated.

### 7. Declared Single Primary Gating Metric & Calibrated `v32-full` LB Prediction Formula

- **Single Primary Gate for `E` scaling grid and Part 6 LOCO (factorised pipelines):**
  - **`BoardClassMix_v13cond`** (`eval_f = 0.00`) = `0.85 * MRR(v13_C1 U v13_C2) + 0.15 * MRR(v13_C3 | v13_cond)`, accompanied by **`BoardClassMix_v13cond (zp)`** / **`v13_C2 (zp)`** (mandatory prior-free guardrail; must improve monotonically alongside the primary gate so no `v30`-style prior shortcut can pass).
- **Calibrated `v32-full` Public LB Prediction Formula (from `BoardClassMix_v13cond`, `eval_f = 0.00`):**
  - **Conservative (`6_clean` fit anchored on `v13_shipped`, `10/10` pairs, `LOO RMSE = 0.0186`):**
    - `LB_hat = -0.0486 + 0.7292 * BCM_v13` (anchored to `v31_f010`: `0.494 + 0.729 * (BCM_v13 - 0.7325)`)
  - **Optimistic (`4_clean` fit anchored on `v13_nowrites`, `5/5` pairs, `LOO RMSE = 0.0139`):**
    - `LB_hat = -0.2216 + 0.9716 * BCM_v13` (anchored to `v31_f010`: `0.494 + 0.972 * (BCM_v13 - 0.7325)`)
  - **Concrete `v32-full` targets (baseline `v31_f010 = 0.7325`, `v13_nowrites = 0.7775`, `v13_shipped = 0.8014`):**
    - `BCM_v13 = 0.770` (`+0.038` vs `v31_f010`): predicted LB `0.513–0.530` (anchored `0.521–0.530`).
    - `BCM_v13 = 0.785` (`+0.053` vs `v31_f010`): predicted LB `0.524–0.545` (matching `v13 = 0.529`; requires `v13_C2 (zp) >= 0.670`).
    - `BCM_v13 = 0.805` (`+0.073` vs `v31_f010`): predicted LB `0.538–0.564` (cleanly above `v13 = 0.529`).
    - `BCM_v13 = 0.820` (`+0.088` vs `v31_f010`): predicted LB `0.549–0.579`.
  - **Epistemic caveat (`v15.9 = 0.495`):** `v15.9` scores `0.8241` on `BoardClassMix_v13cond` yet scored `0.495` on LB (the Track-16 cross-family overprediction outlier). Offline gates strictly screen factorised changes within a serving family; cross-family promotion over `v13 (0.529)` still requires a clean Kaggle submission (board noise `±0.017`).

### 8. Compute & artifact receipts

- Script: `data/tmp/t235_board_transfer_20261211/build_board_transfer.py`
- Execution: `cpujob` (`mlq` job `35515`, 4 CPUs, 8 GB cap): `205.1s` wall (`209s` followed), peak anon `3.68 GB` (resident `3.69 GB`).
- Artifacts: `data/tmp/t235_board_transfer_20261211/table.json`, plus OOF parquets `v31_f010_oof.parquet`, `v31_f035_oof.parquet`, `v28_oof.parquet`, `v30_oof.parquet`.
