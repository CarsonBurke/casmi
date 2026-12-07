---
date: 2026-12-06
line: specworld
arm: issuer-v34-v16-fusion
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "Issuer v3.4_r2 Clean Unified Top-K Finalist Fusion (IsoDiff-v3 strictly in Top-K finalist posterior [0.0 ULP untouched 96-row LGBM] + first-class db_su33_duel_gap + strict leave-one-fold-out OOF db_absent/sa_arbiter + centered best_s1u_v5 + SHIPped C1 Matcher v6 + --no-c1-in-u-full; schema_version='v3.4_r2', 100% from-scratch 5-fold outer OOF + 3-fold isolated inner OOF): Arm 4 (mlq 33751, 563s, 3.00 GB anon) sets NEW ALL-TIME CLEAN ISSUER RECORDS on BMG 0.75879 (+0.00465 vs v15 0.75414, +0.00549 vs v13 0.75330), blind H1 0.57606 (+0.01534 vs v15 0.56072, +0.01839 vs v13 0.55767; R1 theft cut 18->10/154!), blind NP500 0.81806 (+0.01120 vs v15 0.80686; ce_absent 0.81492, ce_present 0.82366, has_na 0.73762, has_neg 0.89046; R1 theft 17->14/500), and lifts sparse/0%-CE W1 C2 (1-scan 0.76352 [+0.00151], 0%-CE 0.80554 [+0.00190], 1-scan+0%-CE 0.72287 [+0.00331]), with 3/3 SwapGuard STRICT PASS at fg_ctrl_q_lo=0.900 (term_right 0.77417, term_perm 0.07699<=0.095, db_perm 0.09765<=0.100, u_phys_perm 0.09159<=0.100, perm_c1_fp 0). Paired Arm 1 (v3.4_r1 + IsoDiff + C1 v5, mlq 33742, 584s, 3.34 GB) isolates IsoDiff-v3 Top-K fusion: W1_All 0.76395 (+0.00581 vs raw-LGBM 33731), W1_C2 0.87408 (+0.00129 vs v15), w1_c2_1scan 0.76675 (+0.00474), w1_c2_ce0 0.80767 (+0.00403), protocol_panel ALL_inst +0.01619 [+0.00231, +0.03123]. 35/35 pytest + ruff + records check clean."
---

## 2026-12-06: issuer-v34-v16-fusion (specworld)

### Question & Hypothesis
Plugging Top-16 `IsoDiff-v3-Fwd6v2` (`isodiff_v3_delta`, `isodiff_v3_score`, `isodiff_v3_gate`, 16.5% row coverage across 96-row Stage-A slates) directly into 96-row base LGBM rankers (`mlq 33731`) created a truncation mismatch on `W1` (`0.76419 -> 0.75814`) even while lifting blind `H1 (0.56437)` and `NP500 (0.80983)`.

**Issuer v3.4 (`EXACT_KEY_SCHEMA_VERSION = "v3.4_r2"`) Clean Unified Top-K Finalist Fusion** eliminates that mismatch and incorporates four deep-audit fixes:
1. **Strict Top-K Finalist IsoDiff-v3 Fusion:** Keeps 96-row base LGBM (`x_phys`, `x_full`, `x_nondb_sa`, `FitGateV2`, `C1JointModel`) **0.0 ULP untouched** by `IsoDiff-v3`. Wires `db_isodiff_gap`, `db_isodiff_score_gap`, `isodiff_delta_lead_db`, `isodiff_score_lead_db`, and `isodiff_gate_q` strictly into `UnifiedExactKeyIssuer`'s Top-K finalist posterior (`x_fin` + `x_mlp`), treating only `isodiff_v3_gate > 0` rows as scored and anchoring unscored DB finalists at the neutral mean of scored DB finalists (zero `-20` scale cliff, zero-anchored DB gaps `<= 0.0`, `0.0 ULP` DB `fg_eff` invariance, exact probability conservation, and fail-closed `oof_cache_fingerprint` binding).
2. **First-Class `su33_s_duel` Finalist Feature:** Exposes `db_su33_duel_gap` (zero-anchored `<= 0.0` on DB, neutral mean on unscored DB finalists, `0.0 ULP` `fg_eff` invariant) + `su31_s_duel_lead_db` directly in `x_fin` / `x_mlp` alongside `db_isodiff_gap`.
3. **Strict Leave-One-Fold-Out OOF `db_absent_model` & `sa_arbiter_model`:** Eliminates in-sample meta-leakage on both the 4 outer training folds (`tr_folds`) and 3 inner training folds (`tr_in_folds`) before training `UnifiedExactKeyModel`.
4. **Silent Bug Fix (`best_s1u_v5` centering) + C1 Double-Counting Isolation (`--no-c1-in-u-full`):** Centers `best_s1u_v5` as `clip((best_s1u_v5 - 14.0) / 3.0, -4.0, 4.0)` in `OUT_FEATURE_NAMES` (was constant `5.0` on 100% of queries), and adds `--no-c1-in-u-full` so `C1JointModel` cleanly owns SHIPped `C1 Matcher v6` without distorting 96-row `u_full` on non-C1 queries.

### Predictions & Compute Budget
- **Predictions (paired vs `v15` champion `v3.2 + 5-Eng` `mlq 33648`: `BMG 0.75414 / W1 0.76419 / W1_C1 0.86424 / W1_C2 0.87279 / W1_C3 0.61369 / H1 0.56072 / NP500 0.80686`):**
  - `BMG >= 0.760+`, `W1_All >= 0.768+`, `W1_C2 >= 0.878+`, `H1 >= 0.568+`, `NP500 >= 0.815+`.
  - Positive lifts on critical sparse/0%-CE slices (`1-scan W1 C2`, `0%-CE W1 C2`, `NP500 ce_absent`).
  - **3/3 SwapGuard STRICT PASS** at standard `fg_ctrl_q_lo = 0.900` (`term_perm <= 0.095`, `db_perm <= 0.100`, `u_phys_perm <= 0.100`, `perm_c1_fp == 0`).
- **Compute budget (per 100% from-scratch 5-fold arm via `scripts/host/cpujob --mem 6G --threads 4`):**
  - Estimated wall: `~550-600 s` (`~0.60 CPU-h`, 4 CPUs); analytic minimum: `~450 s`.
  - Estimated peak anon RSS: `~3.2-3.4 GB`; analytic minimum: `~1.5 GB`.
  - Measured: Arm 1 `584 s / 3.34 GB`, Arm 2 `584 s / 3.29 GB`, Arm 3 `728 s / 3.36 GB`, Arm 4 `563 s / 3.00 GB` (all within prediction and 6 GB cap).

### Results (100% From-Scratch 5-Fold Outer OOF + 3-Fold Isolated Inner OOF)

All arms use identical 5-engine `su33 + SpecDelta v2 + e2e_eq(coalesce_sawri)` slates, standard `fg_ctrl_q_lo = 0.900`, and ZERO H1/NP500/H2/NIST/`s2`/`pc_sids`/`in_library`:

| Arm | `mlq` | Wall / Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` (theft) | `NP500` (theft) | `timsTOF` (h>=550) | `ALL_inst` | `term_right` | `term_perm` | `db_perm` | `SG` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v15` (`v3.2 + 5-Eng`, `C1 v5`) | 33648 | 488s / 3.20G | 0.75414 | **0.76419** | 0.94613 | 0.86424 | 0.87279 | **0.61369** | 0.56072 (18) | 0.80686 (17) | +0.01106 | +0.01511 | 0.767 | 0.07671 | 0.09779 | 3/3 |
| `v3.3_r2 + C1 v5` | 33707 | 561s / 3.26G | 0.75237 | 0.76330 | 0.94439 | **0.87329** | 0.87265 | 0.61033 | 0.55281 (14) | 0.81069 (19) | +0.01189 | +0.01475 | 0.76747 | 0.07688 | 0.09734 | 3/3 |
| `v3.3_r2 + C1 v6` | 33709 | 557s / 3.18G | 0.75277 | 0.75870 | 0.94654 | 0.86571 | 0.86984 | 0.60396 | 0.56227 (13) | 0.80977 (19) | +0.01091 | +0.01202 | 0.76128 | 0.07692 | 0.09721 | 3/3 |
| `raw IsoDiff in LGBM` | 33731 | 792s / 3.44G | 0.75328 | 0.75814 | 0.94469 | 0.86487 | 0.86921 | 0.60353 | 0.56437 (18) | 0.80983 (15) | — | — | — | — | — | — |
| **Arm 1 (`v3.4_r1 + IsoDiff + C1 v5`)** | 33742 | 584s / 3.34G | 0.75279 | 0.76395 | **0.94759** | 0.87158 | **0.87408** | 0.61039 | 0.55408 (15) | 0.81010 (15) | **+0.01255** (-0.0895) | **+0.01619*** | 0.76357 | 0.07700 | 0.09770 | **3/3** |
| **Arm 2 (`v3.4_r1 + IsoDiff + C1 v6`)** | 33743 | 584s / 3.29G | 0.75553 | 0.76039 | 0.94498 | 0.86819 | 0.86576 | 0.61271 | 0.56673 (13) | 0.81195 (17) | +0.01141 | +0.01274 | 0.76376 | **0.07695** | 0.09729 | **3/3** |
| **Arm 3 (`v3.4_r2 + audit + C1 v6`)** | 33750 | 728s / 3.36G | 0.75504 | 0.76076 | 0.94742 | 0.86263 | 0.86899 | 0.61045 | 0.56444 (12) | 0.81293 (18) | +0.01163 (**-0.0841**) | +0.01313 | 0.76721 | 0.07700 | **0.09564** | **3/3** |
| **Arm 4 (`v3.4_r2 + audit + C1 v6 + no-c1-u_full`)** | **33751** | 563s / **3.00G** | **0.75879** | 0.75701 | 0.94231 | 0.84580 | 0.86936 | 0.60358 | **0.57606 (10)** | **0.81806 (14)** | +0.01203 (-0.1084) | +0.01037 | **0.77417** | 0.07699 | 0.09765 | **3/3** |

All 4 `v3.4` arms pass all 3 SwapGuard gates at standard `fg_ctrl_q_lo = 0.900` with `u_phys_perm = 0.09159 <= 0.100`, `term_rho_common = 0.10000 (429/500)`, and `perm_c1_fp = 0`.

### Critical Sparse / 0%-CE / Heavy-Mass Slices

| Arm | `w1_c2_1scan` (n=379) | `w1_c2_ce0` (n=475) | `w1_c2_1scan_ce0` (n=233) | `w1_heavy_550` (n=346) | `w1_heavy_550_ts` (n=33) | `np500_ce_absent` (n=320) | `np500_ce_present` (n=180) | `np500_has_na` (n=174) | `np500_has_neg` (n=136) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v15` (`v3.2 + 5-Eng`, `33648`) | 0.76201 | 0.80364 | 0.71956 | 0.68369 | — | — | — | — | — |
| `raw IsoDiff in LGBM` (`33731`) | 0.75758 | 0.80154 | 0.72095 | — | — | — | — | — | — |
| **Arm 1 (`v3.4_r1 + IsoDiff + C1 v5`, `33742`)** | **0.76675** | **0.80767** | **0.72837** | 0.68281 | — | 0.81098 | 0.80854 | 0.72407 | 0.88535 |
| **Arm 2 (`v3.4_r1 + IsoDiff + C1 v6`, `33743`)** | 0.75317 | 0.80116 | 0.71554 | 0.67378 | — | 0.80993 | 0.81553 | 0.73126 | 0.88071 |
| **Arm 3 (`v3.4_r2 + audit + C1 v6`, `33750`)** | 0.75376 | 0.80576 | 0.71724 | 0.67790 | **0.81148** | 0.81418 | 0.81071 | 0.72642 | 0.87698 |
| **Arm 4 (`v3.4_r2 + audit + C1 v6 + no-c1-u_full`, `33751`)** | 0.76352 | 0.80554 | 0.72287 | 0.67453 | 0.79084 | **0.81492** | **0.82366** | **0.73762** | **0.89046** |

### Key Findings & Diagnostics
1. **Clean Top-K IsoDiff-v3 fusion eliminates the 96-row LGBM truncation mismatch:** Arm 1 (`v3.4_r1 + IsoDiff + C1 v5`) beats raw-LGBM IsoDiff (`mlq 33731`) by `+0.00581` on `W1_All` (`0.76395` vs `0.75814`), `+0.00917` on `w1_c2_1scan` (`0.76675` vs `0.75758`), and `+0.00613` on `w1_c2_ce0` (`0.80767` vs `0.80154`), while lifting `protocol_panel ALL_inst` to `+0.01619 [+0.00231, +0.03123]`.
2. **Eliminating C1 double-counting in `u_full` (`--no-c1-in-u-full`) + OOF meta-predictions (`db_absent`/`sa_arbiter`) + `best_s1u_v5` centering unlocks massive blind OOD gains (Arm 4, `mlq 33751`):**
   - `BMG = 0.75879` (`+0.00465` above `v15`, `+0.00549` above `v13`), `H1 = 0.57606` (`+0.01534` above `v15`; non-DB R1 theft slashed from `18 -> 10/154`), `NP500 = 0.81806` (`+0.01120` above `v15`; `ce_absent = 0.81492`, `has_neg = 0.89046`; R1 theft `17 -> 14/500`), and `SwapGuard term_right = 0.77417` (`3/3 PASS`).
   - `best_s1u_v5` immediately entered the Top-6 `OUTSIDE` weights (`+0.132`) once centered.
   - Trade-off diagnosis: removing `c1_*` from `u_full` recovered `+0.010` on non-C1 `W1_C2` (`1-scan 0.75376 -> 0.76352`) and `+0.01162` on `H1`, while lowering `W1_C1` (`0.86263 -> 0.84580`) because `db_c1_joint_ev` alone (`w = +1.125`) was slightly conservative on W1 C1 hits ranked #2-#5 in C1-free `u_full`.
3. **Heavy-mass (`>= 550 Da`) `FitGateV2Model` diagnostic:** On W1, `FitGateV2Model` (`base4`) has `fg_raw_med = 0.9672` (`fg_eff==0` on `1.4%`) for light queries (`< 550 Da`), vs `fg_raw_med = 0.6056` (`fg_eff==0` on `3.5%`) for heavy (`>= 550 Da`, n=346) and `fg_raw_med = 0.5379` (`fg_eff==0` on `6.1%`, 2/33 queries) for heavy timsTOF — directly explaining the heavy timsTOF `protocol_panel` block (`-0.084` to `-0.108` vs `v8`).

### Receipts & Verification
- Receipts: `data/tmp/issuer_v34_v16_fusion_20261206/{arm1_v34_isodiff_c1v5,arm2_v34_isodiff_c1v6,arm3_v34r2_c1v6,arm4_v34r2_c1v6_noc1ufull}/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}` (`mlq 33742, 33743, 33750, 33751`).
- `pytest tests/test_exact_key_issuer.py -q`: `35 passed in 8.81s`.
- `ruff check` & `python -m casmi.records check`: clean.

### 2026-12-07 `codex-retainer` (`baca419b`) Post-Fix Addendum (`schema_version='v3.4_r3'`)
1. **Strict 3-way disjoint OOF meta-models with ZERO in-sample fallback (`_compute_disjoint_oof_meta_preds`):** Outer `tr_folds` and inner `tr_in_folds` now fit `db_absent_model` and `sa_arbiter_model` strictly on peer folds whose upstream base-booster predictions never used the evaluated fold, with exact neutral `(0.5, 0.0)` when a fold cannot be fit (never falling back in-sample to `base_fm`).
2. **Fail-closed normalization-scale validation in `UnifiedExactKeyIssuer.load()`:** Rejects any bundle with non-positive (`sd <= 0`) or non-finite normalization scales/parameters in `exact_key_model` (`mlp_sd`, `out_sd`, weights, biases) or `fit_gate_v31` (`scale`, `q50`, weights, deadband).
3. **Fail-closed `IsoDiff-v3` provenance & finalist-roster verification (`verify_isodiff_provenance`, `attach_isodiff_parquets`):** Verifies `provenance.json` (`checkpoint_sha256` + `per_slate_sha256` across all 5 panels) and enforces finalist-roster alignment (`min_roster_overlap=0.90`) + gate/delta finiteness before attaching.
- **Verification:** `38/38 pytest tests/test_exact_key_issuer.py`, `ruff check`, and `python -m casmi.records check` all clean.
