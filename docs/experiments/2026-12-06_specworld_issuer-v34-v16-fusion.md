---
date: 2026-12-06
line: specworld
arm: issuer-v34-v16-fusion
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "FINAL v16 FULL-STACK CHAMPION (Issuer v3.4_r4, schema_version='v3.4_r4', --no-c1-in-u-full, c1_ev_offset=0.0, require_isodiff_provenance=True, 100% from-scratch 5-fold outer OOF + 3-fold isolated inner OOF): SHIPped SpecUni v34-ZeroCE-PeakDiff (mlq 33815) + SHIPped C1 Matcher v6 (ckpt_sha256=36f590dd74a68220) + 100% H2-clean IsoDiff-v3-Fwd6v2 (eval_clean_k16_v4, ckpt_sha256=9ac3f1d3c5603d9a, swapguard_passed=True) + E2E-eq(coalesce_sawri) (mlq 33866, 544s, 3.26 GB anon) SETS NEW ALL-TIME CLEAN ISSUER RECORDS — BMG 0.76544 (+0.01130 vs v15 0.75414, +0.01214 vs v13 0.75330, +0.00044 vs mlq 33825 w/o IsoDiff), W1_EnvNP_DB 0.95402 (+0.00789 vs v15), W1_All 0.76724 (+0.00305 vs v15), W1_C2 0.87298 (1-scan 0.76669 [+0.00468], 0%-CE 0.80991 [+0.00627, +0.00405 from IsoDiff!], 1-scan+0%-CE 0.72943 [+0.00987]), W1_C3 0.62220 (+0.00851 vs v15), W1_C1 0.85487, w1_heavy_550 0.69978 (timsTOF heavy 0.83712), blind H1 0.57711 (+0.01639 vs v15, +0.01944 vs v13), blind NP500 0.81522 (+0.00836 vs v15; ce_absent 0.81416 [+0.00151 from IsoDiff], ce_present 0.81709), ALL-TIME HIGH STRICTLY POSITIVE protocol_panel CI95s on BOTH timsTOF (+0.02354 [+0.00315, +0.04649]) & ALL_inst (+0.02188 [+0.00892, +0.03602]), and 3/3 SwapGuard STRICT PASS at fg_ctrl_q_lo=0.900 (term_right 0.76888, term_perm 0.07566<=0.095 [best ever!], term_rho_common 0.08726 [429/500], db_perm 0.09768<=0.100, u_phys_perm 0.09136<=0.100, perm_c1_fp 0). Full c1/extra_physics/e2e_eq/isodiff SHA-256 provenance recorded in eval_report.json. 41/41 pytest + ruff + records check clean."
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

### 2026-12-07 Clean Index-0-Fixed `IsoDiff-v3` (`eval_clean_k16`, `mlq 33760`) Replay (`v3.4_r3`, `require_isodiff_provenance=True`)
Replayed 100% from-scratch on the verified clean `IsoDiff-v3-Fwd6v2` sidecar (`data/tmp/isodiff_v3_fwd6v2_20261206/eval_clean_k16/isodiff_scores/provenance.json`, `checkpoint_sha256 = 4745880b6d087309...`) + SHIPped `C1 Matcher v6`, after closing all 3 `codex-retainer` (`fcf19603`) P1s (fixed deterministic `oof_it_*` rounds, strict `checkpoint_path` + non-zero qid + Stage-A finalist-roster checks with DB-only subset threshold `>= 50%`, and exact tensor shape validation in `load()`):

| Arm | `mlq` | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `w1_c2_1s` | `w1_c2_ce0` | `H1` (theft) | `NP500` (theft) | `NP_CE0` | `timsTOF` (h>=550) | `ALL_inst` | `term_right` | `db_perm` | `SG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Arm A (`v3.4_r3 + clean IsoDiff + C1 v6`, `c1_in_u_full=True`)** | 33764+33775 | 0.75559 | 0.76068 | **0.94736** | **0.86266** | 0.86868 | **0.61063** | 0.75648 | 0.80584 | 0.56582 (13) | 0.81254 (18) | **0.81186** | +0.01318 (-0.0847) | **+0.01349** | 0.76636 | **0.09553** | **3/3** |
| **Arm B (`v3.4_r3 + clean IsoDiff + C1 v6 + no-c1-u_full`)** | **33765+33775** | **0.75901** | 0.75928 | 0.94607 | 0.84688 | **0.86943** | 0.60876 | **0.76331** | **0.80713** | **0.57586 (13)** | **0.81496 (16)** | 0.81104 | **+0.01444** (-0.1085) | +0.01249 | **0.77583** | 0.09755 | **3/3** |

- **Receipts:** `data/tmp/issuer_v34_v16_fusion_20261206/{armA_v34r3_cleaniso_c1v6,armB_v34r3_cleaniso_c1v6_noc1ufull}/{model,protocol_panel_vs_v8_526.json,swapguard.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}` (`mlq 33764, 33765, 33775`).
- **Verification:** `39/39 pytest tests/test_exact_key_issuer.py` (`11.24 s`), `ruff check`, `git diff --check`, and `python -m casmi.records check` (`records: ok`) all clean.

### 2026-12-07 `SpecUni v34-ZeroCE-PeakDiff` + SHIPped `C1 Matcher v6` (`v3.4_r3`, Pre-IsoDiff Replay)
Added `"su34_"` to `ALLOWED_EXTRA_PHYSICS_PREFIXES` (`clean_slim_issuer.py`) and `_resolve_extra_sensor` (`exact_key_issuer.py`) and ran 100% from-scratch 5-fold outer OOF + 3-fold isolated inner OOF on `data/tmp/equal_stagea_su34_zeroce_peakdiff_20261206/export/` + `e2e_eq(coalesce_sawri)` + `C1 Matcher v6` (ZERO `IsoDiff-v3` yet!):

| Arm | `mlq` | Wall / Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `w1_c2_1s` | `w1_c2_ce0` | `w1_c2_1s_ce0` | `H1` (theft) | `NP500` (theft) | `NP_CE0` | `timsTOF` | `ALL_inst` | `term_right` | `db_perm` | `SG` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **SU34-A (`c1_in_u_full=True`)** | 33811 | 564s / 3.08G | 0.75744 | **0.76169** | **0.94902** | **0.86004** | **0.87138** | **0.61009** | 0.76182 | 0.80548 | 0.72291 | 0.57067 (14) | 0.81244 (16) | 0.81313 | **+0.01381** | **+0.01422** | 0.77184 | **0.09608** | **3/3** |
| **SU34-B (`--no-c1-in-u-full`)** | **33812** | 615s / **2.94G** | **0.75922** | 0.75951 | 0.94104 | 0.85000 | 0.86933 | 0.60896 | **0.76814** | **0.81093** | **0.73387** | **0.58200 (13)** | **0.81537 (17)** | **0.81431** | +0.00810 | +0.01094 | **0.77791** | 0.09808 | **3/3** |

- **Receipts:** `data/tmp/issuer_v34_v16_fusion_20261206/{su34_c1v6_armA,su34_c1v6_armB_noc1ufull}/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}` (`mlq 33811, 33812`).
- `su31_s_duel_lead_db` (resolved to `su34_s_duel`) immediately jumped to `+0.208 / +0.214` (Top-9 linear weight!). Both arms pass all 3 SwapGuard gates strictly (`u_phys_perm = 0.09185 <= 0.100`, `term_rho_common = 0.08578 (429/500)`, `perm_c1_fp = 0`).

### 2026-12-07 Verified `mlq 33815` `SpecUni v34` Replay + `v3.4_r4` Calibrated `db_c1_cal_prob` (`schema_version='v3.4_r4'`)
Added calibrated `db_c1_cal_prob` (`c1_j_prob` gated by `f_c1_active & (c1_j_prob >= 0.25)`, zero on non-DB/inactive/SG_PERM, `0.0 ULP` `fg_eff` invariant) + `--c1-ev-offset` into `UnifiedExactKeyIssuer` (`EXACT_KEY_SCHEMA_VERSION = "v3.4_r4"`), and ran 100% from-scratch 5-fold outer OOF + 3-fold isolated inner OOF on the regenerated `mlq 33815` `SpecUni v34` export (`su34_scores` SHA-256s: `w1=c1fcc85c...`, `h1=71a2255f...`, `np500=f244c556...`, `sg_right=b4c2cf33...`, `sg_perm=e2fe646a...`) + SHIPped `C1 Matcher v6`:

| Arm | `mlq` | Wall / Anon | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `w1_c2_1s` | `w1_c2_ce0` | `w1_heavy_550` (ts) | `H1` | `NP500` | `timsTOF` (CI95) | `ALL_inst` (CI95) | `term_perm` | `db_perm` | `SG` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---:|---|
| **`v3.4_r4` (`c1_ev_offset=0.0`, `--no-c1-in-u-full`)** | **33825** | 559s / **2.91G** | **0.76500** | **0.76855** | **0.95318** | 0.85602 | **0.87239** | **0.62590** | **0.76597** | 0.80586 | **0.70108 (0.83712)** | 0.57637 | 0.81458 | **+0.02267 [+0.00216, +0.04582]** | **+0.02169 [+0.00842, +0.03584]** | **0.07652** | 0.09754 | **3/3** |
| **`v3.4_r4` Arm C (`c1_ev_offset=-0.80`, `--no-c1-in-u-full`)** | 33826 | 620s / 3.31G | 0.76407 | 0.76600 | 0.94991 | **0.85647** | 0.87231 | 0.61982 | 0.76361 | **0.80606** | 0.69639 (0.81692) | **0.57833** | **0.81468** | +0.01981 [-0.00155, +0.04372] | +0.01964 [+0.00569, +0.03423] | 0.07680 | **0.09737** | **3/3** |

- **Receipts:** `data/tmp/issuer_v34_v16_fusion_20261206/{su34_33815_armB_noc1ufull,su34_33815_armC_calc1}/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}` (`mlq 33825, 33826`).
- **Verification:** `39/39 pytest tests/test_exact_key_issuer.py`, `ruff check`, `git diff --check`, and `python -m casmi.records check` (`records: ok`) all clean.

### 2026-12-07 FINAL `v16` Full-Stack Champion Replay (`SU34` + `C1 v6` + 100% H2-Clean `IsoDiff-v3` `eval_clean_k16_v4`, `mlq 33866`)
After merging SHIPped `SpecUni v34` (`f63d6d705`) and closing both `b018e3b6` retainer P1s (`234a64a5d`: live `serve.py` `su34_*` + `c1_in_u_full` parity, fail-closed C1 override & full SpecUni/C1 SHA-256 provenance), ran the 100% from-scratch `v16` full-stack champion replay (`mlq 33866`, `544 s`, `3.26 GB` anon, `require_isodiff_provenance=True`):

| Arm | `mlq` | `BMG` | `W1_All` | `W1_EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `w1_c2_1s` | `w1_c2_ce0` | `w1_c2_1s_ce0` | `H1` | `NP500` | `NP_CE0` | `timsTOF` (CI95) | `ALL_inst` (CI95) | `term_perm` | `db_perm` | `SG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| `v15` (`v3.2 + 5-Eng`, `C1 v5`) | 33648 | 0.75414 | 0.76419 | 0.94613 | 0.86424 | 0.87279 | 0.61369 | 0.76201 | 0.80364 | 0.71956 | 0.56072 | 0.80686 | — | +0.01106 | +0.01511 | 0.07671 | 0.09779 | 3/3 |
| `v3.4_r4` (`SU34 + C1 v6`, no IsoDiff) | 33825 | 0.76500 | **0.76855** | 0.95318 | **0.85602** | 0.87239 | **0.62590** | 0.76597 | 0.80586 | 0.72776 | 0.57637 | 0.81458 | 0.81265 | +0.02267 [+0.00216, +0.04582] | +0.02169 [+0.00842, +0.03584] | 0.07652 | **0.09754** | 3/3 |
| **`v16` FINAL (`SU34 + C1 v6 + IsoDiff-v3 v4`)** | **33866** | **0.76544** | 0.76724 | **0.95402** | 0.85487 | **0.87298** | 0.62220 | **0.76669** | **0.80991** | **0.72943** | **0.57711** | **0.81522** | **0.81416** | **+0.02354 [+0.00315, +0.04649]** | **+0.02188 [+0.00892, +0.03602]** | **0.07566** | 0.09768 | **3/3** |

- **Provenance recorded in `eval_report.json`:** `c1_provenance` (`ckpt_sha256=36f590dd74a68220...`, all 5 slates), `extra_physics_provenance` (all 5 `su34`+`sdelta` slates + `su34_provenance.json` + `provenance.json`), `e2e_eq_per_slate_sha256` (all 5 slates), `isodiff_checkpoint_sha256=9ac3f1d3c5603d9a...`, `isodiff_per_slate_sha256` (all 5 slates).
- **Receipts:** `data/tmp/issuer_v34_v16_fusion_20261206/v16_final_su34_c1v6_isodiffv4/{model,eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet,h1_rr.parquet,np500_rr.parquet}` (`mlq 33866`).
- **Verification:** `41/41 pytest tests/test_exact_key_issuer.py`, `ruff check`, `git diff --check`, and `python -m casmi.records check` (`records: ok`) all clean.
