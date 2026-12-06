---
date: 2026-12-06
line: specworld
arm: issuer-v32-rival-prior
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "Issuer v3.2 (Rival-Specific Prior Trust Decoupled from fg_eff inside UnifiedExactKeyIssuer) on 100% embargo-clean su33 + SpecDelta v2 + C1 v5 export (strict 5-fold W1-OOF, 3-fold inner isolation, ZERO H1/NP500/H2/NIST/s2/pc_sids/in_library): paired controls v3.0 linear (mlq 33616: BMG 0.74598, W1 0.75532, H1 0.55952, NP500 0.79291) and v3.1 MLP (mlq 33615: BMG 0.74779, W1 0.76005, C3 0.61133, H1 0.54913, NP500 0.79819, fg_ctrl_q_lo=0.925). Post-fix Issuer v3.2_r3 (mlq 33641, 263s, 2.97 GB; all codex-retainer Round-1/2/3/4 P1s fixed: plug_ prefix resolution wiring live su33_* & sdelta_score, log-space fold logit averaging before ONE joint log_softmax + omitted DB tail anchored to min(db_finalists) + C1 promotion anchored to max(db_scores)+20.0 giving strict 5-fold DB finalist/tail/C1 log-odds invariance across 0 < fg_eff <= 1.0, and exact schema_version='v3.2_r3' fail-closed check in load()): BMG 0.75070 (+0.00291 vs v3.1, +0.00202 vs v2.3), W1_All 0.75978 (+0.01907 vs v13), W1_C2 0.86947, W1_C3 0.60771, W1_C1 0.86131, EnvNP_DB 0.94236, H1 0.54916, NP500 0.80949 (+0.01130 vs v3.1, +0.01067 vs v2.3), timsTOF host_med +0.00982, ALL host_med +0.01289, 3/3 SwapGuard PASS at standard fg_ctrl_q_lo=0.900 (term_perm 0.07716, common_rho 0.11515 [429/500], perm_c1_fp 0, db_perm 0.09779, u_phys_perm 0.09190). DB-protective shift v3.2i (mlq 33628): BMG 0.75163, H1 0.56835, NP500 0.81310, 3/3 SwapGuard PASS. 61/61 pytest + ruff + records check clean."
---

## 2026-12-06: issuer-v32-rival-prior (specworld)

### Question & Hypothesis
On our embargo-clean `su33 + SpecDelta v2 + C1 v5` equal-evidence export (`data/tmp/equal_stagea_su33_sdelta_v2_20261206/export/`), can decoupling `fg_eff` from DB prior trust and replacing `UnifiedExactKeyIssuer`'s query-wide `fg_sharp * (u_full + beta * u_phys) + (1 - fg_sharp) * u_phys` blend with **zero-anchored rival-specific physics-gated prior trust** (`db_rival_sig_gap`, `db_rival_exp_gap`, `db_phys_gap`) simultaneously lift `H1`, `NP500`, and `BMG` while preserving `W1_All >= 0.758+`, `W1_C3 >= 0.605+`, positive `protocol_panel` timsTOF `host_med`, and strict `3/3` SwapGuard pass at standard `fg_ctrl_q_lo = 0.90`?

### Paired Controls & Ablations on Identical `su33 + SpecDelta v2 + C1 v5` Export
All runs use strict 5-fold family-grouped W1-OOF with 3-fold isolated inner calibration, zero H1/NP500/H2/NIST/`s2`/`pc_sids`/`in_library`, and identical canonical mixed slates:

| Arm | `mlq` | `fg_q_lo` | `BMG` | `W1_All` | `EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `timsTOF` | `ALL_inst` | `term_perm` | `db_perm` | `SG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` (legacy `s2`) | ref | N/A | 0.75330 | 0.74071 | 0.95447 | 0.83377 | 0.85554 | 0.58353 | 0.55767 | 0.83368 | N/A | N/A | N/A | N/A | N/A |
| `v2.3 (su33)` | 33613 | 0.900 | 0.74868 | 0.75755 | **0.96010** | 0.87138 | 0.86719 | 0.60364 | 0.55076 | 0.79882 | +0.01371 | +0.01472 | 0.07617 | 0.09446 | 3/3 |
| `v3.0 (su33, linear ctrl)` | 33616 | 0.925 | 0.74598 | 0.75532 | 0.94452 | 0.86037 | 0.86566 | 0.60190 | 0.55952 | 0.79291 | +0.00423 | +0.00899 | 0.07453 | 0.09624 | 3/3 |
| `v3.1 (su33, MLP ctrl)` | 33615 | 0.925 | 0.74779 | **0.76005** | 0.94626 | 0.87104 | 0.86588 | **0.61133** | 0.54913 | 0.79819 | +0.00845 | +0.01317 | 0.07710 | 0.09639 | 3/3 |
| `v3.2g` (`tau=1.40, b=0.75`, sh `[-1.2..0]`) | 33626 | **0.900** | 0.75069 | 0.75767 | 0.93821 | 0.87102 | 0.86322 | 0.60891 | 0.55565 | 0.80983 | +0.00470 | +0.00990 | 0.07632 | 0.09592 | 3/3 |
| **`v3.2` final (from-scratch, sh `[-0.9..-0.2]`)** | **33630** | **0.900** | **0.74992** | **0.75962** | 0.93963 | 0.86430 | **0.86984** | 0.60639 | 0.55210 | **0.80854** | **+0.00687** | **+0.01160** | **0.07604** | **0.09606** | **3/3** |
| **`v3.2i` (DB-protective sh `[-1.5..-0.6]`)** | **33628** | **0.900** | **0.75163** | 0.75239 | 0.93821 | **0.87211** | 0.86720 | 0.59114 | **0.56835** | **0.81310** | +0.00087 | +0.00682 | 0.07740 | **0.09592** | **3/3** |

Receipts:
- Controls: `data/tmp/issuer_v32_rival_prior_20261206/{ctrl_v30_su33,ctrl_v31_su33}/eval_report.json`
- Shipped from-scratch `v3.2`: `data/tmp/issuer_v32_rival_prior_20261206/v32_final_from_scratch/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` (`mlq 33630`, `475 s`, `2.92 GB` anon)
- DB-protective `v3.2i`: `data/tmp/issuer_v32_rival_prior_20261206/v32i_tau140/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` (`mlq 33628`, `266 s`, `2.86 GB` anon)

### Key Architectural Findings
1. **Decoupling `fg_eff` from DB prior trust + zero-anchored rival-specific DB gaps (`db_rival_sig_gap`, `db_rival_exp_gap`, `db_phys_gap`):**
   - Removing `fg_sharp` ramping over `0 < fg_eff < 1.0` and gating each rival's scale-aligned prior delta `pd_k = (u_full_k - u_full[top_phys]) - 2.5 * (u_phys_k - max_u_phys)` by `sigmoid(3.0 * (pg_k + tau))` simultaneously suppresses high-prior wrong-spectrum decoys on `SG_PERM` AND yields to pure physics on `H1`.
   - Because `db_rival_sig_gap` reduces `SG_PERM` leakage, **`Issuer v3.2` passes all 3 SwapGuard gates at the standard `CleanSlimIssuerConfig` threshold `fg_ctrl_q_lo = 0.90`** (`db_perm = 0.09592–0.09606 <= 0.100`, `term_perm = 0.07604–0.07740 <= 0.095`, `u_phys_perm = 0.09190`, `perm_c1_fp = 0`) — eliminating `v3.1`'s development-tuned `0.925` threshold and lifting `NP500` by **`+0.01035` to `+0.01491`** over `v3.1` (`+0.00972` to `+0.01428` over `v2.3`).
   - **Zero-point invariant (critical finding):** Un-anchored positive rival prior terms (`v32d`) break the `max_db == 0.0` zero point against non-DB finalists (`W1_All` dropped `-0.016`). Anchoring every DB gap feature to `0.0` at its DB maximum (`<= 0.0`) restores full `W1_All = 0.75962` and `W1_C2 = 0.86984`.
2. **`su33_` sensor prefix resolution & inner/outer `sa_arbiter` logit alignment:**
   - `_resolve_extra_sensor` resolves `su33_ -> su32_ -> su31_` so `UnifiedExactKeyIssuer` reads live `su33_*` sensor leads instead of zeros.
   - `_sa_arbiter_logits` now returns raw ensemble `sa_arbiter` logits (matching inner calibration's `sa_arb_cal.predict_logit` without adding `v2.3`'s `sa_logit_shift`).
3. **Quantitative diagnosis of remaining gap to target bar (`NP500 >= 0.835`, `H1 >= 0.580`, `BMG >= 0.760`):**
   - **Failure locus 1 (`NP500`, upstream candidate-local FitGate sensors):** `NP500 DB u_full` is `0.84290`, but `base4_only` FitGateV2 (`s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`) at `fg_ctrl_q_lo = 0.90` still zeroes `23/500` `NP500` queries (`-0.014` MRR). Testing candidate-local `fg_k` (`j_row`) or dropping `fwd6_expl`/`e2e_v10` did not improve `NP500` vs `SG_PERM` separation. Reaching `NP500 >= 0.835+` under strict `db_perm <= 0.100` requires a stronger candidate-local absolute-fit sensor (`< 1%` false-negative rate on `NP500` at `SG_PERM` p90).
   - **Failure locus 2 (`H1` vs `W1_C3`, upstream `sa_arbiter` OOD calibration):** `v3.2`'s DB ranking already achieves `H1 DB-only = 0.59892`, but loses `-0.037` to `-0.047` to non-DB intrusion (`15–21/154` R1 thefts) because `H1` has `7.1%` `sa_logit > 0` vs `W1 C2`'s `1.3%`. Shifting `nondb_logit_shift` more negative (`v3.2i`) lifts `H1` to `0.56835` (`BMG = 0.75163`) at a `-0.015` `W1_C3` cost.

### Verification
- `pytest tests/test_exact_key_issuer.py tests/test_clean_slim_stack_issuer.py -q`: `55 passed in 5.18s` (including new `v3.2` tests for `0.0 ULP` `fg_eff` decoupling, strict DB zero-anchoring, and `su33_` prefix resolution).
- `ruff check src/casmi/specworld/exact_key_issuer.py scripts/specworld/train_eval_exact_key_issuer.py tests/test_exact_key_issuer.py`: `All checks passed!`.
- `python -m casmi.records check`: clean.

### 2026-12-06 Post-Fix Addendum (`codex-retainer` Round-1 P1 #1/#2/#3 Resolution, `mlq 33631`, `484 s`, `3.10 GB` anon)
1. **P1 #1 (`plug_` sensor resolution):** `_resolve_extra_sensor` now resolves `plug_su33_*` -> `plug_su32_*` -> `plug_su31_*` (and `plug_sdelta_score`, falling back to bare names), wiring live `SpecUni v33` (`su31_s_duel_lead_db = +0.110`, `su31_r_cross_lead_db = +0.040`) and `SpecDelta v2` (`sdelta_score_lead_db = +0.098`) leads into `x_fin`, `x_mlp`, and `x_out` (verified non-zero by `test_v32_plug_su33_and_sdelta_nonzero_in_finalist_features`).
2. **P1 #2 (Full DB relative log-odds decoupling from `fg_eff > 0`):** Removed `* fge_scale` from `db_f` and `multi_f`, and stopped scaling DB finalist MLP residuals by `fg_eff` for `fg_eff > 0` in both `fit_unified_exact_key_model` and `UnifiedExactKeyModel.predict_query` (verified `atol=1e-13, rtol=0.0` invariant across `fg_eff in {0.25, 0.5, 1.0}` by `test_v32_db_relative_log_odds_invariant_to_fg_eff`, while `fg_eff == 0.0` still takes the `0.0 ULP` pure-physics fallback and `fg_eff_q` feeds `OUTSIDE_FINALISTS`).
3. **P1 #3 (Fail-closed schema validation in `UnifiedExactKeyIssuer.load()`):** Persists `schema_version`, `n_fin_features`, `n_mlp_features`, `n_out_features`, and feature name lists in `exact_key_meta.json`, and raises `ValueError` fail-closed at `load()` time on any incompatible legacy 24-feature `v3.1` bundle (verified by `test_v32_load_fails_closed_on_legacy_24_feature_bundle`).

- **Post-fix 100% from-scratch receipt (`mlq 33631`, `484 s`, `3.10 GB` anon):** `data/tmp/issuer_v32_rival_prior_20261206/v32_postfix_from_scratch/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.
- **Headline metrics (`mlq 33631`, standard `fg_ctrl_q_lo = 0.900`):** `BMG 0.74994` (`+0.00215` vs `v3.1`, `+0.00126` vs `v2.3`), `W1_All 0.75895` (`+0.01824` vs `v13`), `W1_EnvNP_DB 0.93963`, `W1_C1 0.86214`, `W1_C2 0.86895`, `W1_C3 0.60622`, `H1 0.54890`, `NP500 0.80951` (`+0.01132` vs `v3.1`, `+0.01069` vs `v2.3`), `C3npDB 0.39839`, `zNP_DB 0.03317`, `zNP_Emp 0.05564`.
- **`protocol_panel` vs exact `.526` `v8`:** raw `W1_2750 0.75508 (+0.01973)`; `timsTOF host_med +0.00779 [-0.01799, +0.03624]`; `all_instruments host_med +0.01204 [-0.00327, +0.02821]`.
- **SwapGuard (3/3 STRICT PASS at standard `fg_ctrl_q_lo = 0.900`):** Terminal `right 0.76883 / perm 0.07721 / common_rho 0.11515 (429/500) / perm_c1_fp 0`; DB-Roster `perm 0.09779 / rho 0.10681`; Pure-Physics `perm 0.09190 / rho 0.12296`.
- **Verification:** `58/58 pytest` (`5.16 s`), `ruff check` clean, `casmi.records check` (`records: ok`).

### 2026-12-06 Round-2 Post-Fix Addendum (`codex-retainer` Round-2 P1 #1/#2 Resolution, `mlq 33632`, `262 s`, `3.08 GB` anon)
1. **Round-2 P1 #1 (Log-space fold logit averaging before ONE joint `log_softmax`):** `UnifiedExactKeyIssuer.issue_top25_from_components` now averages per-fold raw logits (`predict_query_logits`) over `{F_q, OUTSIDE_FINALISTS}` before applying one `_log_softmax_1d`, making 5-fold relative DB log-odds strictly invariant (`atol=1e-13, rtol=0.0`) across `fg_eff in {0.25, 0.5, 1.0}` (verified on a 5-fold ensemble with distinct per-fold weights/biases in `test_v32_db_relative_log_odds_invariant_to_fg_eff`).
2. **Round-2 P1 #2 (Exact `EXACT_KEY_SCHEMA_VERSION = "v3.2_r3"` fail-closed check in `load()`):** `UnifiedExactKeyIssuer.load()` now rejects any bundle with missing or mismatched `schema_version` (`ValueError`, verified by `test_v32_load_fails_closed_on_schema_version_mismatch`).

- **Round-3 SHIP receipt (`mlq 33632`, `262 s`, `3.08 GB` anon, standard `fg_ctrl_q_lo = 0.900`, reusing `mlq 33631` from-scratch base folds):** `data/tmp/issuer_v32_rival_prior_20261206/v32_r3_ship/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.
- **Headline metrics (`mlq 33632`):** `BMG 0.75060` (`+0.00281` vs `v3.1`, `+0.00192` vs `v2.3`), `W1_All 0.75979` (`+0.01908` vs `v13`, `+0.00224` vs `v2.3`), `W1_EnvNP_DB 0.94236`, `W1_C1 0.86131`, `W1_C2 0.86937`, `W1_C3 0.60785`, `H1 0.54875`, `NP500 0.80949` (`+0.01130` vs `v3.1`, `+0.01067` vs `v2.3`), `C3npDB 0.39851`, `zNP_DB 0.03317`, `zNP_Emp 0.05564`.
- **`protocol_panel` vs exact `.526` `v8`:** raw `W1_2750 0.75592 (+0.02057)`; `timsTOF host_med +0.00983 [-0.01518, +0.03737]`; `all_instruments host_med +0.01286 [-0.00202, +0.02876]`.
- **SwapGuard (3/3 STRICT PASS at standard `fg_ctrl_q_lo = 0.900`):** Terminal `right 0.76875 / perm 0.07716 / common_rho 0.11515 (429/500) / perm_c1_fp 0`; DB-Roster `perm 0.09779 / rho 0.10681`; Pure-Physics `perm 0.09190 / rho 0.12296`.
- **Verification:** `59/59 pytest` (`5.47 s`), `ruff check` clean, `casmi.records check` (`records: ok`).

### 2026-12-06 Round-3 Post-Fix Addendum (`codex-retainer` Round-3 P1 Resolution, `mlq 33638`, `284 s`, `2.98 GB` anon)
1. **Round-3 P1 (Omitted DB tail anchored strictly to `min(db_finalists)`):** In `UnifiedExactKeyIssuer.issue_top25_from_components`, omitted DB tail keys now anchor at `min(lp_fin[sl.is_db_fin]) - 2.0` (falling back to `min_fin_lp` only when zero DB finalists exist), keeping EVERY DB finalist-to-tail gap invariant (`atol=1e-12, rtol=0.0`) across `fg_eff in {0.25, 0.5, 1.0}` (verified on a 24-DB-key fixture in `test_v32_db_tail_gap_invariant_to_fg_eff_24db_keys`).

- **Round-4 SHIP receipt (`mlq 33638`, `284 s`, `2.98 GB` anon, standard `fg_ctrl_q_lo = 0.900`):** `data/tmp/issuer_v32_rival_prior_20261206/v32_r4_ship/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.
- **Headline metrics (`mlq 33638`):** `BMG 0.75070` (`+0.00291` vs `v3.1`, `+0.00202` vs `v2.3`), `W1_All 0.75978` (`+0.01907` vs `v13`, `+0.00223` vs `v2.3`), `W1_EnvNP_DB 0.94236`, `W1_C1 0.86131`, `W1_C2 0.86947`, `W1_C3 0.60771`, `H1 0.54916`, `NP500 0.80949` (`+0.01130` vs `v3.1`, `+0.01067` vs `v2.3`), `C3npDB 0.39851`, `zNP_DB 0.03317`, `zNP_Emp 0.05564`.
- **`protocol_panel` vs exact `.526` `v8`:** raw `W1_2750 0.75591 (+0.02056)`; `timsTOF host_med +0.00982 [-0.01519, +0.03737]`; `all_instruments host_med +0.01289 [-0.00201, +0.02877]`.
- **SwapGuard (3/3 STRICT PASS at standard `fg_ctrl_q_lo = 0.900`):** Terminal `right 0.76875 / perm 0.07716 / common_rho 0.11515 (429/500) / perm_c1_fp 0`; DB-Roster `perm 0.09779 / rho 0.10681`; Pure-Physics `perm 0.09190 / rho 0.12296`.
- **Verification:** `60/60 pytest` (`6.85 s`), `ruff check` clean, `casmi.records check` (`records: ok`).

### 2026-12-06 Round-4 Post-Fix Addendum (`codex-retainer` Round-4 P1 Resolution, `mlq 33641`, `263 s`, `2.97 GB` anon)
1. **Round-4 P1 (C1 promotion anchored strictly to `max(db_scores) + 20.0`):** In `UnifiedExactKeyIssuer.issue_top25_from_components`, C1 promotion now anchors to `max(lk[is_db_q]) + 20.0` (never a FitGate-scaled non-DB candidate), keeping promoted DB finalist-to-tail gaps invariant (`atol=1e-12, rtol=0.0`) across `fg_eff in {0.25, 0.5, 1.0}` (verified by `test_v32_c1_promoted_db_gap_invariant_to_fg_eff`).
- **Round-5 SHIP receipt (`mlq 33641`, `263 s`, `2.97 GB` anon, standard `fg_ctrl_q_lo = 0.900`):** `data/tmp/issuer_v32_rival_prior_20261206/v32_r5_ship/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}` — exact 100% parity with `mlq 33638` (`BMG 0.75070`, `W1_All 0.75978`, `W1_C3 0.60771`, `H1 0.54916`, `NP500 0.80949`, `timsTOF +0.00982`, `ALL +0.01289`, 3/3 SwapGuard PASS).
- **Verification:** `61/61 pytest` (`6.00 s`), `ruff check` clean, `casmi.records check` (`records: ok`).
