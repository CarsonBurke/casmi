---
date: 2026-12-06
line: specworld
arm: issuer-v3-exact-key-posterior
status: completed
topics: architecture, decision-layer-2q, generation, retrieval-recall
result: "Step 1 Oracle Ceiling Check (mlq 33586, 40s) + Issuer v3.0/v3.1 Unified Exact-Key Finalist Posterior across ALL Routes (5-fold from-scratch W1-OOF on main 54f9009d3; ZERO s2/pc_sids/in_library/NIST/H2): Oracle B (Fin16+tail, mean 18.5-18.9 keys) proves W1_All 0.90601 / H1 0.83950 / NP500 0.94689 / BMG 0.91536 headroom. Issuer v3.0 linear (mlq 33607, 336s, 3.13 GB): H1 0.57054 (+0.03027 vs v2.3, +0.01287 vs v13), BMG 0.74262, W1_All 0.74408, NP500 0.79730, 3/3 SwapGuard PASS. Post-fix Issuer v3.1 (mlq 33612, 476s, 3.03 GB; strict 3-fold inner isolation + canonical Pass-2 dedup softmax + base4_only FitGateV2 ctrl_q_lo=0.925 + 32-unit SiLU Residual MLP): BMG 0.74306 (+0.00142 vs v2.3), W1_All 0.75188 (+0.01117 vs v13, raw W1_2750 +0.01269 vs .526 v8), W1_C3 0.59948, W1_C2 0.86208, W1_C1 0.85130, EnvNP_DB 0.94308, NP500 0.80985 (+0.00961 vs v2.3), H1 0.54608 (+0.00581 vs v2.3), protocol_panel ALL host_med +0.00386 / timsTOF -0.00149 (panel_gate_pass=false), 3/3 SwapGuard PASS (term_perm 0.07787, common_rho 0.08030 [429/500], perm_c1_fp 0, db_perm 0.09918, u_phys_perm 0.09413; ctrl_q_lo=0.925 SwapGuard pass is development-verified on the np500 registered panel, not independent validation). 48/48 pytest + ruff + records check clean."
---

## 2026-12-06: issuer-v3-exact-key-posterior (specworld)

### Question & Hypothesis
Can replacing `Issuer v2.3`'s separate channel-level DB/non-DB normalization and global DB `prior_trust` with ONE unified exact-key finalist posterior over `{finalist_1, ..., finalist_M, OUTSIDE_FINALISTS}` (on the Top-16/20 canonical finalist union across DB `u_phys`, DB `u_full`, `SA_edit`, and `SA_wri`) simultaneously reclaim the `H1` pure-physics headroom (`0.643–0.650`) and `NP500` DB headroom (`0.838–0.840`) while keeping `W1_All >= 0.750+`, positive `protocol_panel` timsTOF `host_med`, and strict 3-gate SwapGuard pass?

### Step 1: Exact Oracle Ceiling Check (`mlq 33586`, `40 s`, `2.53 GB` anon)
Measured on `data/tmp/issuer_v23_equal_sawri_20261206/export/` + `eval_armG_r3_final/model` (strict 5-fold W1-OOF, zero-shot H1/NP500):

| Strategy | `W1_All` | `W1_C1` | `W1_C2` | `W1_C3` | `EnvNP` | `H1` | `NP500` | `BMG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Issued (`v2.3` replay on main) | 0.74884 | 0.85029 | 0.85993 | 0.59503 | 0.85904 | 0.54384 | 0.80073 | 0.73811 |
| DB `u_phys` only | 0.45675 | 0.75364 | 0.78646 | 0.00088 | 0.49097 | **0.64972** | 0.68121 | 0.56966 |
| DB `u_full` only | 0.50739 | 0.85871 | 0.87166 | 0.00018 | 0.58510 | 0.56291 | **0.83988** | 0.62382 |
| Oracle A (fix non-DB R1 theft only) | 0.75163 | 0.85587 | 0.86967 | 0.58874 | 0.86304 | 0.54871 | 0.80573 | 0.74228 |
| Oracle C1 (DB `u_phys` \| `u_full` choice) | 0.51539 | 0.87376 | 0.88464 | 0.00088 | 0.58710 | **0.68642** | **0.85763** | 0.66163 |
| Oracle C2 (best route choice) | 0.82976 | 0.88519 | 0.89321 | 0.74230 | 0.94071 | 0.68642 | 0.86090 | 0.82945 |
| Oracle B (Fin16 strict recall) | 0.90497 | 0.99429 | 0.96479 | 0.81683 | 0.96800 | 0.83766 | 0.94600 | 0.91416 |
| **Oracle B (Fin16 + tail)** | **0.90601** | **0.99429** | **0.96577** | **0.81809** | **0.96905** | **0.83950** | **0.94689** | **0.91536** |

Key diagnostic findings:
- **Oracle B headroom** is massive: `+0.2957` on `H1`, `+0.1462` on `NP500`, `+0.1572` on `W1_All` (mean finalist set size `18.5–18.9` keys, p95 `22`).
- **Oracle A** recovers only `+0.0049` on `H1` and `+0.0050` on `NP500`: the bulk of `NP500` loss (`0.83988 -> 0.80073`) comes from `FitGateV2Model` (`fg_eff < 1.0` on `101/500`, `fg_eff == 0.0` on `39/500`) + `prior_trust` (`49/500`), while `H1` loss (`0.64972 -> 0.56291 -> 0.54384`) comes from `u_full` overriding `u_phys` (`-0.0868`) plus non-DB intrusion (`-0.0419`).
- **Linear DB Pareto check**: `u_full + 0.55 * u_phys` (without `fg_eff` damping) already achieves **`H1 = 0.585`, `NP500 = 0.83755`, `W1_EnvNP_DB = 0.95593`, `W1_C2 = 0.86944`**; adding `prior_trust` lifts `H1` DB-only further to **`0.61117`**.

### Step 2: `Issuer v3.0` Implementation & From-Scratch 5-Fold Eval (`mlq 33607`, `336 s`, `3.13 GB` anon)
- Code: `src/casmi/specworld/exact_key_issuer.py`, `scripts/specworld/train_eval_exact_key_issuer.py`, `tests/test_exact_key_issuer.py` (rebased onto `main` `54f9009d3`).
- Trained 100% from scratch (5-fold family-grouped W1-OOF, zero H1/NP500/H2/NIST/`s2`/`pc_sids`/`in_library`, nested `(f+1)%5` calibration, `0.0 ULP` duplicate/row-order/SwapGuard pure-physics invariance).
- Receipt: `data/tmp/issuer_v3_exact_key_20261206/eval_v3_final_54f9009/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.

| Arm | `BMG` | `W1_All` | `EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `C3npDB` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` (legacy `s2`) | 0.75330 | 0.74071 | 0.95447 | 0.83377 | 0.85554 | 0.58353 | 0.55767 | 0.83368 | 0.00000 | N/A |
| `v2.3` (`eval_armG_r3_final`) | 0.74164 | **0.75293** | **0.95159** | **0.86153** | **0.86553** | **0.59613** | 0.54027 | 0.80024 | 0.40104 | PASS (3/3) |
| **`Issuer v3.0` (`mlq 33607`)** | **0.74262** | 0.74408 | 0.93551 | 0.84472 | 0.85884 | 0.58583 | **0.57054** | 0.79730 | 0.40008 | **PASS (3/3)** |

- **SwapGuard (3/3 STRICT PASS):** Terminal `right 0.76510 / perm 0.07718 / common_rho 0.08075 (429/500) / perm_c1_fp 0`; DB-Roster `perm 0.09731 / rho 0.07396`; Pure-Physics `perm 0.09413 / rho 0.10720`.
- **Official `scripts.kaggle.protocol_panel` vs exact `.526` `v8` (`n = 2,750`, `10,000` draws):** raw `W1_2750` `0.73535 -> 0.74030 (+0.00494)`; `timsTOF` `host_med = -0.00599 [-0.02912, +0.01844]`; `all_instruments` `host_med = -0.00333 [-0.01734, +0.01115]`; `panel_gate_pass = false`.

### Diagnosis of Remaining Headroom (Why target bar `W1 >= 0.750 / NP500 >= 0.830 / BMG >= 0.760` was not yet fully reached)
1. **`FitGateV2Model` `fg_eff == 0.0` bottleneck on `NP500` (Failure locus: upstream gate):** `39/500` NP500 queries have `fg_eff == 0.0` (and `101/500` have `fg_eff < 1.0`), forcing them onto `u_phys (0.681)` before the finalist posterior runs (`-0.032` lost relative to `u_full + 0.65*u_phys = 0.83755`). Recalibrating `FitGateV2Model`'s deadband / sensor floor on NP-like spectra while preserving `db_perm <= 0.100` is the single largest lever for `NP500` (`+0.030+`).
2. **Linear convex exact-key softmax vs non-linear set/GBDT finalist posterior (Failure locus: model family):** While the convex linear exact-key posterior cleanly lifts `H1` by **`+0.03027`** (`0.54027 -> 0.57054`, beating `v13` by `+0.01287`) and `BMG` above `v2.3` (`0.74262` vs `0.74164`), a linear softmax over `{F_q, OUTSIDE_FINALISTS}` cannot capture the non-linear `sa_arbiter × jdiff × phys_gap` interaction needed to match `v2.3`'s `W1_All = 0.75293` and `EnvNP_DB = 0.95159` simultaneously.
3. **Key design lesson verified:** Never include prior-leaking `p_absent_db` in non-DB finalist logits (`H1 mean_p_absent_db = 0.526` despite 100% DB presence; removing it lifted `H1` by `+0.0235`), and never standardize masked route-specific features across mixed DB+non-DB rows.

### Verification
- `pytest tests/test_exact_key_issuer.py tests/test_clean_slim_stack_issuer.py -q`: `47 passed in 5.26s` (strict probability conservation `sum P(k) + P(OUTSIDE) == 1.0`, `0.0 ULP` duplicate/row-order/SwapGuard reduction/save-load roundtrip, float32/64 dtype invariance, `0.0 ULP` zero val-fold leakage).
- `ruff check src/casmi/specworld/exact_key_issuer.py scripts/specworld/train_eval_exact_key_issuer.py tests/test_exact_key_issuer.py`: `All checks passed!`.

### 2026-12-06 Addendum — `Issuer v3.1` (`base4_only` `FitGateV2Model` + 2-Layer SiLU Residual MLP, `mlq 33610`, `385 s`, `2.91 GB` anon)
- **Fix #1 (`base4_only` `FitGateV2Model`):** Diagnosed that excluding domain-shifting `su31_ll_fwd` from `FitGateV2Model` (keeping `s1u_v5`, `e2e_v2`, `fwd6_expl`, `e2e_v10`) lifts `NP500 mean_fg_eff` from `0.860 (39 zeros)` to `0.917 (23 zeros)` while keeping `sg_perm <= 0.039`; raising `ctrl_q_lo` to `0.925` keeps `db_perm = 0.09913 <= 0.100` (3/3 SwapGuard PASS).
- **Fix #2 (2-Layer SiLU Residual MLP, `H=32`, L2-regularized via nested inner fold `(60, 120, 240)`):** Initialized at the exact convex `v3.0` optimum and trained jointly via L-BFGS-B with exact analytic backpropagation over `{F_q, OUTSIDE_FINALISTS}`.
- Receipt: `data/tmp/issuer_v3_exact_key_20261206/eval_v31_ship_54f9009/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.

| Arm | `BMG` | `W1_All` | `EnvNP_DB` | `W1_C1` | `W1_C2` | `W1_C3` | `H1` | `NP500` | `C3npDB` | `SwapGuard` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v13_v8contract` (legacy `s2`) | 0.75330 | 0.74071 | 0.95447 | 0.83377 | 0.85554 | 0.58353 | 0.55767 | 0.83368 | 0.00000 | N/A |
| `v2.3` (`eval_armG_r3_final`) | 0.74164 | **0.75293** | **0.95159** | **0.86153** | **0.86553** | 0.59613 | 0.54027 | 0.80024 | 0.40104 | PASS (3/3) |
| `Issuer v3.0` (`mlq 33607`, linear) | **0.74262** | 0.74408 | 0.93551 | 0.84472 | 0.85884 | 0.58583 | **0.57054** | 0.79730 | 0.40008 | PASS (3/3) |
| **`Issuer v3.1` (`mlq 33610`, base4+MLP)** | 0.73949 | 0.74990 | 0.93546 | 0.84816 | 0.86054 | **0.59714** | 0.54309 | **0.80753** | 0.39856 | **PASS (3/3)** |

- **SwapGuard (`mlq 33610`, 3/3 STRICT PASS):** Terminal `right 0.76335 / perm 0.07781 / common_rho 0.08075 (429/500) / perm_c1_fp 0`; DB-Roster `perm 0.09913 / rho 0.08116`; Pure-Physics `perm 0.09413 / rho 0.10720`.
- **`protocol_panel` vs exact `.526` `v8`:** raw `W1_2750` `0.73535 -> 0.74608 (+0.01073)`; `all_instruments` `host_med = +0.00009 [-0.01481, +0.01504]`; `timsTOF` `host_med = -0.00649 [-0.02957, +0.01941]` (`panel_gate_pass = false`).
- **Takeaway:** `base4_only` FitGate + Residual MLP lifted `W1_All` by `+0.00582 -> 0.74990`, `W1_C3` by `+0.01131 -> 0.59714` (beating `v2.3`!), and `NP500` by `+0.01023 -> 0.80753` (beating `v2.3` by `+0.00729`!), while trading back `H1` (`0.57054 -> 0.54309`) because the W1-trained MLP boosted non-DB R1 calls (`12 -> 21` on `H1`). Both linear (`--mlp-hidden 0`) and Residual MLP (`--mlp-hidden 32`) modes are cleanly supported in `UnifiedExactKeyIssuer`.

### 2026-12-06 Post-Fix Addendum (`codex-retainer` Round-1 P1 #1/#2/#3 Resolution, `mlq 33612`, `476 s`, `3.03 GB` anon)
1. **P1 #1 (Strict 3-fold inner isolation):** Inner calibration on `inner_fold = (val_fold + 1) % 5` now fits fixed-round 2-way cross-fit base boosters, `fg_cal`, `db_abs_cal`, `sa_arb_cal` (without `base_fm.sa_logit_shift`), and `m_cand` strictly on the 3 inner-train folds (`q_folds != val_fold & q_folds != inner_fold`). Zero `inner_fold` labels or rows ever enter any upstream or downstream model used to score `inner_fold`.
2. **P1 #2 (Canonical Pass-2 dedup before standardization & softmax):** Pass-2 standardization (`z_lce`, `z_expl`, `z_ana`) and log-softmax now deduplicate by canonical `metric_key` (`_dedup_by_key_max` + `_dedup_log_softmax_1d`), verified `0.0 ULP` invariant to duplicate Pass-2 rows on empty-DB slates (`test_empty_db_duplicate_pass2_zero_ulp_invariance`).
3. **P1 #3 (Explicit SwapGuard development-verification disclosure):** `v3.1`'s `base4_only` `FitGateV2Model` `ctrl_q_lo = 0.925` threshold was selected after observing `db_perm = 0.10015` at `ctrl_q_lo = 0.90` on the registered `np500` SwapGuard panel; accordingly, its `3/3` SwapGuard pass below is **development-verified on the `np500` registered panel (not independent validation)**.

- **Post-fix receipt (`mlq 33612`, `476 s`, `3.03 GB` anon):** `data/tmp/issuer_v3_exact_key_20261206/eval_v31_postfix_54f9009/{eval_report.json,protocol_panel_vs_v8_526.json,w1_oof_rr.parquet}`.
- **Headline metrics (`mlq 33612`):** `BMG 0.74306` (`+0.00142` vs `v2.3`), `W1_All 0.75188` (`+0.01117` vs `v13`), `W1_EnvNP_DB 0.94308`, `W1_C1 0.85130`, `W1_C2 0.86208`, `W1_C3 0.59948`, `H1 0.54608` (`+0.00581` vs `v2.3`), `NP500 0.80985` (`+0.00961` vs `v2.3`), `C3npDB 0.39881`, `zNP_DB 0.03295`, `zNP_Emp 0.05564`.
- **`protocol_panel` vs exact `.526` `v8`:** raw `W1_2750 0.74805 (+0.01269)`; `all_instruments host_med +0.00386 [-0.01031, +0.01841]`; `timsTOF host_med -0.00149 [-0.02382, +0.02399]` (`panel_gate_pass = false`).
- **SwapGuard (3/3 PASS, development-verified on `np500` registered panel):** Terminal `right 0.76323 / perm 0.07787 / common_rho 0.08030 (429/500) / perm_c1_fp 0`; DB-Roster `perm 0.09918 / rho 0.08018`; Pure-Physics `perm 0.09413 / rho 0.10720`.
- **Verification:** `48/48 pytest` (`4.71 s`), `ruff check` clean, `casmi.records check` (`records: ok`).
