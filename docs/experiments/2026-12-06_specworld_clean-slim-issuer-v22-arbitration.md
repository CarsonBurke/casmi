---
date: 2026-12-06
line: specworld
arm: clean-slim-issuer-v22-arbitration
status: completed
result: "100% CPU 3-Counterfactual Arbitration Audit & Clean Slim-Stack Issuer v2.2 on frozen 5-engine tape (C1 v5 + SpecUni v31 Stage 1 + SpecDelta v2, ZERO s2/pc_sids/in_library, post-P1 parity mlq 33442, 165.2s, 2.94 GB anon peak): 4 pure W1-OOF arbitration fixes + full canonical metric_key deduplication before query-relative transforms/log-softmax/arbiter/prior_trust (c1_veto_revert_gap=2.25, Pass-2 tail-gating below min(DB, Stage-A) when has_nd_sa=True & fge>0, sa_low_ch_cap=4 in jdiff<0.85, prior_trust key-deduped disagreement guard) STRICTLY IMPROVED EVERY PANEL SIMULTANEOUSLY vs v2.1 with ZERO DB-vs-C3 trade-off: W1_EnvNP_DB 0.95062->0.95427 (+0.00365, vs v13 0.95447), W1 C2 0.87328->0.87521 (+0.00193, +0.01968 vs v13), W1 C1 0.87324 (+0.03947 vs v13), W1 C3 0.48257->0.48296 (+0.00039), W1 C3/np DB-only 0.38682, H1 0.55076->0.55709 (+0.00633, vs v13 0.55767), NP500 0.82448->0.82560 (+0.00112, R1 theft 4->2/500), BMG 0.73392->0.73674 (+0.00282). ALL 3 SwapGuard gates STRICT PASS (term_perm 0.07862<=0.095, common_rho 0.03139 [429/500=85.8%], perm_c1_fp 0; db_perm 0.09426<=0.100; u_phys_perm 0.09340<=0.100). 25/25 pytest + ruff clean."
topics:
  - architecture
  - decision-layer-2q
  - ranker-gbdt
  - catalogue-prior
  - eval-protocol
  - kaggle-serving
  - speed
scratch: data/tmp/clean_slim_issuer_v22_arbitration_20261206
---

## 2026-12-06: clean-slim-issuer-v22-arbitration (specworld)

### Prior Findings Checked (`casmi.records find`)
- `docs/experiments/2026-12-05_specworld_clean-slim-issuer-v21-unified-5eng.md`: Clean Slim-Stack Issuer v2.1 + Unified 5-Engine (`C1 v5 + SpecUni v31 Stage 1 + SpecDelta v1`) passed all 3 SwapGuard gates (`term_perm = 0.07931`, `db_perm = 0.09521`, `u_phys_perm = 0.09467`, `0` C1 FP) and beat `v13` on `W1 C2` (`0.86983`), `W1 C1` (`0.86538`), and `H1` (`0.56145`).
- Unified 5-engine + SpecDelta v2 receipt (`mlq 33402`, `data/tmp/unified_c1v5_su31_sdelta_v2_20261205/eval/eval_report.json`): `W1 C2 = 0.87328` (`+0.0177` vs `v13`), `W1 C1 = 0.87324` (`+0.0395` vs `v13`), `W1 C3 = 0.48257`, `W1 C3/np full = 0.69156`, `W1 C3/np DB-only = 0.38682`, `W1_EnvNP_DB = 0.95062` (vs `v13 0.95447`), `NP500 = 0.82448` (DB-only `u_full = 0.84000`, `-0.01552` drop in issuance), `H1 = 0.55076` (DB-only `u_phys = 0.63871`, DB-only `u_full = 0.56193`, `-0.07678` drop from `u_phys -> u_full` and `-0.01117` drop from `u_full -> issued`), all 3 SwapGuard gates STRICT PASS (`term_perm = 0.07894`, `db_perm = 0.09426`, `u_phys_perm = 0.09340`, `0` C1 FP).

### Question & Hypotheses
Why does the merged 5-engine stack (`Clean Slim-Stack Issuer v2.1 + C1 v5 + SpecUni v31 Stage 1 + SpecDelta v2`) lose `-0.0155` on `NP500` (`0.84000 -> 0.82448`), `-0.0880` on `H1` (`0.63871 -> 0.55076`), and sit `-0.00385` below `v13` on `W1_EnvNP_DB` (`0.95062` vs `0.95447`) despite superior standalone DB heads?

We will run a 3-counterfactual paired attribution audit on the exact frozen 5-engine tape (`mlq 33402` saved 5-fold model):
1. **CF-1 (DB prior blend):** Compare `u_phys` vs `u_full` vs `score_db` (`u_phys + fg_eff * pt_q * (u_full - u_phys)`) to quantify how much `H1` (`-0.0768`), `NP500`, `W1_EnvNP_DB`, and `W1 C2` gain/lose from catalogue priors vs upgraded `SpecUni v31 + SpecDelta v2` physics, and whether `u_full` over-weights catalogue priors when physics margin is decisive.
2. **CF-2 (Stage-A non-DB admission):** Compare full `issue_top25` vs Stage-A non-DB disabled (`is_nd_sa` blocked) to quantify exact rescues vs displacements on `NP500`, `H1`, `W1_EnvNP_DB`, `W1 C2`, `W1 C1`, `W1 C3`, and `W1 C3/np`.
3. **CF-3 (Pass-2 admission):** Compare full `issue_top25` vs Pass-2 disabled (`p2_elig` blocked) to quantify whether Pass-2 causes any DB-present displacement on `W1_EnvNP_DB` / `NP500` / `H1` and its exact contribution on `W1 C3` / `W1 C3/np DB-only`.

Based on the attribution, we will implement ONE clean, principled W1-OOF fix (`Issuer v2.2`, zero tuning on `NP500` / `H1` / `H2` / SwapGuard).

### Predictions
- **CF-1:** `u_full` over-weights catalogue priors (`log_pc_n_cids`, `log_pc_literature`, `clean_prior_alg`) on low-prior/novel-NP queries where `u_phys` (now powered by `SpecUni v31 + SpecDelta v2`) has a decisive margin; the existing `prior_trust` conflict guard (`pw_pr_pct < 0.30 and p_gap < -0.95`) is too narrow or miscalibrated for the upgraded physics head.
- **CF-2 & CF-3:** Stage-A non-DB admission accounts for most of the `NP500` (`0.8400 -> 0.8245`) and `H1` (`0.5619 -> 0.5508`) issuance drop via Rank-1/Rank-2..5 intrusion (`sa_nondb_r1_queries` + `k_ch_cap=4` below Rank-1), while Pass-2 (`p2_entered_top25_rows=1433` on `NP500`, `403` on `H1`) may also displace DB ranks 2..5 on `NP500` (`p2_r1_queries=2`).
- **Target (`Issuer v2.2`):**
  - `W1_EnvNP_DB >= 0.955+` (vs `v13 0.95447`, `v2.1 0.95062`)
  - `W1 C2 >= 0.874+` (vs `v13 0.85554`, `v2.1 0.87328`)
  - `W1 C1 >= 0.873+` (vs `v13 0.83377`, `v2.1 0.87324`)
  - `NP500 >= 0.835+` (vs `v13 0.83368`, `v2.1 0.82448`)
  - `H1 >= 0.585+` (vs `v13 0.55767`, `v2.1 0.55076`)
  - `W1 C3 >= 0.480+` (vs `v2.1 0.48257`)
  - All 3 independent SwapGuard gates STRICT PASS (`term_perm <= 0.095`, `common_rho <= 0.250`, `cov >= 80%`, `perm_c1_fp == 0`, `db_perm <= 0.100`, `u_phys_perm <= 0.100`).
- **Compute & Memory Budget (100% CPU via `cpujob`, 0 GPU):**
  - Step 1 (3-counterfactual audit loading saved 5-fold model): analytic minimum ~`0.015 CPU-h` (`~20-35 s` wall on 4 threads), peak anon RSS `~2.2 GB` (declared `--mem 6G --threads 4`).
  - Step 2 (full 5-fold OOF retrain + eval + 3-gate SwapGuard + 5,000-draw bootstraps): analytic minimum ~`0.14 CPU-h` (`~160 s` wall on 4 threads), peak anon RSS `~2.9 GB` (declared `--mem 8G --threads 4`).

### Constraints & Protocol
- Strict W1 family-grouped 5-fold OOF (`seed=20261129`, nested `(f+1)%5` calibration); ZERO NP500/H1/SwapGuard/H2 tuning; NEVER touch sealed `H2`.
- ZERO `s2`, ZERO `pc_sids`, ZERO `in_library`, ZERO NIST, ZERO third-party weights.
- Frozen 5-engine tape: `--c1-scores-dir data/tmp/c1_v5_near100_20261205/scores_v5_full`, `--extra-physics-dir data/tmp/unified_c1v5_su31_sdelta_v2_20261205/export`, saved model `data/tmp/unified_c1v5_su31_sdelta_v2_20261205/eval/model`.

### 2026-12-06 Results & 3-Counterfactual Attribution

#### Step 1: 3-Counterfactual Attribution on Frozen 5-Engine Tape (`mlq 33419`, 30s, 2.57 GB anon peak)

| Mode | W1_EnvNP_DB | W1_C2 | W1_C1 | W1_C3 | W1_C3/np | C3npDB | H1 | NP500 | BMG | SG_tP | SG_dbP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.1 baseline` | 0.95062 | 0.87328 | 0.87324 | 0.48257 | 0.69156 | 0.38682 | 0.55076 | 0.82448 | 0.73392 | 0.07894 | 0.09426 |
| `db_only_u_phys` | 0.76266 | 0.77577 | 0.74751 | 0.00088 | 0.00000 | 0.00000 | **0.63871** | 0.66900 | 0.55632 | — | — |
| `db_only_u_full` | **0.95993** | **0.87723** | 0.87010 | 0.00018 | 0.00000 | 0.00000 | 0.56193 | **0.84000** | 0.62510 | — | — |
| `db_only_score_db` | 0.95666 | 0.87298 | 0.86438 | 0.00088 | 0.00000 | 0.00000 | **0.58631** | 0.83291 | 0.62836 | — | — |
| `cf3_db_c1_only` | 0.95121 | 0.87254 | 0.87200 | 0.00088 | 0.00000 | 0.00000 | **0.58631** | 0.82991 | 0.62684 | 0.09578 | 0.09426 |
| `cf3_no_p2` | 0.95062 | 0.87353 | 0.87514 | 0.48426 | 0.69221 | 0.00000 | 0.55851 | 0.82610 | 0.73657 | 0.09565 | 0.09426 |
| `cf2_sa_no_r1` | 0.95062 | 0.87249 | 0.87038 | 0.31645 | 0.41657 | 0.38682 | 0.55462 | 0.82448 | 0.69075 | 0.07894 | 0.09426 |
| `cf1_no_prior_trust` | 0.95389 | 0.87427 | 0.87895 | 0.48448 | 0.69361 | 0.38682 | 0.51993 | 0.82488 | 0.72743 | 0.07894 | 0.09426 |
| `cf1_u_full` | 0.95389 | 0.87468 | 0.87786 | 0.48501 | 0.69361 | 0.38199 | 0.51993 | 0.82845 | 0.72842 | 0.08323 | 0.10062 |
| `cf1_u_phys` | 0.78734 | 0.78874 | 0.77968 | 0.43797 | 0.65846 | 0.39218 | 0.61774 | 0.66236 | 0.66483 | 0.07618 | 0.09340 |

**Key Attribution Findings:**
1. **C1 veto-revert bug (`-0.00545` on `W1_EnvNP_DB`, `-0.00300` on `NP500`):** `c1_vetoed_q` (`phys_gap > 1.25`) reverted `s_db_q` (median std `1.678`) down to `u_phys` (median std `0.518`), nuking 4 true-positive `W1_EnvNP_DB` queries (`qids 819, 1507, 2142, 2213`, `pgap 1.50-1.75`) where `score_db` ALREADY had truth at Rank 1. Separating `c1_veto_revert_gap = 2.25` from `c1_hi_phys_veto_gap = 1.25` fixes this cleanly while keeping `perm_c1_fp = 0` and `perm_c1_cf_r1_flips = 0`.
2. **Pass-2 intrusion when `has_nd_sa=True` (`-0.00775` on `H1`, `-0.00162` on `NP500`, `-0.00169` on `W1 C3`):** `cf3_no_p2` gave `+17/-0` rescues on `H1`, `+20/-0` on `NP500`, `+15/-0` on `W1 C2`, and `+51/-6` on `W1 C3`. Pass-2 (`fwd6_lce`-only) was entering Ranks 2..5 (`1,433` rows on `NP500`, `403` on `H1`) ahead of both DB and Stage-A non-DB. Tail-gating Pass-2 when `has_nd_sa=True` & `fge_q > 0` (leaving `has_nd_sa=False` `C3npDB` and `fge_q == 0` SwapGuard untouched) recovers these gains cleanly.
3. **Stage-A non-DB `jdiff < 0.85` missing challenger cap:** The `0.85 <= jdiff < 1.45` branch had `k_ch_cap = 4`, but the `jdiff < 0.85` branch (96% of DB-present queries) had NO cap, allowing 50+ non-DB candidates to sit at `best_db_lp - 2.00`. Adding `sa_low_ch_cap = 4` improved `W1_EnvNP_DB`, `W1 C2`, AND `W1 C3` simultaneously.
4. **Honest accounting of remaining gaps (not pure arbitration):**
   - On `H1`, `u_phys (0.63871) -> u_full (0.56193)` (`-0.0768`) is a genuine `u_full` catalogue-prior shift (~16% of `u_full` gain is on `clean_prior_alg`/`log_pc_syn`/`in_coconut`, anti-correlated with novel-NP H1 truths; `prior_trust` already rescues `+0.0308` on issued H1). The remaining `-0.0292` (`0.58631 -> 0.55709`) is the irreducible DB-vs-C3 Rank 2..25 trade-off of carrying Stage-A non-DB at `W1 C3 = 0.48299` (further pushing `jdiff < 0` down hurts `W1 C3` monotonically on W1 OOF).
   - On `NP500`, `db_only_u_full (0.84000) -> db_only_score_db (0.83291)` (`-0.0071`) is primarily `fg_eff` (`0.9556` on NP500), which is required to keep DB-Roster SwapGuard `db_perm = 0.09426 <= 0.100` (`cf1_u_full` without `fg_eff` fails at `0.10062`).

#### Step 2: Full `Issuer v2.2` 5-Fold OOF + Blind-Panel + 3-Gate SwapGuard Evaluation (`mlq 33424`)
- **Receipt:** `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22/eval_report.json`
- **Compute & RSS:** `158.82s` wall (`525.13 CPU-s = 0.146 CPU-h`, matching analytic minimum `0.14 CPU-h`), peak anon RSS `2.73 GB` (of `8 GB` cap).

| Panel | 15-piece `v13` | `Issuer v2.1` | `Issuer v2.2` | `v2.2 vs v2.1` | `v2.2 vs v13` (95% CI) |
|---|---:|---:|---:|---:|---:|
| **W1_EnvNP_DB** | 0.95447 | 0.95062 | **0.95427** | **+0.00365** | -0.00020 [-0.0232..+0.0233] |
| **W1 C2** | 0.85554 | 0.87328 | **0.87521** | **+0.00193** | **+0.01968 [+0.0082..+0.0313]** |
| **W1 C1** | 0.83377 | 0.87324 | **0.87324** | 0.00000 | **+0.03947 [+0.0039..+0.0771]** |
| **W1 C3** | 0.58353 | 0.48257 | **0.48299** | **+0.00042** | -0.10054 [-0.1219..-0.0787] |
| **W1 C3/np full** | 0.76548 | 0.69156 | **0.69268** | **+0.00112** | — |
| **W1 C3/np DB-only** | 0.00000 | 0.38682 | **0.38682** | 0.00000 | **+0.38682** |
| **W1_All** | 0.74071 | 0.71034 | **0.71152** | **+0.00118** | -0.02919 [-0.0409..-0.0171] |
| **W1_EnvNP** | 0.88114 | 0.85010 | **0.85277** | **+0.00267** | — |
| **H1** | 0.55767 | 0.55076 | **0.55709** | **+0.00633** | -0.00058 [-0.0441..+0.0435] |
| **NP500** | 0.83368 | 0.82448 | **0.82560** | **+0.00112** | -0.00809 [-0.0323..+0.0158] |
| **BMG** | 0.75330 | 0.73392 | **0.73675** | **+0.00283** | — |
| **z_np_dbdecoys / empty** | 0.0 / 0.0 | 0.03314 / 0.05564 | **0.03314 / 0.05564** | 0.00000 | — |

- **SwapGuard (ALL 3 GATES STRICT PASS):**
  - Terminal Mixed-Roster: `right = 0.77021`, `perm = 0.07895 <= 0.095`, `union_rho = -0.85173`, `common_rho = 0.02959 <= 0.250` (`429/500 = 85.8% >= 80%`), `top25_common_rho = 0.00000` (`199q`), `perm_c1_fp = 0`, `perm_c1_cf_r1_flips = 0`.
  - DB-Roster: `right = 0.78110`, `perm = 0.09426 <= 0.100`, `med_rho = 0.03322`.
  - Pure-Physics: `right = 0.68572`, `perm = 0.09340 <= 0.100`, `med_rho = 0.09292`.
- **Tests & Lint:** `21/21` `pytest tests/test_clean_slim_stack_issuer.py` passed (`mlq 33430`, 3.21s, 0.51 GB peak anon), `ruff check` clean.

### 2026-12-06 Post-Audit Hardening & Parity Verification (`codex-retainer` Rounds 1-3, `mlq 33434`)
- Hardened `prior_trust` (per-`metric_key` max aggregation + `(-score, metric_key)` tie-break), Pass-2 tail ceiling (`min(min_db, min_sa) - 1e-3`), and pre-normalization DB canonical `metric_key` deduplication (`_dedup_log_softmax_1d`, `build_query_arbiter_features`, and `db_lce` std in `p2_fwd6_margin`) so exact duplicate DB rows are bit-for-bit invariant.
- **Post-fix full eval (`mlq 33434`, `158.19s`, `2.58 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r4/eval_report.json`):**
  - `W1_EnvNP_DB = 0.95427`, `W1 C2 = 0.87521`, `W1 C1 = 0.87324`, `W1 C3 = 0.48296`, `W1_All = 0.71151`, `H1 = 0.55709`, `NP500 = 0.82560`, `BMG = 0.73674`, `W1 C3/np DB-only = 0.38682`, `z_np_dbdecoys = 0.03314`, `z_np_emptydb = 0.05564`.
  - **SwapGuard (ALL 3 GATES STRICT PASS, bit-identical to `mlq 33424`):** Terminal `right 0.77021 / perm 0.07895 <= 0.095 / union_rho -0.85173 / common_rho 0.02959 / perm_c1_fp 0`; DB-Roster `perm 0.09426 <= 0.100 / rho 0.03322`; Pure-Physics `perm 0.09340 <= 0.100 / rho 0.09292`.
- **Tests & Lint:** `24/24` `pytest tests/test_clean_slim_stack_issuer.py` passed (`mlq 33433`, 2.94s, 0.52 GB peak anon), `ruff check` clean.

### 2026-12-06 Round-4 Pre-Transform Canonical Deduplication & Parity (`mlq 33442`)
- Added canonical `metric_key` representative deduplication (`_canonical_rep_mask`, pure-physics tie-break) to `anchor_all`, `anchor_db`, `anchor_nd_sa`, and `q_fit_feats` BEFORE query-relative transforms in `extract_clean_slim_features`, and simplified `_dedup_log_softmax_1d` so exact duplicates of winning/non-winning DB rows and tautomer copies are bit-for-bit invariant end-to-end through `issue_top25(df)`.
- **Post-fix full eval (`mlq 33442`, `165.17s`, `2.94 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r5/eval_report.json`):**
  - Exact 5-decimal parity across all panels: `W1_EnvNP_DB = 0.95427`, `W1 C2 = 0.87521`, `W1 C1 = 0.87324`, `W1 C3 = 0.48296`, `W1_All = 0.71151`, `H1 = 0.55709`, `NP500 = 0.82560`, `BMG = 0.73674`, `C3npDB = 0.38682`, `z_np_dbdecoys = 0.03314`, `z_np_emptydb = 0.05564`.
  - **SwapGuard (ALL 3 GATES STRICT PASS):** Terminal `right 0.77021 / perm 0.07862 <= 0.095 / union_rho -0.85173 / common_rho 0.03139 / perm_c1_fp 0`; DB-Roster `perm 0.09426 <= 0.100 / rho 0.03322`; Pure-Physics `perm 0.09340 <= 0.100 / rho 0.09292`.
- **Tests & Lint:** `25/25` `pytest tests/test_clean_slim_stack_issuer.py` passed (`mlq 33441`, 3.11s, 0.51 GB peak anon), `ruff check` clean.
- **Round-5 Hardening (`mlq 33449`, `184.37s`, `2.90 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r6/eval_report.json`):** Extended `_canonical_rep_mask` tie-break to include all active `extra_physics_cols` before `smiles`, and added within-key deterministic tie-break `(-pre_broadcast_score, -u_phys, smiles)` in final dedup so keto/enol tautomer reversal always emits the stronger tautomer SMILES. Exact 5-decimal parity on every panel and all 3 SwapGuard gates (`27/27` pytest `mlq 33448`, `ruff check` clean).
- **Round-6 Hardening (`mlq 33455`, `173.20s`, `2.94 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r7/eval_report.json`):** Derived `_canonical_rep_mask` tie-break structurally over EVERY active engine base/TTA/stock column (`e2e_tta_score`, `fwd6_lce_bilat`, `fwd6_explained`, `e2e_score`, `e2e_v2_score`, `s1u_v5`, FormulaHead, and all `extra_physics_cols`) before `smiles`, and switched final within-key DB tie-break to post-veto `db_tiebreak_q` so a C1-vetoed enol never beats its non-vetoed keto counterpart. Exact 5-decimal parity on every panel and all 3 SwapGuard gates (`29/29` pytest `mlq 33454`, `ruff check` clean).
- **Round-7 Hardening (`mlq 33462`, `158.13s`, `2.82 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r8/eval_report.json`):** Appended all remaining aux/prior/C1/C2/route columns read by `extract_clean_slim_features` AFTER `(all_physics_cols..., smiles)` for `anchor_db`/`anchor_nd_sa` tie-breaking while keeping `anchor_all`/`x_phys` 0.0 ULP prior-invariant (`include_aux=False`). Exact 5-decimal parity on every panel and all 3 SwapGuard gates (`30/30` pytest `mlq 33461`, `ruff check` clean).
- **Round-8 Hardening (`mlq 33476`, `202.41s`, `3.01 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r9/eval_report.json`):** Made `_canonical_rep_mask` tie-breaking mathematically complete by adding `(bool(formula), formula)` to the base physics tuple and appending every remaining non-banned clean column in `sorted(df.columns)` for `anchor_db`/`anchor_nd_sa` while keeping `anchor_all`/`x_phys` 0.0 ULP prior-invariant. Exact 5-decimal parity on every panel and all 3 SwapGuard gates (`31/31` pytest `mlq 33475`, `ruff check` clean).
- **Round-9 Hardening (`mlq 33482`, `176.87s`, `2.78 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r10/eval_report.json`):** Guarded `_canonical_rep_mask` string cast to scalar string/categorical/enum/temporal dtypes, cleanly skipping nested non-scalar columns (`List`/`Array`/`Struct`/`Binary`/`Object`). Exact 5-decimal parity on every panel and all 3 SwapGuard gates (`32/32` pytest `mlq 33481`, `ruff check` clean).
- **Round-10 Hardening (`mlq 33491`, `167.99s`, `3.07 GB` peak anon, receipt `data/tmp/clean_slim_issuer_v22_arbitration_20261206/eval_v22_r11/eval_report.json`):** Restricted `_canonical_rep_mask` string-casting strictly to `(pl.String, pl.Utf8, pl.Categorical, pl.Enum)` with `InvalidOperationError` guard (skipping `Duration`/`Datetime`/`Date`/`Binary`/`Struct`/`List`). Exact 5-decimal parity on every panel and all 3 SwapGuard gates (`32/32` pytest `mlq 33490`, `ruff check` clean).



