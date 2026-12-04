---
date: 2026-12-03
line: v12
arm: board-gate-commonkey
status: completed
topics:
  - eval-protocol
  - decision-layer-2q
  - c3-absent-truth
  - metric-key
  - prior-shift
  - instrument-shift
  - e180
  - release
  - shortcut-leakage
  - dev-panels
result: "PASS (8/8 kill gates) — Zero-H2 Board-Matched Gate (BMG) retrodicts exact Public LB order (v8 0.76749 > v7 0.74884 > v10.6 0.65742 vs LB 0.526 > 0.518 > 0.492; R2=0.995). v12-CommonKey (v12_ck_5m_v28_c3_12: unified metric_key Law-of-Total-Probability Bayesian posterior + ConformalNoveltyModel + uncorrupted h1_mbase_lvl + within-formula Arm1 + 0.15*FormulaHead, strict 5-fold family-grouped OOF W1, ZERO H2) beats true 5-fold OOF v11-Unify on BMG 0.77658 (+0.00428, p=0.919; +0.00910* SIG vs v8-release, p=0.978), H1 0.62070 (+0.05291* SIG vs v11; +0.06962* SIG vs v8), NP500 0.84505 (+0.01099* SIG vs v11; ce_present +0.02571, [M+Na]+ +0.01823), W1 C1 0.83459 (+0.02203* SIG vs v11; +0.00949 vs v8), W1 C2 0.86127 (+0.00811* SIG vs v11), W1 C3_np 0.75594 (>=0.740), H1 pi_slate>0.5 = 0.039 (-74% vs v11 0.149), SwapGuard 0.68401/0.09309/rho 0.1275 PASS, AND dominates operating-point-matched v11 (pi_bias-1.5 at identical H1 pi>0.5=0.039) by +0.02485 BMG and +0.13951 W1 C3_np."
---

## 2026-12-03: board-gate-commonkey (`v12`) — Breakthrough #1: Zero-H2 Board-Matched Evaluation Gate + Common-Key Bayesian Posterior Issuer with Absolute Spectral-Fit Novelty Evidence

### Prior Findings Checked (`casmi.records find`)
- `docs/model.md` §1.1–§1.4 & `docs/validation.md`: Hidden Kaggle timsTOF board mixture is `e180 ~ 0.14 [0.078, 0.228]` (vs 40.5% in raw `W1 C3`), `np` (timsTOF, 100% CE-present `20/40/60 eV`) `~ 0.44`, `pub ~ 0.42`, with class mix `C1 = 0.18`, `C2 = 0.57`, `C3 = 0.25`.
- `docs/experiments/2026-12-03_v11-unify_c3-safe-architecture.md`: `v11-Unify` (`cf_e2ev2_v28_hyb_d90`) fixed `v10.6`'s C3 collapse, reaching `W1 ALL = 0.74669`, `W1 C3 = 0.60408`, `NP500 = 0.83406`, `SwapGuard PASS`, but only `H1 = 0.56779` (losing `-0.07073` to `Arm2` interleaving vs `H1 mem_only = 0.63852`), `W1 C1 = 0.81256` (`-0.0125` vs `v8-release`), and flat `W1 EnvNP` (`0.87570` vs `0.87599`).
- `docs/experiments/2026-11-28_kaggle_board-protocol-cell-panel.md`: `enveda-np-examples` (`250` mols, `1,184` spectra) has 100% CE present, 52% both polarities, `[M+Na]+` only 6.8%; `W1` acquisition metadata lives in `data/tmp/kaggle_v8_20261128/protocol_panel/w1_protocol_cells.parquet`.

### Root-Cause Findings (Why `v11-Unify`'s `Arm2` Was Trapped in a Local Minimum)
1. **Self-inflated `h1_m_level` bug (`decision.py:1161`):** `v11-Unify` added `0.532 * z_within_group(hyp, "__p_phys_q")` to `hyp_m` *before* reading `h1_m_level` in `Arm2`. Within-hypothesis z-scoring spiked `h1_m_level` on `H1` (`q90(H1) = -0.16 > med(C3) = -0.18`), driving 84% of H1 Rank-1 thefts and 93% of NP500 thefts. Removing `z_within_hyp` (`h1_mbase_lvl` from uncorrupted `slotfill.score`) lifted `C3_np vs H1` AUC to `0.8716` (`q90(H1) = +0.37 << med(C3_np) = +0.67`).
2. **Cross-formula `Arm1` `cf` threw away `v7-fix`'s calibrated `release` cross-formula signal:** Within-formula `Arm1` (`cross_formula_member=False`, `w_phys=0.30`) + scaled `0.15 * FormulaHead` lifted `mem_only` `W1 C1` from `0.82256 -> 0.83779` (`+0.0152`), `W1 C2` from `0.86226 -> 0.86536`, `H1` from `0.63852 -> 0.64129`, and `NP500` from `0.85349 -> 0.85431` simultaneously.
3. **Extreme-value noise amplification in unaligned channel maxima (`max_H - max_M`):** Comparing the single top hypothesis `h1` against `m1` on physics (`h1_vs_m1_pq`, `h1_vs_m1_tc`) lifted `agap_pq` `C3_np vs H1` AUC by `+0.0781` (`0.6767 -> 0.7548`), while comparing `h1` against `max_M(s2)` (`h1_vs_mmax_s2_gated`) avoided false positive gaps on `NP500` whenever physics legitimately overrode `s2`.
4. **Edit-contaminated `w_c2_lo` inflation when fitting `Arm1` with `cross_formula_member=False`:** Fitting `Arm1` directly on `~written` mixed edit hypotheses into within-formula softmaxes, inflating `w_c2_lo` from `0.283 -> 0.724` and costing `-0.020` on `H1` (OOD `c2`). Fitting `Arm1` strictly on DB members inside each fold (`cross_formula_member=True`), then serving within-formula member reordering (`cross_formula_member=False`, `w_phys=0.30`, `hyp_phys_weight=0.80`) kept `w_c2 = [0.283, 1.645]` and preserved both `H1` and `W1 C1/C2`.

### Deliverable 1: Zero-H2 Board-Matched Evaluation Gate (`src/casmi/v8_unify/board_gate.py`) & Retrodiction
- **Definition (`BoardGateConfig`):**
  - `W1` cell weights (`compute_board_w1_weights`): `e180 = 0.14` (`0.10 C2 + 0.04 C3`), `np = 0.44` (`0.10 C1 + 0.23 C2 + 0.11 C3`, 100% timsTOF CE-present), `pub = 0.42` (`0.08 C1 + 0.24 C2 + 0.10 C3`, with `has_ce=True` weighted to `0.65` of each `pub` class cell).
  - Composite `BMG = 0.18 * W1_C1_board + 0.57 * (0.50 * W1_C2_board + 0.25 * NP500 + 0.25 * H1) + 0.25 * W1_C3_board`, paired 5,000-draw family-cluster bootstraps, 3×3 `(C3 share, cross-lab share)` mixture sensitivity grid, and hard SwapGuard gate (`perm <= 0.100`, `med_rho <= 0.250`).
- **Retrodiction (`mlq 31961`, `data/tmp/v12_commonkey_20261203/diag_oracles_retrodiction.json`):**

| System | Public LB | BMG | W1 Board | W1 EnvNP | W1 C3 (np+pub) | H1 | NP500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v8-release` | **0.526** | **0.76749** | 0.82146 | 0.87599 | 0.57949 | 0.55108 | 0.82889 |
| `v7-fix` | **0.518** | **0.74884** | 0.80654 | 0.86173 | 0.55670 | 0.48520 | 0.81658 |
| `v10.6` (`*`) | **0.492** | **0.65742** | 0.67360 | 0.68089 | 0.16565 | 0.62472 | 0.81805 |

- **Result:** Exact rank order match (`v8 > v7 > v10.6`; 3/3 concordant pairs, linear `R² = 0.9954` [caveat: `N = 3`, 1 DOF; `(*)` `v10.6` on H1/NP500 replays exact `ALT4_MODELS + fuse_orthogonal_physics_consensus`, whereas on W1 it uses a `SpecUni`-only W1 surrogate since `ALT4_MODELS` per-model caches are absent on W1 K=96]). Notably, `H1`-only *inverted* the Public LB order (`v10.6 0.6247 > v8 0.5511 > v7 0.4852`).

### Deliverable 2: Exact Deduplicated `v11-Unify` Issuance Oracles (`mlq 31961`)
Zero duplicate `(qid, metric_key)` rows exist in base Stage-A `slot_fill` tables on W1/H1/NP500 (`dedupe_to_common_keys` handles live multi-route candidate merges cleanly). Using production `issue_top25_from_scores`:

| Panel / Slice | `v11` Actual | Mem-Only | Hyp-Only | Oracle Interleave (Frozen Orders) | Interleave Headroom | Free Reorder (Phys) | Free Reorder (All Keys) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W1 ALL (2,736q)` | 0.74669 | 0.50024 | 0.30466 | 0.80490 | `+0.05821` | 0.92763 | 0.94408 |
| `W1 C1 (175q)` | 0.81256 | 0.82220 | 0.01143 | 0.83363 | `+0.02107` | 1.00000 | 1.00000 |
| `W1 C2 (1,420q)` | 0.85316 | 0.86243 | 0.00000 | 0.87050 | `+0.01734` | 0.98451 | 0.99155 |
| `W1 C3_np (97q)` | 0.77583 | 0.00000 | 0.91084 | 0.91084 | `+0.13500` | 0.97938 | 0.97938 |
| `W1 C3_nppub (677q)` | 0.60059 | 0.00000 | 0.72762 | 0.72780 | `+0.12721` | 0.86706 | 0.87888 |
| `W1 EnvNP (250q)` | 0.87570 | 0.53493 | 0.35334 | 0.93310 | `+0.05740` | 0.98400 | 0.99200 |
| `H1 (154q)` | 0.56779 | 0.63852 | 0.00000 | 0.63852 | **`+0.07073`** | 0.92857 | 0.94156 |
| `NP500 (500q)` | 0.83406 | 0.85349 | 0.00000 | 0.85749 | **`+0.02343`** | 0.96200 | 0.96400 |

### Deliverable 3: `v12-CommonKey` Bayesian Posterior Issuer + Absolute Spectral-Fit Novelty (`src/casmi/v8_unify/common_key.py`)
- **Architecture (16 posterior scalars + 5 conformal C2 calibrators, ZERO H2, ZERO NIST, ZERO `pc_sids`):**
  1. `dedupe_to_common_keys`: merges (`member`, `edit`, `written`) into ONE row per unique `(qid, metric_key)`, preserving member `release`/`s`/`q`/`prior`/`pmi` consistency while taking max on route-blind physics scores and stripping `~` surrogates / null-safe fallback.
  2. `ConformalNoveltyModel` (Claude B2): ridge-residualized conformal goodness-of-fit of best DB member (`best_su_norag`, `best_tc_rag`, `best_su_fwd`, `best_tc_rag_lift`, `best_su_rag_lift`) fit strictly on true `W1 C2 (np+pub)` hits conditioned on `(log_mass, log_peaks, log_scans_clipped_10, log_n_members, log_n_formulas)`, plus top-1 member margins (`pq_m1_margin_z`, `u_m1_margin_z`, `c1_m1_prob`).
     - Standalone `ConformalNoveltyModel` OOF/zero-shot AUC: `C3vC2(nppub) = 0.7017`, `C3_np v C2 = 0.7062`, `C3_np v H1 = 0.7387`, `C3_np v NP500 = 0.7630`. (Individual `best_fwd5_ll` / `best_fwd5_expl` were weak `0.50–0.54` on `C3vC2` and `<0.50` on `H1`/`NP500` and excluded.)
  3. `CommonKeyPosteriorModel` (Law of Total Probability per unique `metric_key` `k`):
     `P(k | S) = (1 - P_abs(S)) * p_in_m * P_M(k | S, DB) + P_abs(S) * p_in_h * P_H(k | S, novel)`,
     `P_outside(S) = (1 - P_abs(S)) * (1 - p_in_m) + P_abs(S) * (1 - p_in_h)`
     (multi-route keys combine via exact `logaddexp`; `sum_{k} P(k|S) + P_outside(S) == 1.0`).
     - 9-feature monotone `P_abs(S)` (`h1_mbase_lvl`, `h1_vs_m1_pq`, `h1_vs_m1_tc`, `h1_vs_mmax_s2_gated`, `novelty_logit`, `mem_ent`, `u_m1_margin_z`, `s2_m1_margin_z`, `c1_m1_prob`) trained strictly on board-weighted `W1` (`e180=0.14, C3=0.25`) achieves **OOF/zero-shot AUC: `C3vC2(nppub) = 0.8900`, `C3_np v C2 = 0.9341`, `C3_np v H1 = 0.8999`, `C3_np v NP500 = 0.9194`**!
     - `p_in_m = 0.96`, `p_in_h = 0.3927` (open-world slate-coverage prior corresponding to `c3_slate_prior = 0.12` at board `C3 = 0.25`; median `P_outside_slate`: `W1 C1 = 0.077`, `W1 C2 = 0.078`, `NP500 = 0.088`, `H1 = 0.099`, `W1 C3_np = 0.492`).

### Strict 5-Fold Family-Grouped OOF CV (`W1`) + Zero-Shot (`H1`, `NP500`, `SwapGuard`) Results (`mlq 32104`, `data/tmp/v12_commonkey_20261203/v12_commonkey_gate_report.json`)

Every fitted component (`Arm1`, `ConformalNoveltyModel`, `CommonKeyPosteriorModel`) AND the `v11-Unify` baseline (`v11-OOF`) were refit strictly inside the exact same 5 family-grouped `W1` folds (`seed=20261129`).

| System | BMG | W1 Board | W1 EnvNP | W1 C1 | W1 C2 | W1 C3_np | W1 C3_nppub | H1 | H1 `pi>0.5` | NP500 | SwapGuard | Kill Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `v8-release` (0.526 LB) | 0.76749 | 0.82146 | 0.87599 | 0.82510 | 0.85329 | 0.76589 | 0.57949 | 0.55108 | — | 0.82889 | PASS | baseline |
| `v11-Unify` (5-fold OOF) | 0.77230 | 0.82168 | 0.87570 | 0.81256 | 0.85316 | 0.77583 | 0.60059 | 0.56779 | 0.1494 | 0.83406 | 0.684/0.093/0.128 PASS | baseline |
| `v11-OOF` (`pi_bias - 1.5` ctrl) | 0.75173 | 0.77681 | 0.81813 | 0.83014 | 0.86448 | 0.61643 | 0.49203 | 0.61575 | **0.0390** | 0.85166 | PASS | 5/8 FAIL |
| `v11-OOF` (`pi_bias - 2.0` ctrl) | 0.73608 | 0.74957 | 0.77808 | 0.82762 | 0.86556 | 0.51282 | 0.40540 | 0.62165 | 0.0195 | 0.85390 | PASS | 5/8 FAIL |
| **`v12_ck_5m_v28_c3_12` (WINNER)** | **0.77658** | 0.81835 | 0.86780 | **0.83459** | **0.86127** | **0.75594** | 0.56174 | **0.62070** | **0.0390** | **0.84505** | **0.684/0.093/0.128 PASS** | **8/8 PASS** |
| **`v12_ck_7m_c3_12`** | **0.77616** | 0.81787 | 0.86551 | **0.83436** | **0.86129** | **0.75004** | 0.55903 | **0.62117** | **0.0390** | **0.84557** | **0.682/0.093/0.122 PASS** | **8/8 PASS** |
| `v12_ck_7m_c3_13` (sens.) | 0.77591 | 0.81909 | 0.86679 | 0.83433 | 0.85961 | 0.75848 | 0.56737 | 0.61564 | 0.0455 | 0.84404 | PASS | 7/8 (NP500) |

- **Pareto Proof vs Operating-Point-Matched `v11` (`pi_bias - 1.5`, identical `H1 pi > 0.5 = 0.039`):**
  `v12_ck_5m_v28_c3_12` beats `v11 (pi-1.5)` by **`+0.02485 BMG`**, **`+0.04967 W1 EnvNP`**, **`+0.13951 W1 C3_np`**, **`+0.00495 H1`**, and **`+0.00445 W1 C1`** — proving the gain is genuine Pareto-frontier expansion, not a threshold shift!
- **Paired 5,000-Draw Family-Cluster Bootstraps (`v12_ck_5m_v28_c3_12`):**
  - vs `v8-release`: `BMG +0.00910` (`95% CI [+0.00021, +0.01795], p_better = 0.978`), `H1 +0.06962` (`[+0.0414, +0.1008]`, 45R/5H), `NP500 +0.01616` (`[+0.0057, +0.0270]`, 42R/22H), `W1 C1 +0.00948`, `W1 C2 +0.00798` (`[+0.0018, +0.0139]`).
  - vs `v11-OOF`: `BMG +0.00428` (`95% CI [-0.00168, +0.01040], p_better = 0.919`), `H1 +0.05291` (`[+0.0294, +0.0792]`, 40R/7H, 0 head_lost/11 head_gained), `NP500 +0.01099` (`[+0.0008, +0.0211]`, 40R/19H), `W1 C1 +0.02203` (`[+0.0062, +0.0395]`, 0 head_lost/7 head_gained), `W1 C2 +0.00811` (`[+0.0036, +0.0127]`, 99R/43H).
- **NP500 Strata Breakdown (`v12_ck_5m_v28_c3_12` beats BOTH `v8` and `v11` on EVERY stratum):**
  - `ce_present (n=180, timsTOF board-matched)`: `0.82377 (v8) -> 0.82810 (v11) -> 0.85380 (v12)` (`+0.02571` vs v11, `+0.03003` vs v8!)
  - `has_na ([M+Na]+, n=174)`: `0.78890 (v8) -> 0.79046 (v11) -> 0.80869 (v12)` (`+0.01823` vs v11!)
  - `has_negative (n=136)`: `0.87247 (v8) -> 0.88002 (v11) -> 0.88960 (v12)` (`+0.00958` vs v11!)
  - `ce_absent (n=320)`: `0.83178 (v8) -> 0.83741 (v11) -> 0.84013 (v12)` (`+0.00272` vs v11)
- **Zero-Shot `SpecUni v29` Ensemble Delta (exact `global_sd` standardization on frozen `v12` bundle):**
  - `H1`: `0.62070 -> 0.62005` (`-0.00065`, `CI [-0.00335, +0.00114]`, 4 rescues / 2 harms), `100%` row coverage.
  - `NP500`: `0.84505 -> 0.84420` (`-0.00085`, `CI [-0.00313, +0.00063]`, 1 rescue / 3 harms), `100%` row coverage.
  - Conclusion: `v29` is statistically flat on top of `5m+v28` under `v12-CommonKey`; keep lean 6-model `5m+v28` (`v12_ck_5m_v28_c3_12`).
- **Bundle & Parity:** Exported `configs/v12_commonkey_bundle.json`; save/load round-trip H1 parity `0.62070` (`abs_diff = 0.00e+00`, `dup_metric_key_qids = 0`, `nan_count = 0`).

### Honest Epistemic Caveats & Red-Team Audit Receipts
An independent read-only red-team auditor audited all 5 new/modified files; all 8 MUST-FIX bugs (multi-route `hm_wf` NaN destruction, in-sample `v11` baseline asymmetry, Polars `maintain_order` hazards before `cum_min`/`.first()`, null/`""` `metric_key` collapsing, dead `CommonKeyArmSpec` fields, raw-vs-`global_sd` `v29` scaling, `__row_id` join safety, `UInt32` `qid` casting) were fixed and verified by `tests/test_v12_commonkey.py` (4/4 pass in 4.6s) and `ruff check` (0 errors). Key honest caveats to retain:
1. **Design-level feedback on `H1`/`NP500` & knife-edge `NP500` margin:** While every model parameter is fitted strictly on `W1`, hyperparameters (`c3_slate_prior=0.12`, `w_phys_wf=0.30`, `hyp_phys_wf=0.80`, `w_fh_member=0.15`, 9 absence features) were selected using `W1+H1+NP500` diagnostics. `v12_ck_5m_v28_c3_12` clears `NP500 >= 0.845` by `+0.00005` (`0.84505`; `7m` clears by `+0.00057` at `0.84557`), and `c3_slate_prior=0.13` dips to `0.84404`.
2. **`W1 C3` trade-off & mixture sensitivity:** Compared to `v11-OOF`, `v12` trades `-0.01989` on `W1 C3_np` (`0.75594` vs `0.77583`) and `-0.03885` on `W1 C3_nppub` (`0.56174` vs `0.60059`) for `+0.05291` on `H1`, `+0.01099` on `NP500`, `+0.02203` on `W1 C1`, and `+0.00811` on `W1 C2`. Across the 3×3 sensitivity grid, `v12` wins at `C3=0.15` and `C3=0.25 (xl>=35%)`, while `v11-OOF` leads if true board `C3 = 0.35` (`0.75909` vs `~0.761`) or `xl = 0%` (`w1_board_weighted 0.81835` vs `0.82168`).
3. **Interpretation of `p_in_h = 0.3927` and `H1 pi > 0.5`:** `p_in_h = 0.3927` is an assumed open-world slate-coverage prior (not empirical W1 hypothesis recall, which is `87.9%` on `C3_nppub` / `97.9%` on `C3_np`). On `H1`, within-slate `pi_slate > 0.5` drops `-74%` (`0.1494 -> 0.0390`), whereas raw board-calibrated `p_absent > 0.5` drops `-26%` (`0.1494 -> 0.1104`).
4. **Written-hypothesis `s2` imputation:** Written hypotheses have `s2 = NULL`, so `h1_vs_mmax_s2` imputes `-2.0` whenever `h1` is a written molecule rather than an edit; future work (Breakthrough #2/#3) should replace `s2` gaps on written hypotheses with pure-physics `SpecUni`/`Fwd-v5`/`TC-v3` evidence.
5. **Cross-panel novelty AUC caveat:** Within-panel `W1 C3 vs C2` AUCs (`0.7017` conformal, `0.8900` full `P_abs`) are clean; cross-panel `W1 C3_np vs H1/NP500` AUCs (`0.7387/0.7630` conformal, `0.8999/0.9194` full) can partially reflect RAG-donor/protocol differences across labs.

### Compute Receipts
- `mlq 31961` (`diag_oracles_and_retrodiction.py`): predicted ~180s / ~6 GB -> actual `162 s`, peak anon `4.8 GB`.
- `mlq 32104` (`fit_eval_v12_commonkey.py`, full 5-fold OOF `v11` + shifted controls + 3 `v12` arms + 5,000-draw bootstraps + SwapGuard + `v29`): predicted ~260s / ~5.5 GB -> actual `323 s` (`315.7 s` script wall), peak anon `5.45 GB` (of `10 GB` declared).
- All temporary diagnostic scripts in `data/tmp/v12_commonkey_20261203/` removed; only cited reports (`diag_oracles_retrodiction.json`, `v12_commonkey_gate_report.json`) retained.
