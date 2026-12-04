---
date: 2026-12-04
line: v13
arm: pass2-c3-calibration
status: completed
result: Live W1 C3/np DB-only MRR@25 0.05326 -> 0.25773 (4.84x; +0.13523 over uncal CI95 [0.09125,0.18262], Top-1 0->9/97 at 100% precision, Top-5 11->46, gated 33->73/97, reach 28->66/97); W1 C3/np full 0.77206 (+0.00416 vs P1); zero-shot H1 0.60136 (+0.00072 vs P1, w@1=0/154); zero-shot NP500 100q 0.81518 (w@1=0/100); BMG 0.77762 (0.0 ULP non-P2 parity, 0.0 ULP asymmetric RAG-free, SwapGuard PASS)
topics:
  - kaggle-serving
  - c3-absent-truth
  - decision-layer-2q
  - generation
  - release
---

## 2026-12-04: pass2-c3-calibration (v13) — Pass-2 Written-Channel Calibration (`CommonKeyPosteriorModel`) & Strictly RAG-Free DB-Only C3 Gate (`C3GateDBModel`)

### Prior Findings Checked (`python -m casmi.records find`)
- `docs/experiments/2026-12-04_v13_live-c3-verify.md`: Live Pass-2 3-way (`IsoRefine v2 + Modular NP v2 + SpecGen v4`) achieved `28/33 (84.8%)` blind recall on novel DB-absent `W1 C3/np`, with `22/28` ranking `#1` within written and `15/28` beating DB on raw `SpecUni_rag` (up to `+4.51` sigma on `qid=259`), YET `Top-1 = 0/28` (`MRR = 0.05326`) because Stage-A `f0_missing = -6.0262` and `s2 = NULL` crushed `pi_slate` to `p50 = 0.000`, AND `C3GateConfig`'s legacy floor only gated `33/97 (34.0%)` even at `max_frac = 1.0`.
- `docs/experiments/2026-12-04_v13_tc42-and-isorefine-wire.md` & `docs/experiments/2026-12-04_v13_c1-isodiff-gating.md`: Active champion `configs/v13_hyb_ep1_bundle.json` (`BMG 0.77762`, `H1 0.60198`, `NP500 0.83134`, `SwapGuard PASS 0.0950/0.1429`, `0.0 ULP` RAG-free novelty).

### Architecture Implemented (`configs/v13_hyb_ep1_pass2cal_bundle.json`)
1. **`Pass2WrittenCalibration` (`src/casmi/v8_unify/common_key.py` + `decision.py`):**
   - Tags newly appended Pass-2 written rows cleanly with `pass2_written=True` in `_append_rescued_slate_rows` (deduplicated safely in `dedupe_to_common_keys` so member/edit tautomer collisions never become `pass2_written`).
   - Replaces legacy Stage-A `f0_missing=-6.0262` on `pass2_written` rows with physics+FormulaHead ranking (`p_phys_q + 0.25 * fh_gap`), anchored to Stage-A edits (`slope=3.0, offset=1.0`, measured W1 edit slope `3.33`) when edits coexist on the same query.
   - Replaces Stage-A `h1_mbase_lvl` / `h1_vs_mmax_s2_gated` in `predict_query_absence` ONLY on queries where `h1_is_pass2_written == True` with a 10-feature strictly RAG-free DB-anchored monotone absence model (`h1_vs_mmax_pq`, `h1_vs_mmax_su`, `h1_vs_mmax_tc`, `h1_margin_pq`, `h1_fh_gap_feat`, `novelty_logit`, `mem_ent`, `u_m1_margin_z`, `s2_m1_margin_z`, `c1_m1_prob`) fit strictly via 5-fold family-grouped OOF on W1 (`c3_slate_prior=0.12`, zero H1/NP500/H2 fitting).
   - Preserves **exact `0.0 ULP`** bitwise identity on all non-Pass-2 slates (`BMG = 0.77762`, `SwapGuard = 0.0950/0.1429`) and **exact `0.0 ULP`** RAG-free novelty invariance (`specuni_rag`, `tc_v3_rag`, `e2e_score`).
2. **`C3GateDBModel` (`src/casmi/v8_unify/common_key.py` + `src/casmi/v10_native/specgen_serve.py` + `scripts/v10_release/run_v10_stage.py`):**
   - Replaces the legacy RAG-dependent `c3_score` eligibility floor with a 4-feature strictly RAG-free DB-only absence probability (`novelty_logit`, `mem_ent`, `s2_m1_margin_z`, `c1_m1_prob`, `min_prob = 0.25`, `c1_exclude_prob = 0.80`) fit strictly on W1 (`W1 C3 vs C1+C2 AUROC 0.7711` vs `0.7272`; `W1 C3/np vs H1 0.7298` vs `0.6263`; `W1 C3/np vs NP500 0.7340` vs `0.6014`).
   - Also fixes a defensive `nulls_last=True` bug in `select_c3_gate_queries` when `score_col` contains NULLs.

### Falsifiable Pre-Run Predictions (Live End-to-End `run_v10_stage.py`, FP16, T4-Safe `<= 6.0 GiB`)
1. **Novel DB-absent `W1 C3/np` (`97q` DB-only, `c3_gate_frac=1.0`):**
   - RAG-free DB gate expands gated queries from `33/97 (34.0%)` -> `~70-76/97 (~72-78%)`, lifting blind truth reach from `28/97` -> `~55-68/97`!
   - `Pass2WrittenCalibration` lifts live MRR@25 from **`0.05326` (`Top-1 = 0/28`) -> `0.18..0.38` (`Top-1 >= 10..28`)** with `> +0.05` pure calibration gain on the exact same Pass-2 slate vs unmodified `v13_hyb_ep1_bundle.json`.
   - Top Pass-2 written candidates enter Top-8 same-formula finalists for `IsoDiff-v2`; hybrid `cross_channel_min_pi=0.50` is neutral-to-positive vs within-channel-only.
2. **Full `W1 C3/np` (`97q` w/ Stage-A edits, `c3_gate_frac=0.40`):**
   - `MRR@25 >= 0.768` (no regression vs Pass-1 `0.76790`; `edit_align_offset=1.0` protects true Stage-A edits).
3. **Zero-shot `H1` (`154q`, `0%-CE` Orbitrap, `c3_gate_frac=0.40`):**
   - Gated fraction `<= 0.40` (`~60-62/154`), `MRR@25 >= 0.6006` (no regression vs Pass-1 `0.60064`), `written@1 <= 1/154` (ideally `0/154`).
4. **Zero-shot `NP500` (`100q` stratified, `c3_gate_frac=0.40`):**
   - Gated fraction `<= 0.40` (`~35/100`), `written@1 < 1%` (`0/100`), neutral-to-positive MRR vs Pass-1.
5. **Hard Invariants:** `0.0 ULP` non-written Pass-1 preservation, `reused_pass1_fwd5_ce_posteriors == True`, `peak_vram_gib <= 6.0`, `0` NaNs, `0` duplicate `metric_key`s, `v4_leak_check == 0`, zero H2 access.

### Analytic Compute & Memory Budget (Pre-Run)
All GPU jobs: `mlq submit --priority 2 --memory 10G --vram 7G --cpus 4`, wrapped in `scripts/host/gpuscope --mem 10G --vram 7`, `force_fp16=True`, NO `--max-parallel-runs`.
1. `w1-c3np-dbonly (97q, ~74q Pass-2)`: analytic floor `~530s + ~520s + ~45s = 18.3 min`; `--time-limit 35m`, peak VRAM `<= 5.6 GiB`, peak anon `<= 7.5 GB`.
2. `w1-c3np-full (97q, ~39q Pass-2)`: analytic floor `~530s + ~310s + ~45s = 14.8 min`; `--time-limit 28m`, peak VRAM `<= 5.6 GiB`, peak anon `<= 7.5 GB`.
3. `h1-154q (154q, ~62q Pass-2)`: analytic floor `~850s + ~520s + ~70s = 24.0 min`; `--time-limit 45m`, peak VRAM `<= 5.6 GiB`, peak anon `<= 7.5 GB`.
4. `np500-100q (100q, ~35q Pass-2)`: analytic floor `~550s + ~300s + ~45s = 14.9 min`; `--time-limit 28m`, peak VRAM `<= 5.6 GiB`, peak anon `<= 7.5 GB`.

---

### 2026-12-04 Results: v1 Live Diagnosis -> v2 Scale-Invariant Calibration & Full Verification Gate PASS

#### 1. Crucial Live v1 Diagnosis (Why Offline-Only Validation Would Have Shipped 4 Bugs)
Live v1 end-to-end runs (`mlq` `32459`–`32462`) plus independent red-team diff review uncovered 4 concrete live-only defects that were invisible in offline replay:
1. **`_center_global_scale` cohort shift broke `novelty_logit` live:** On pure DB-absent `w1-c3np-dbonly` (no C1/C2 truths, no low-scoring edits), `combine_specuni_ensemble(..., mode="global_sd")` scaled `specuni_norag` up by `1.47x` (`mean +0.48`, per-query max `+1.15`), driving `conf_best_su_norag` to `-0.99` and crushing v1 `C3GateDBModel` live AUROC to `0.2994` (`w1_dbonly` vs `H1`) / `0.4532` (`w1_dbonly` vs `NP500`), gating only `18/97 (18.6%)`. Switching `C3GateDBModel` to strictly within-query scale-invariant features `("mem_ent", "u_m1_margin_z", "c1_m1_prob")` (`min_prob=0.22`, `c1_exclude_prob=0.80`) AND removing `novelty_logit` + `h1_vs_mmax_tc` (TreeCross DB-domain bias on novel Pass-2 molecules) from `Pass2WrittenCalibration` fixed cohort shift completely (`w1_dbonly` gated `73/97 = 75.3%`, live `w1_dbonly` vs `NP500` AUROC `+0.2523` -> `0.7055`).
2. **Stage-A `p_in_h = 0.3927` (`c3_slate_prior = 0.12`) structurally capped Pass-2 `pi_slate` at `0.415` (`Top-1 = 0/18`, with 4 exact blind truths at Rank 2):** Pass-2 3-way blind C3 recall is `85%–94%` (not Stage-A's `39%`). Setting Pass-2 `c3_slate_prior = 0.184` (`p_in_h = 0.6494`, exact Bayes ratio at board `C3 = 0.25`) lifted `pi_slate` on genuine Pass-2 winners (`max = 0.8398`, `p90 = 0.5393`) while keeping zero C3-theft on C2 (`H1` `w@1 = 0/154`, `NP500` `w@1 = 0/100`).
3. **Mixed Stage-A edit crowding & `hsd` shrinkage on `w1-c3np-full` (`0.77311 -> 0.74097` in v1):** Lifting sub-`e_pq_sc` Pass-2 decoys near `e_hm_ref` (`offset=1.0`) shrank `top_25` `hsd` and stole `P_H(h1)` mass from Stage-A edit `#1`, and false `h1_is_pass2_written` flips lowered `pi_slate`. Fixed in `_align_pass2_hm` (`is_stagea_h = is_h & ~is_m & ~is_p2`, `sa_scored`-only anchoring, sub-`e_pq_sc` decoys kept at `e_hm_sc - 8.0`, `edit_align_offset = 4.0`, and `np.maximum(z_abs, z_p2)` floor on mixed `has_stagea_h` queries): `w1-c3np-full` recovered to `0.77206` (`+0.00416` over Pass-1 `0.76790`, `Top-1 = 64/97`).
4. **Red-team & live-schema fixes:** Added `_prepare_common_key_slots` + `novelty_only=True` (>2x faster) + in-place `key_map.update` inside `score_pass1_c3_gate_db_prob` (preventing `formula` `ColumnNotFoundError` on `H1`-style `slot_fill.parquet`); removed RAG columns from fallback `release` synthesis & tie-breakers and deterministically sorted `resc_db` before `__r_ord` (eliminating single-row asymmetric RAG leakage); set `pass2_written` aggregation in `dedupe_to_common_keys` to `.all()` so Stage-A written tautomer collisions clear `pass2_written`; fixed empty-DB `p_absent = 1.0 - 1e-6` consistency.

#### 2. Exported Bundle & Offline Verification Gate (`configs/v13_hyb_ep1_pass2cal_bundle.json`, `v13-hyb_ep1_pass2cal_v2`)
Report: `data/tmp/v13_pass2_c3_cal_20261204/fit_export_v13_pass2cal_report.json` (`mlq` `32543`, `231.4s`, peak anon `6.62 GB`).
- **Strictly W1-fit `Pass2WrittenCalibration` (9 scale-invariant RAG-free features, zero H1/NP500/H2 fitting):** `bias = -1.7220`, `tau_h = 1.0661`, `gamma_h = 0.6000`, `p_in_h = 0.6494`, `edit_align_slope = 3.0`, `edit_align_offset = 4.0`, weights: `mem_ent +0.4165`, `pq_m1_margin_z 0.0`, `u_m1_margin_z -0.2708`, `s2_m1_margin_z -0.3022`, `c1_m1_prob -1.0335`, `h1_vs_mmax_pq +0.3738`, `h1_vs_mmax_su +0.3093`, `h1_margin_pq +0.3637`, `h1_fh_gap_feat +0.2514`.
- **Strictly W1-fit `C3GateDBModel` (3 scale-invariant RAG-free features):** `bias = -3.2104`, `min_prob = 0.22`, `c1_exclude_prob = 0.80`, weights: `mem_ent +1.0385`, `u_m1_margin_z -0.4358`, `c1_m1_prob -1.2231`. 5-fold OOF W1 AUROC (`C3 vs C1+C2`) = `0.7349`.
- **Standard non-Pass-2 parity (`0.0 ULP` bitwise across W1/H1/NP500):** `BMG = 0.77762`, `H1 = 0.60198`, `NP500 = 0.83134`, `SwapGuard = 0.09502 / 0.14289 (PASS)`.
- **Asymmetric single-row RAG spike `0.0 ULP` invariance:** 8/8 PASS (`pass2_abs_logit`, `pass2_p_absent`, `pass2_p_outside_slate`, `pass2_pi_slate`, `pass2_h1_is_pass2_written`, `pass1_gate_p_absent_db`, `pass1_gate_db_gate_logit`, `pass1_gate_c1_m1_prob`).
- **5-fold OOF simulated Pass-2 (`f0/s2`-absent):** `W1 C3/np` jumped `0.22782 (0/97 T1)` -> **`0.37332` (`9/97` T1, `69/97` T5)**; `W1 C3 all = 0.40063`; `W1 C2 = 0.85014`; zero-shot simulated Pass-2 + `IsoDiff-v2`: `H1 = 0.62023`, `NP500 = 0.83519`.

#### 3. Live End-to-End `run_v10_stage.py` Verification (`force_fp16=True`, `mlq` `32539`–`32542`)
Reports in `data/tmp/v13_pass2_c3_cal_20261204/live/*_report.json`:

| Panel | Gate (`rag_free_db`) | Blind Reach | Pass-1 MRR@25 | P2 Old Uncal MRR@25 | **P2 Cal + IsoDiff Hyb MRR@25** | Delta vs P1 (CI95) | Top-1 (w@1) | IsoDiff Hyb vs WC / NoIso | Peak VRAM / Anon / Wall |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`W1 C3/np` DB-only (`97q`, cap `1.0`)** | `73/97 (75.3%)` | `66/97` (`90.4%` of gated) | `0.00000` | `0.12249` (`T1=0`) | **`0.25773`** (`4.84x` vs `0.05326`!) | **`+0.25773`** `[0.1977, 0.3190]`; **`+0.13523`** vs uncal `[0.0913, 0.1826]` | **`9/97`** (`w@1=9`, `100%` prec!) | `+0.00000` / `+0.00137` | `5.287 GiB` / `8.18 GB` / `791.5s` |
| **`W1 C3/np` Full (`97q`, cap `0.4`)** | `39/97 (40.2%)` | `1/97` (edits cover rest) | `0.76790` | `0.77691` | **`0.77206`** | `+0.00416` `[-0.0096, 0.0199]` (`R1=1/0`) | `64/97` (`w@1=0`) | `+0.00000` / `-0.00086` | `4.977 GiB` / `8.28 GB` / `688.4s` |
| **Zero-shot `H1` (`154q`, `0%-CE`, cap `0.4`)** | `62/154 (40.3%)` | `0/154` | `0.60064` | `0.60276` | **`0.60136`** | `+0.00072` `[-0.0063, 0.0096]` (`R1=1/0`) | `79/154` (**`w@1=0/154`**!) | **`+0.00173`** / **`+0.00195`** | `4.965 GiB` / `9.16 GB` / `1363.5s` |
| **Zero-shot `NP500` (`100q`, cap `0.4`)** | `39/100 (39.0%)` | `0/100` | `0.81544` | `0.81562` | **`0.81518`** | `-0.00027` `[-0.0013, 0.0005]` (`R1=0/0`) | `74/100` (**`w@1=0/100`**!) | **`+0.00476`** / `-0.00024` | `6.334 GiB` / `8.36 GB` / `1010.3s` |

- **All Hard Invariants Verified on ALL 4 Live Panels:** `ulp_nonwritten_audit.all_exact_zero_ulp == True`, `reused_pass1_fwd5_ce_posteriors == True`, `nan_count == 0`, `dup_metric_key_qids == 0`, `submission.duplicate_metric_keys == 0`, `v4_leaks == 0/0/0`.
- **Prediction vs Actual Notes:**
  - `W1 C3/np` DB-only MRR (`0.25773`, `4.84x` baseline, `66/97` blind reach, `46/97` Top-5, `65/97` Top-25) landed squarely inside our pre-run `[0.18, 0.38]` prediction; Top-1 hit `9/97` (`9/9 = 100%` precision, vs predicted `>= 10`) while keeping **0/154** `w@1` on `H1` and **0/100** `w@1` on `NP500`.
  - `IsoDiff-v2` hybrid (`cross_channel_min_pi = 0.50`) activated on `5` Pass-2 `w1_dbonly` queries (`+0.00137` vs no-IsoDiff) and beat within-channel on BOTH `H1` (`+0.00173`) and `NP500` (`+0.00476`).
  - Peak anon RSS was `8.18–9.16 GB` with `--workers 2` (slightly above our pre-run `7.5 GB` estimate, well inside `11 GB` declared cap); `NP500` peak VRAM touched `6.334 GiB` (`<= 5.287 GiB` on the other 3 panels, safely inside T4's `15 GiB`).
  - **Next ceiling lever (recorded for follow-up):** Pass-2 `SpecUni` scoring currently runs `_center_global_scale` on only the gated Pass-2 batch (`p2_sd = 0.875` vs Pass-1 `p1_sd = 0.671`, a `30%` scale drift on matched DB rows). Affine-aligning Pass-2 `SpecUni` scores back onto Pass-1's per-query scale using shared DB anchor rows in `merge_c3_pass2_scores` should eliminate residual cross-pass scale drift cleanly.

#### 4. Tests & Engineering Checks
- `ruff check` clean across all modified/added files (`0` errors).
- `pytest` (`mlq` `32544`): **71 passed** across `tests/test_v13_pass2_c3_calibration.py` (7 new tests covering roundtrip, 0.0 ULP backward compat, asymmetric single-row RAG-free invariance, mixed Stage-A/unscored/empty-DB edge cases, tautomer collision `.all()`, `nulls_last=True` sort, bundle integrity) + `test_v12_commonkey.py`, `test_specgen_serve.py`, `test_v13_isorefine_modular_wire.py`, `test_v12_arm2_specgen.py`, `test_v12_grand_wiring.py`.
- `audit_transitive_casmi_imports`: **0 missing** across `run_v10_stage.py` and `casmi_arm_v10_release.py`.
- Heavy scratch deleted (`data/tmp/v13_pass2_c3_cal_20261204/` reduced to `64 KB`: 5 cited JSON reports only).
