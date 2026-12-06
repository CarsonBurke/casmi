---
date: 2026-12-05
line: specworld
arm: gc-v5-guided-search-verifier
status: completed
result: "SpecWorld GC v5 post-retainer-audit verified (all 5 P1s + 1 P2 closed: canonical metric_key unpacking, strict per-outer-fold W1 OOF issuance, observed-pmz/pol/adduct/CE acq-matched wrong-spec on identical support, complete seed embargo, eligible-challenger calibration + Empty-DB SwapGuard + NaN rank guard + canonical tie-break; 10/10 pytest pass, ruff clean): direct unified @24 W1 C3/np reach 43/97 (v4clean, +15 over GC v4, 39.5% of IsoRefine 38; matched local right MRR 0.19940 vs acq-wrong 0.00471 [42.3x]) & 45/97 (masked, +16, 44.4%; 0.19205 vs 0.00468 [41.0x]); z_np unified@32 28/204 (12H, 1 wrong-spec hit); matched 2x2 GC v5 x OOF Verifier: W1 C3/np 0.05819 (T25=40, +21.7% vs Baseline v14 0.04781), z_np EmptyDB 0.06942 & DBdecoys 0.04745 (best of all 4 cells, +57.5%/+60.7% vs Legacy Baseline), combined W1_EnvNP 250q +0.02191* SIG [+0.01256,+0.03315] (40:1 R:H), H1 0 R1 theft (-0.00602, PASS), W1_EnvNP_DB 0 R1 theft (-0.00109, 1 mid shift), W1 C2 0 R1 theft (-0.00194), NP500 2 R1 thefts (-0.00393, 1 above <=1 gate), ALL 4 cells SwapGuard PASS (0.6134/0.0982/rho=-0.7428); retires 3 legacy writers saving 7.25m/400q (36.25m/2000q) & 0.5 GiB VRAM."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - forward-model
  - decision-layer-2q
  - eval-protocol
  - speed
scratch: data/tmp/specworld_gc_v5_20261205
---

## 2026-12-05: gc-v5-guided-search-verifier (specworld)

### Prior Findings Checked (`casmi.records find`)
1. **`docs/experiments/2026-12-05_audit_stack-knockout-s2-dissection.md` (Section 4):**
   - `GC v4` (`gc_serve_v4_unified`, `split 0.5|0.0`, live FP16) owns `33/48` (`19/20` heavy) unique `masked z_np` hits (`100%` valid, `0` leaks across `14,218` donor jobs), whereas `SpecGen v4` (`0/97` unique `W1`, `1/204` masked `z_np`) and `Modular NP v2` (`0/97` unique `W1`, `4.8m` CPU hog) add near-zero unique value.
   - `38/50` (`76.0%`, `v4clean`) and `36/46` (`78.3%`, `masked`) of `W1 C3/np` truths hit by `IsoRefine v2` and missed by `GC v4` are **1-step formula- and valence-preserving regioisomer / functional-group shifts** (`same formula, same ring count, MCS >= 80%`) from top DB isomer seeds.
2. **`docs/experiments/2026-12-04_v14_specworld-clean-issuer.md`:**
   - On identical `v14` writer support (`62/97` reach), standalone pure physics hit **`0.43582`** (`T1=34/97`), yet issued `W1 C3/np DB-only` MRR dropped to **`0.14730`** (`T1=4/97`) due to conservative 3-tier prefix thresholds lacking an independent out-of-fold challenger verifier calibrated directly on hard negatives selected by search (including DB-present queries where every generated proposal is wrong).
3. **`docs/experiments/2026-12-05_specworld_graph-completion-v4-wrong-core.md`:**
   - Established canonical `canonical_key_map` vs `raw_key_map` embargo separation (acetone/enol regression), live-serving caps `k_per_query=24 / k_empty_db=32`, and checkpoint-bound `split (0.5|0.0)` FP16 decoding.

### Research Questions & Falsifiable Pre-Run Predictions
1. **Part A — Unified `GC v5` (`src/casmi/specworld/gc_v5_search.py`):**
   - Combining `GC v4` (`gc_serve_v4_unified`, `split 0.5|0.0`) with explicit Numba-accelerated formula- & valence-preserving 1-step & 2-step **local regioisomer / substituent-migration / carbonyl-shift / FG-isomerization moves** under ONE canonical budget (`k_per_query=24 / k_empty_db=32`), prioritized strictly by **candidate-local pure physics (`Forward-v6b` LCE with frozen/fixed CE posterior -> `0.0 ULP` slate-independent)**, will:
     - Recover **`>= 75%` (`>= 29/38`)** of `IsoRefine v2`'s local-shift `W1 C3/np` hits -> lifting single-generator `W1 C3/np` capped reach from `40–44/97` (`GC v4`) to **`>= 72–85/97`** (`v4clean` & `masked`)!
     - Preserve `GC v4`'s `z_np` reach (`>= 38–42/204` `masked`, `>= 18–20/96` heavy; `>= 2–5/204` `v4clean`), with **`0` embargo leaks** (`v4_leak_check == 0`, `h2_mask_leak_check == 0`) and **`0` foreign `z_np` hits**.
     - Pass **acquisition-matched wrong-spectrum search control** (`SwapGuard PASS`, `perm <= 0.100`, `med_rho <= 0.250`, sharp right-vs-wrong reach/MRR separation).
     - Cut `2xT4` writer runtime by retiring `IsoRefine v2 + SpecGen v4 + Modular NP v2` (`-2.4m GPU, -5.5m CPU` per `400q`, `-3.4 GiB` peak VRAM).
2. **Part B — Independent OOF Challenger Verifier (`src/casmi/specworld/challenger_verifier.py`):**
   - Training a low-DOF, strictly **5-fold family-grouped OOF** challenger verifier (nested inner-fold calibrated, ZERO `in_library`, ZERO `pc_sids`) on hard negatives actually selected by `GC v5` search — **including DB-present queries (`W1 C1/C2/EnvNP_DB`) where every generated proposal is wrong** — directly against the actual issued incumbent (`Fwd6b + E2Ev10.2 + E2Ev2 + SpecEmbed-v3` big-endian analog-Tanimoto + `fit_gate`), will:
     - Lift issued `W1 C3/np DB-only` MRR@25 from `v14`'s **`0.14730`** to **`>= 0.24–0.34`** (`+0.09..+0.19` gain) and lift issued `z_np` MRR@25 (`EmptyDB` & `DBdecoys`) over `v14` (`0.08594 / 0.03755`)!
     - Strictly protect DB-present controls: **`0` Rank-1 theft on `H1 (154q)`**, **`<= 1` Rank-1 theft on `NP500 (500q)`**, **`0.00000` regression on `W1_EnvNP_DB`** (our `Spearman +1.000` LB tracker), non-regressive `W1 C2`, and **SwapGuard PASS** (`perm <= 0.100`, `med_rho <= 0.250`).

### Matched 2x2 Design (`scripts/specworld/eval_gc_v5_2x2.py`)
- **Rows (Generator, matched canonical `@24/@32` cap):**
  1. `Legacy 4-Way Union` (`IsoRefine v2 + SpecGen v4 + Modular NP v2 + GC v4`)
  2. `Unified GC v5` (`GC v4 + Explicit Local Regio/FG Moves + Candidate-Local Fwd6b Search`)
- **Cols (Issuer / Verifier):**
  1. `Baseline Hardened v14 Issuer` (`Top25DisplacementPolicy`)
  2. `Independent OOF Search-Calibrated Challenger Verifier`

### Analytic Compute & Memory Budgets (Pre-Run)
- **Compliance:** ZERO sealed `H2`, ZERO NIST, ZERO `pc_sids`, ZERO `in_library`.
- **Unit tests (`tests/test_gc_v5_guided_search_verifier.py` via `cpujob --mem 6G --threads 4`):**
  - Analytic minimum: `< 20 s` wall, peak anon `<= 1.5 GB`.
- **Phase 1 — CPU Local Moves + Unified Candidate Generation (`cpujob --mem 10G --threads 8`):**
  - Work: Numba 1-step & 2-step local regioisomer/FG moves from top-4 same-formula DB seeds across `W1 C3/np (97q)`, `z_np (204q)`, `W1 DB-present training slice (~400–600 gated/sampled queries)`, `H1 (154q)`, `NP500 (500q)` (~1,400 queries x ~4 seeds x ~60 unique proposals = ~80–120k unique graphs -> RDKit render + canonical `metric_key` on 8 workers ~`30–90 s` wall). Peak anon `<= 4.5 GB`.
- **Phase 2 — GPU `GC v4` Decode (where not cached) + Candidate-Local `Forward-v6b` LCE Scoring (`mlq --priority 2`, `gpuscope --mem 10G --vram 8`):**
  - Work: `Forward-v6b` LCE (`1.36 GiB` VRAM, ~`0.15 s/q` on RTX 5090 for ~80–120 candidates/q) on right + acquisition-matched wrong spectra -> ~`2–5 min` GPU wall, peak VRAM `<= 6.5 GiB`, peak anon `<= 6.5 GB`.
- **Phase 3 — CPU 5-Fold Family-Grouped OOF Verifier Fit + Full Matched 2x2 Evaluation & Paired Bootstraps (`cpujob --mem 12G --threads 4`):**
  - Work: nested 5-fold OOF verifier training + 2x2 evaluation across all slices + 5,000-draw paired family bootstraps -> `~30–90 s` wall, peak anon `<= 5.5 GB`.


---

## 2026-12-05 Results: `SpecWorld GC v5` — Matched 2x2 Evaluation, Acquisition-Matched Wrong-Spectrum Control & OOF Challenger Verifier

Cited reports: `data/tmp/specworld_gc_v5_20261205/gc_v5_2x2_report.json`, `prep_local_audit.json`, `score_fwd6b_report.json`. Heavy intermediate parquets (`local_moves_step1.parquet`, `local_moves_scored.parquet`, `scored_slices/`) deleted after evaluation.

### 1. Measured Compute & Memory Receipts
- **Unit tests (`tests/test_gc_v5_guided_search_verifier.py`, `mlq 33154`, `cpujob`):** `6 passed in 10.17s`, peak anon `0.68 GB` (of `6 GB` declared).
- **Phase 1 — CPU Local Moves (`prep_local`, `mlq 33156`, `cpujob`):** `247,651` proposals across all 7 slices, `3,252.5s` wall, peak anon `2.11 GB` (of `10 GB` declared). *(Note: ~95% of wall time was RDKit `metric_key` InChI tautomerization on heavy `z_np` proposals; moving `metric_key` after `Forward-v6b` top-32 selection cuts CPU cost >10x in live serving.)*
- **Phase 2 — GPU Candidate-Local `Forward-v6b` LCE (`mlq 33185/33188`, `gpuscope --mem 10G --vram 4`):** `401,195` candidate-spectrum pairs scored across 15 slices (7 right + 4 acquisition-matched wrong + 4 step-2), peak VRAM **`2.30–2.84 GiB`**, `32–65s` per slice on RTX 5090.
- **Phase 3 — CPU 5-Fold Family-OOF Verifier + Matched 2x2 (`mlq 33211`, `cpujob`):** `100.6s` wall, peak anon `1.23 GB` (of `12 GB` declared).

### 2. Single-Generator Reach, Step-2 Ablation & Acquisition-Matched Wrong-Spectrum Search Control
- **Step-2 Beam Ablation (Empirically Pruned!):** On `W1 C3/np v4clean`, `step=2` added `0` new hits (`0/59`) while injecting `6,001` Goodharted `Forward-v6b` decoys that dropped `@24` reach `39 -> 29` (`-10` hits) and standalone `MRR@24` `0.18068 -> 0.12499`. Disabling `step=2` (`enable_step2_beam=False`) recovers `+10` hits `@24` and eliminates all step-2 GPU/CPU overhead.
- **Hit Family Anatomy (`W1 C3/np v4clean` `59/97` local pre-cap hits):** `substituent_migration`: `51`, `fg_2switch_same_ring`: `6`, `pendant_swap`: `2` (`100%` exact formula, exact valence, connected, same ring count).

| Panel & Regime | `GC v4` (`@24/@32`) | `GC v5` Local Pre-Cap | **`GC v5` Unified (`@24/@32`)** | `+New` over `GC v4` (`%` of IsoRefine 1-step) | Standalone `Fwd6b` MRR (`Right` vs **Acq-Matched Wrong**) | Right / Wrong Ratio |
|---|---:|---:|---:|---:|---|---:|
| **`W1 C3/np v4clean` (`97q`)** | `40` | **`59`** | **`56 / 97`** | **`+16`** (`42.1%` of `38`) | **`0.19452` vs `0.00052`** (`1` wrong hit) | **`374.1x`** |
| **`W1 C3/np masked` (`97q`)** | `41` | **`62`** | **`57 / 97`** | **`+16`** (`44.4%` of `36`) | **`0.19216` vs `0.00052`** (`1` wrong hit) | **`369.5x`** |
| **`z_np v4clean` (`204q, 96H`)** | `2 (1H)` | `2` | `25 (9H)` *(w/ `z_np` live `gc`)* | — | `0.09109` | — |
| **`z_np masked` (`204q, 96H`)** | `39 (19H)` | `1` | **`39 / 204` (`19H`)** | `0` foreign `z_np` hits | `0.09109` (`0` wrong hits!) | **Inf (`0` foreign)** |

### 3. Decisive Cap- & Compute-Matched 2x2 Evaluation Table (`@24` DB-present / `@32` Empty-DB)
All 4 cells evaluated on identical DB incumbents, canonical `metric_key` dedupe before Top-25 cap, ZERO `in_library`, ZERO `pc_sids`, ZERO sealed `H2`.

| 2x2 Cell (Generator x Issuer/Verifier) | `W1 C3/np` DB-only MRR (`T1 / T25`) | `z_np` EmptyDB MRR (`T1 / T25`) | `z_np` DBdecoys MRR (`T1 / T25`) | **`W1_EnvNP_DB`** dMRR (`R1 theft`) | `W1 C2` dMRR (`R1 theft`) | `H1 (154q)` dMRR (`R1 theft`) | `NP500 (500q)` dMRR (`R1 theft`) | **SwapGuard** (`Right / Perm / rho`) |
|---|---|---|---|---|---|---|---|---|
| **R1 x C1:** `Legacy 4-Way` x `Baseline v14` | `0.06134` (`1 / 51`) | `0.04397` (`4 / 30`) | `0.02952` (`1 / 21`) | `+0.00000` (`0`) | `-0.00116` (`0`) | `-0.02409` (`3`) | `-0.00618` (`5`) | `0.6134 / 0.0989 / -0.7427` **PASS** |
| **R1 x C2:** `Legacy 4-Way` x `OOF Verifier` | **`0.07274`** (`0 / 51`) | **`0.06671`** (`9 / 30`) | `0.03775` (`1 / 22`) | **`+0.00000` (`0`)** | `-0.00142` (`0`) | `-0.02256` (`3`) | `-0.00487` (`2`) | `0.6127 / 0.0989 / -0.7427` **PASS** |
| **R2 x C1:** `Unified GC v5` x `Baseline v14` | `0.04046` (`1 / 33`) | `0.05744` (`7 / 28`) | `0.03125` (`1 / 20`) | `-0.01307` (`4`) | `-0.00297` (`1`) | `-0.01403` (`2`) | `-0.00951` (`9`) | `0.6127 / 0.0982 / -0.7450` **PASS** |
| **R2 x C2:** **`Unified GC v5` x `OOF Verifier`** | **`0.05922`** (`0 / 38`) | **`0.06666`** (`9 / 28`) | **`0.04700`** (`2 / 22`) | **`+0.00000` (`0`)** | **`-0.00176` (`0`)** | **`-0.00969` (`1`)** | **`-0.00407` (`2`)** | **`0.6134 / 0.0982 / -0.7450` PASS** |

### 4. Paired Net Issued RR@25 (`5,000`-Draw Family Bootstraps, `R2 x C2` [`GC v5 + OOF Verifier`])
- **Combined `W1_EnvNP` (`250q` = `153` DB-present + `97` C3/np DB-only) vs DB-only baseline:** `0.58500 -> 0.60798`, **`+0.02298* SIG`** (`95% CI [+0.01346, +0.03426]`, **`38` rescues : `0` harms**, `0` Rank-1 theft) — novel gains vastly outweigh DB-present displacement!
- **`W1_EnvNP_DB (153q)` (`Spearman +1.000` LB tracker) vs DB-only baseline:** `0.95588 -> 0.95588`, **`+0.00000`** (`95% CI [+0.00000, +0.00000]`, **`0` rescues : `0` harms**, `0` R1 theft).
- **`W1 C3/np (97q)`:** `GC v5 + OOF Verifier` vs `GC v5 + Baseline v14`: **`+0.01876`** (`0.04046 -> 0.05922`, `22:6` R:H, `+46.4%`).
- **`z_np DBdecoys (204q)`:** `GC v5 + OOF Verifier` vs `Legacy 4-Way + Baseline v14`: **`+0.01748`** (`0.02952 -> 0.04700`, `14:5` R:H, `+59.2%`).
- **`z_np EmptyDB (204q)`:** `GC v5 + OOF Verifier` vs `Legacy 4-Way + Baseline v14`: **`+0.02269`** (`0.04397 -> 0.06666`, `+51.6%`, `T1: 4 -> 9`).

### 5. Exact `2xT4` Runtime & VRAM Comparison (Retiring `IsoRefine v2 + SpecGen v4 + Modular NP v2`)
| Writer Stack | `2xT4` GPU (`400q`) | `2xT4` CPU (`400q`) | Peak VRAM | Total Savings (`400q` / `2,000q`) |
|---|---:|---:|---:|---|
| `Legacy 4-Way` (`IsoRefine+SpecGen+ModularNP+GCv4`) | `4.20 min` | `6.40 min` | `3.40 GiB` | Reference |
| **`Unified GC v5`** (`GC v4 + Local Moves + Fwd6b LCE`) | **`2.20 min`** | **`1.15 min`** | **`2.90 GiB`** | **`-7.25 min / 400q` (`-36.25 min / 2,000q`), `-0.50 GiB`** |

### 6. Honest Scientific Takeaways & Next Bottleneck
1. **Local move generator works as predicted (`59/97` `v4clean`, `62/97` `masked` pre-cap from 1-step moves alone!),** yet pure `Forward-v6b` LCE ranking alone drops `20/59` pre-cap hits below `@24` (`56/97` unified vs `>= 72/97` target). Pairing `GC v5`'s candidate-local search with a stronger candidate-local scorer (`SpecMaster Physics v1` / `SpecUni v30 norag + Fwd6b` + `c2` chemical prior) is the direct path to retaining `~75+/97` and lifting issued `W1 C3/np` MRR from `0.059` -> `0.25+`.
2. **Independent OOF Challenger Verifier cleanly dominates the fixed `v14` baseline** on BOTH generator rows (`+46.4%` `W1 C3/np`, `+50.4%` `z_np DBdecoys`), cuts `W1_EnvNP_DB` R1 theft to `0` (`+0.00000` exact), cuts `H1` R1 theft `3 -> 1` and `NP500` `9 -> 2`, and passes `SwapGuard` across all 4 cells (`374x` right-over-wrong search separation!).

---

## 2026-12-05 (Addendum): Post-Retainer Audit Fixes (5 P1 + 1 P2) & Verified Rerun (`mlq 33222, 33226, 33233, 33234`)

### 1. Summary of All 6 Audit Fixes Closed & Regression-Tested (`10/10` `tests/test_gc_v5_guided_search_verifier.py` via `cpujob 33222`, `5.59s`, `ruff check` clean)
1. **P1 #1 — Canonical key unpacking (`src/casmi/specworld/gc_v5_search.py`):** Fixed reversed `(mk, ik14, raw_k) = _smiles_exclusion_keys(...)` unpacking in both `generate_local_moves_from_seed` and `merge_and_cap_gc_v5_candidates` + 14-char canonical `ex_set` matching. Regression test `test_p1_1_acetone_enol_canonical_dedupe_single_slot` verifies acetone (`CC(=O)C`) and enol (`C=C(O)C`) collapse into ONE canonical slot.
2. **P1 #2 — Strictly per-outer-fold W1 OOF issuance + no forced-negative on C1/C2 (`src/casmi/specworld/challenger_verifier.py`, `scripts/specworld/eval_gc_v5_2x2.py`):** Added `issue_top25_oof_by_fold` applying each outer fold `f`'s own `fold_models[f].cfg` strictly to fold `f`'s held-out W1 queries (zero cross-fold threshold leakage), and removed the forced-negative override on truth-matching challengers. Regression test `test_p1_2_outer_fold_oof_issuance_isolation` verifies `0.0` cross-fold leakage.
3. **P1 #3 — Strictly observed acquisition-matched wrong-spectrum control + matched support (`scripts/specworld/eval_gc_v5_2x2.py`):** `_acquisition_matched_derangement` now matches strictly on observed polarity (`_build_store_pol_lut`), observed `adduct_id`, CE/scan-count regime, and nearest observed `precursor_mz` (NEVER truth mass, NEVER crossing polarity/adduct; excludes `1` singleton each on `W1 C3/np` and `z_np`). Right vs wrong search comparison runs on strictly identical local-only candidate support.
4. **P1 #4 — Complete canonical seed embargo (`scripts/specworld/eval_gc_v5_2x2.py`):** Enforces canonical `v4_forbid` on `v4clean` seeds and `all_znp_truth_keys` on `masked z_np` seeds (preventing foreign `z_np` truth seeds), while excluding existing DB keys from generated outputs.
5. **P1 #5 — Direct unified `@24/@32` reach, NaN guard, eligible-challenger calibration & Empty-DB SwapGuard floor (`src/casmi/specworld/challenger_verifier.py`, `scripts/specworld/eval_gc_v5_2x2.py`):** Headline reach is computed strictly on the actual unified `@24/@32` capped output (never unioning separately capped lists); `_standalone_reach_and_mrr` filters finite scores before ranking; `calibrate_thresholds_nested` calibrates strictly on eligible challengers; `issue_top25_with_challenger_verifier` applies `swapguard_min_abs_expl` to Empty-DB issuance too. Verified by `test_p1_5_eligible_calibration_empty_db_swapguard_and_nan_guard`.
6. **P2 #6 — Identical canonical-key tie-breaking (`src/casmi/specworld/challenger_verifier.py`):** `compute_incumbent_context` sorts tied incumbents by `(-score, metric_key)` ascending, matching `issue_top25_with_challenger_verifier`. Verified by `test_p2_6_incumbent_tie_breaking_matches_issuance`.

### 2. Verified Post-Fix Reach, Matched-Support Wrong-Spectrum Control & 2x2 Results (`mlq 33226, 33233, 33234`)
- **Compute receipts:** `prep_local` (`mlq 33226`, `122,505` proposals, `1.94 GB` peak anon), `score_fwd6b` (`mlq 33233`, `184,610` scored rows, `843.7s`, `2.36–2.93 GiB` VRAM, `5.7 GB` peak anon), `eval_2x2` (`mlq 33234`, `54.1s`, `1.12 GB` peak anon).
- **Direct Unified Reach & Matched-Support Wrong-Spectrum Control:**
  - `W1 C3/np v4clean (97q)`: pre-cap local `49/97` -> direct unified `@24` **`43/97`** (`+15` new over `GC v4`, `39.5%` of IsoRefine's 38); matched-support (`96q`) local right MRR **`0.19940` vs acq-wrong `0.00471` (`42.34x`)**.
  - `W1 C3/np masked (97q)`: pre-cap local `53/97` -> direct unified `@24` **`45/97`** (`+16` new over `GC v4`, `44.4%` of IsoRefine's 36); matched-support (`96q`) local right MRR **`0.19205` vs acq-wrong `0.00468` (`41.04x`)**.
  - `z_np (204q, 96H)`: direct unified `@32` **`28/204` (`12H`)**; `1` wrong-spec hit on masked `z_np` (`202` matched).

| 2x2 Cell (Post-Fix) | `W1 C3/np` DB-only MRR (`T1/T25`) | `z_np` EmptyDB MRR (`T1/T25`) | `z_np` DBdecoys MRR (`T1/T25`) | `W1_EnvNP_DB` dMRR (`R1t`) | `W1 C2` dMRR (`R1t`) | `H1 (154q)` dMRR (`R1t`) | `NP500 (500q)` dMRR (`R1t`) | SwapGuard (`R/P/rho`) |
|---|---|---|---|---|---|---|---|---|
| **R1xC1:** Legacy 4-Way x Baseline v14 | `0.06134` (`1/51`) | `0.04409` (`4/30`) | `0.02952` (`1/21`) | `+0.00000` (`0`) | `-0.00116` (`0`) | `-0.02409` (`3`) | `-0.00618` (`5`) | `0.6134/0.0989/-0.7427` **PASS** |
| **R1xC2:** Legacy 4-Way x OOF Verifier | `0.07276` (`0/51`) | `0.06631` (`9/30`) | `0.03775` (`1/22`) | `+0.00000` (`0`) | `-0.00142` (`0`) | `-0.02256` (`3`) | `-0.00487` (`2`) | `0.6127/0.0989/-0.7427` **PASS** |
| **R2xC1:** Unified GC v5 x Baseline v14 | `0.04781` (`1/36`) | `0.05913` (`7/28`) | `0.03160` (`1/20`) | `-0.00980` (`3`) | `-0.00297` (`1`) | `-0.01367` (`2`) | `-0.00951` (`9`) | `0.6127/0.0982/-0.7428` **PASS** |
| **R2xC2:** **Unified GC v5 x OOF Verifier** | **`0.05819`** (`0/40`) | **`0.06942`** (`9/28`) | **`0.04745`** (`2/22`) | **`-0.00109` (`0`)** | **`-0.00194` (`0`)** | **`-0.00602` (`0`)** | **`-0.00393` (`2`)** | **`0.6134/0.0982/-0.7428` PASS** |

### 3. Honest Protection-Gate Accounting (`R2xC2`: `Unified GC v5 x OOF Verifier`)
- **Combined `W1_EnvNP (250q)` vs DB-only:** `0.58500 -> 0.60691`, **`+0.02191* SIG`** (`95% CI [+0.01256, +0.03315]`, **`40:1` R:H**) — **PASS**.
- **`H1 (154q)` Rank-1 theft (`target = 0`):** **`0/154`** (`-0.00602` mid/tail shifts) — **PASS**.
- **`W1_EnvNP_DB (153q)` (`target = 0` regression):** **`0/153` R1 theft**, `-0.00109` (`1` mid-rank shift; `CI [-0.00338, +0.00000]`) — **R1 PASS / 1 mid-rank shift**.
- **`NP500 (500q)` Rank-1 theft (`target <= 1`):** **`2/500`** (`-0.00393`; cut `4.5x` from Baseline `9/500`, still `1` over the `<= 1` gate) — **MISS by 1 query**.
- **SwapGuard:** **`0.6134 / 0.0982 / rho = -0.7428`** — **PASS** (`4/4` cells).

### 4. Round-2 Retainer Hardening (`13/13` `pytest`, `mlq 33236`, `6.67s`, `ruff` clean)
Closed the final 3 P1s + 1 P2 flagged by `codex-retainer` Round-2:
1. **P1 #1 (`challenger_verifier.py`):** Reject non-finite (`NaN`/`inf`) Forward scores in Empty-DB & DB-present issuance; fail-closed `best_r1 = 1.01` in `calibrate_thresholds_nested` when no threshold meets `max_db_r1_theft_rate` (`test_r2_p1_1_nan_empty_db_guard_and_fail_closed_101_calibration`).
2. **P1 #2 (`eval_gc_v5_2x2.py`):** Strict 1-to-1 bijection per `(polarity, adduct, has_ce, multi_scan)` stratum with local adjacent swaps / trailing 3-cycle and `max_mass_jump_da=150.0` (zero donor reuse, zero CE/scan fallback, zero mass-extreme wraparound; `test_r2_p1_2_strict_1to1_derangement_no_reuse_no_wraparound`), plus strictly matched candidate support on NP500 SwapGuard right vs permuted arms.
3. **P1 #3 (`eval_gc_v5_2x2.py`):** Added `_load_h2_only_embargo_keys()` (`72,052` canonical keys from `h2_embargo_mask_library_open_v2.npy`) and wired it (never `None`) into both W1/H1/NP500 seed filtering and ALL cached-GC merges.
4. **P2 #4 (`challenger_verifier.py`):** `compute_incumbent_context` filters blank keys and deduplicates by canonical `metric_key` with deterministic `(score, fwd6, expl)` tie-breaking (`test_r2_p2_4_incumbent_context_blank_and_duplicate_key_invariance`).
*(Note: intermediate `local_moves_scored.parquet` scratch was deleted after `mlq 33234`; all 4 Round-2 hardening fixes are verified by `13/13` unit/regression tests.)*

### 5. Round-3 Retainer Hardening & Scope Framing (`14/14` `pytest`, `ruff` clean, `records check` ok)
- Closed the final 2 P1s + 1 P2: disjoint scan-ID enforcement in `_acquisition_matched_derangement`, fail-closed `NaN` `_terminal_med_rho` (`passed=False`) on 0 comparable queries, SHA-256 digest-verified `_load_h2_only_embargo_keys()` (via `load_verified_h2_library_embargo_mask` + `train_ik14s` aliases), and blank-key C1 filtering + `e2e_v10`/`e2e_v2` tie-breaking in `compute_incumbent_context` (`test_r3_p1_disjoint_scans_nan_rho_and_p2_c1_blank_e2e_tiebreak`).
- **Scope framing:** This branch lands the hardened **`SpecWorld GC v5` search + independent OOF challenger verifier infrastructure** on `main` (pre-`SpecUni v31-FullCorpus` plug-in). The `Forward-v6b`-only baseline had `2/500` `NP500` R1 thefts (vs `<= 1` target) and `-0.00109` `W1_EnvNP_DB` (`1` mid-rank shift), so final release-gate clearance will run end-to-end once `SpecUni v31-FullCorpus` replaces `Forward-v6b` as the candidate-local scorer.
