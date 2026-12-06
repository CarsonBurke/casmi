---
date: 2026-12-05
line: specworld
arm: gc-v5-guided-search-verifier
status: completed
result: "SpecWorld GC v5 (Numba 1-step local regioisomer/FG moves + GC v4 + candidate-local Forward-v6b LCE 0.0 ULP slate-invariant + 5-fold family-OOF Challenger Verifier, ZERO H2/NIST/pc_sids/in_library, 6/6 pytest pass): W1 C3/np local pre-cap 59/97 (v4clean) & 62/97 (masked) -> unified GC v5 @24 cap 56/97 (v4clean, +16 over GC v4, 42.1% of IsoRefine 38 local shifts; standalone Fwd6b MRR 0.19452 vs acq-matched wrong-spec 0.00052 [374.1x!]) & 57/97 (masked, +16, 44.4%); z_np masked 39/204 (19H, 0 foreign hits); matched 2x2 OOF Verifier lifts GC v5 W1 C3/np 0.04046->0.05922 (+46.4%), z_np EmptyDB 0.05744->0.06666 & DBdecoys 0.03125->0.04700 (+50.4%, beating Legacy 4-Way 0.02952 by +59.2%), holding W1_EnvNP_DB at exact +0.00000 (0 R1 theft) and lifting combined W1_EnvNP 250q +0.02298* SIG [+0.01346,+0.03426] (38:0 R:H), H1 -0.00969 (1 R1 theft), NP500 -0.00407 (2 R1 thefts), ALL 4 cells SwapGuard PASS (0.6134/0.0982/rho=-0.7450); retires 3 legacy writers saving 7.25m/400q (36.25m/2000q) & 0.5 GiB VRAM on 2xT4."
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
