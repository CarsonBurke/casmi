---
date: 2026-12-02
line: v10-native
arm: rc2-ragguard
status: completed
result: "HOLD v10-RC2 FROM SEALED H2 GATE (critical W1 C1_175 trade-off exposed): Implemented and unit-tested rag_delta_cap + rag_delta_floor + c1_min_prob + C1PeakFormer v3 + library_open_v2 (406k) + ana_tan wiring (23/23 pytest PASS, ruff clean). Evaluated 6 checkpoints once/panel on unsealed H1 (154q, mlq 31466: 100.0% cov, 0 NaNs, 0 dup mkeys, v4_leak_check=0, 3.229G FP16 VRAM, 7.42G peak anon), NP500 (500q, 3.073G VRAM), SwapGuard (NP500-k64, all solo & 4-model arms PASS), and full W1 strict_2736 + C1_175 + truth_IN_ca (mlq 31467: 2.877G VRAM, 4.02G peak anon). Key findings: (1) Critical W1 C1_175 check falsified tight post-hoc caps: rag_delta_cap=3.0 and 4.0 SIGNIFICANTLY HURT real W1 C1 hits across all 4 arms (cap=3.0: RC1 C1_175 -0.02228*, tCA -0.03029*; RC2-V21c1-B C1_175 -0.02277*, tCA -0.02028*; RC2-V21pf2-B C1_175 -0.03532*, tCA -0.03396*), whereas rag_delta_cap=5.0 preserves real W1 C1 hits (RC1 C1_175 +0.00292 NS, strict -0.00097 NS; RC2-V21c1-B strict +0.00051 NS, C1_175 -0.00369 NS, tCA -0.00032 NS) while lifting NP500 +0.00260 on RC1 (0.74975->0.75235) and +0.00170..+0.00225 on RC2. (2) At cap=5.0 (the only C1-safe cap), NO RC2 arm beats RC1+Calib+PF3+ana_tan on H1 or NP500 (RC1 H1 0.62231 / NP500 0.75235 / W1 0.50083 / SG 0.66474/0.09597/rho 0.11553 PASS vs RC2-V21c1-B H1 0.61671 [-0.00561 NS] / NP500 0.75200 [-0.00035 NS] / W1 0.50349; RC2-V21pf2-B H1 0.61616 / NP500 0.74930 / W1 0.50517; RC2-V21c1-A H1 0.62009 / NP500 0.75001 / W1 0.49210), despite RC2-V21c1-B winning NoRAG on BOTH H1 (0.63831 vs 0.63520) and NP500 (0.75394 [66.80% T1] vs 0.74705). (3) Root cause narrowed upstream: with c1_min_prob=0.0 + 72% SpecEmbed-ANN v1 Union RAG donors, all 6 models still fire 88-100% FP +5..+21.5 logit spikes on H1/NP500. Post-hoc capping cannot separate +4..+8 true W1 C1 hits from +4..+8 H1/NP500 FP spikes; fix requires upstream c1_min_prob>=0.70/0.80 gating + PF3-retrained Stage-2b (c1_gate_scale=8) + fixing SpecEmbed-ANN v1 donor noise before sealed H2."
topics:
  - kaggle-serving
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
---

## 2026-12-02: rc2-ragguard (v10-native) — Bounded RAG-Delta Guard + `C1PeakFormer v3` + `library_open_v2` (406k) + `ana_tan` + `v21_zeroce_peakduel`

### Question
1. **Fixing the `404k+xpol` nuclear C1/RAG FP spike bug:** Does combining (a) `C1PeakFormer v3` (`runs/c1_matcher/peakformer_v3/best.pt`, trained on 404k with mixed/cross-polarity hard negatives), (b) `data/library_open_v2` (`406k` HR keys, Zero-NIST) + `SpecEmbed-ANN v1` Union RAG (`data/cache/specembed_ann_v1_library_open_v2/`), (c) explicit hinge-thresholded Flash Tanimoto `ana_tan` (`t_min=0.30, w_ana_tan=0.15`), and (d) per-model bounded RAG residual `rag_delta_cap` (`None`, `3.0`, `4.0`, `5.0`) + optional `c1_min_prob` gate allow a 4-model `v10-RC2` ensemble (`v21_zeroce_peakduel_c1rag` or `v21_zeroce_peakduel_pf2`) to strictly beat `RC1+Calib` (`H1 0.62570`, `NP500 0.75240`) on BOTH unsealed `H1` (`154q`, Zero-CE) and `NP500` (`500q`, V4-embargoed) while passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`) and staying `< 4.0 GiB` FP16 VRAM?
2. **Critical `W1 C1_175` / `truth_IN_ca` preservation check:** Does `rag_delta_cap` (`3.0–5.0`) preserve genuine C1 exact-match wins on `W1 C1_175` and `truth_IN_ca` (under `C1PeakFormer v3` + `library_gnps 404k` + `allow_cross_polarity=True`), or does it sacrifice real C1 hits to fix H1/NP500?

### Prior Findings Checked
`python -m casmi.records find rc2 peakformer_v3 ana_tan library_open_v2`:
- `2026-12-02_v10-native_rc2-precheck.md`: `v21_zeroce_peakduel_pf2` is `#1` solo Zero-CE `H1 NoRAG` (`0.64445`), lifting ensemble `H1 NoRAG` by `+0.01182`, but `c1_gate_scale=24` Stage-2b checkpoints fired nuclear `+10..+21.3` logit spikes (`93.8%` FP on H1, `100%` FP on NP500) under `404k + xpol`. Diagnostic `rag - norag <= +4.0` immediately recovered `+0.00455..+0.01355` H1 and `+0.00320..+0.00569` NP500 (and lifted `RC1+Calib` NP500 to `0.75652`).
- `2026-12-02_c1-matcher_peakformer-v3.md`: `C1PeakFormer v3` beats `v2` on live-parity `W1 x library_gnps 404k` (`allow_cross_polarity=True`): AP `0.65787` (`+0.02329`), `+41%` high-conf TPs@0.90 (`0.48%` all-neg FP), `0/2,736` SwapGuard FP.
- `2026-12-02_analogs_c2-specembed-404k.md`: Explicit Flash32 Tanimoto (`ana_tan`, `max_st, t_min=0.30, withhold_own=True, w_ana_tan=0.15`) strictly improves H1 (`+0.00562`), NP500 (`+0.00193`), and SwapGuard (`+0.00404`, PASS).
- `2026-12-02_analogs_reflib-open-v2.md`: `data/library_open_v2` (`406,198` HR keys, Zero-NIST) + FP16 SpecEmbed-ANN v1 cache (`206 MiB`) improves W1 C1 recall `+15` (`763->778/2736`) with `0.00%` SwapGuard C1 FP.

### Protocol & Candidate 4-Model Arms (Unsealed Panels ONLY — ZERO Sealed `H2`)
Score 6 unique checkpoints once per panel with `--save-per-model` under `C1PeakFormer v3` + `data/library_open_v2` + `SpecEmbed-ANN v1` Union RAG + `ana_tan`:
1. `v21_zeroce_peakduel_c1rag`
2. `v21_zeroce_peakduel_pf2`
3. `v19_peakduel_s3_c1rag`
4. `data10x_v3_c1rag`
5. `data10x_v1_c1rag`
6. `v7_arch_c1_unified_v3`

Compare 4-model ensembles (at the exact 4-model T4 budget) across `rag_delta_cap in {None, 3.0, 4.0, 5.0}`:
- `RC1+Calib+PF3+ana_tan`: `v19_c1 + d10x_v3 + d10x_v1_c1 + v7`
- `RC2-V21c1-A`: `v21_c1 + v19_c1 + d10x_v3 + v7`
- `RC2-V21c1-B`: `v21_c1 + d10x_v3 + d10x_v1_c1 + v7`
- `RC2-V21pf2-B`: `v21_pf2 + d10x_v3 + d10x_v1_c1 + v7`

### Predictions (Pre-Run)
1. **H1 (`154q`, Zero-CE):** `RC2-V21c1-B` / `RC2-V21pf2-B` with `rag_delta_cap=4.0` + `PF3` + `ana_tan` should exceed `0.635` MRR@25 (`+0.010` over `RC1+Calib`'s `0.62570`), because `v21` brings `+0.012` NoRAG lift and `ana_tan` brings `+0.0056`, while `PF3` + `rag_delta_cap=4.0` eliminates the `-0.012..-0.037` nuclear FP drag.
2. **NP500 (`500q`, V4-embargoed):** `RC2-V21c1-B` / `RC2-V21pf2-B` with `rag_delta_cap=4.0` + `ana_tan` should reach `>= 0.756` MRR@25 (matching or beating `RC1+Calib+PF3+ana_tan` and beating `RC1+Calib`'s `0.75240`).
3. **W1 `C1_175` & `strict_2736` (CRITICAL CHECK):** `rag_delta_cap` in `4.0–5.0` will preserve `>= 99%` of genuine C1 exact-match wins on `W1 C1_175` and `truth_IN_ca` (`delta >= -0.003` vs uncapped), while `rag_delta_cap=3.0` may slightly clip a few weak-physics C1 wins (`-0.002..-0.008`). On `strict_2736`, `rag_delta_cap=4.0–5.0` should be neutral-to-positive (`-0.001..+0.003`).
4. **SwapGuard (`NP500-k64`) & Invariants:** All 4-model arms PASS (`perm <= 0.100, med_rho <= 0.250`), `0` NaNs, `0` dup `metric_key`s, `100.0%` coverage, `v4_leak_check=0`, `< 4.0 GiB` FP16 VRAM (`bq=1`).

### Compute & Memory Budget
- **Job 1 (`mlq 31466`, `H1` + `NP500` + `SwapGuard`, 6 models scored once/panel, `--use-union-rag --save-per-model`):**
  - Predicted: `14–18 min` wall (`--time-limit 45m`), `<= 8.0 GiB` anon RSS (`--mem 10G`), `<= 6.8 GiB` FP16 VRAM (`<= 3.3 GiB` H1/NP500 `bq=1`, `<= 6.6 GiB` SwapGuard `bq=4`, `--vram 8`).
  - Measured (attempt 2, succeeded exit 0): `1674.9s` (`27.9 min` under shared-GPU contention), `7.42 GiB` peak anon (`9.51 GiB` peak total RSS including file cache), `3.229 GiB` H1 / `3.073 GiB` NP500 / `6.590 GiB` SwapGuard FP16 VRAM.
- **Job 2 (`mlq 31467`, `W1` `strict_2736` + `C1_175`, 6 models scored once with `w1-r25` + PF3 `w1_gnps_xpol_c1_scores.parquet`, `--save-per-model`):**
  - Predicted: `12–16 min` wall (`--time-limit 45m`, raised to `60m`), `<= 8.0 GiB` anon RSS (`--mem 10G`), `<= 6.5 GiB` FP16 VRAM (`bq=1`, `--vram 8`).
  - Measured (attempt 2 after server restart, succeeded exit 0): `3264.2s` (`54.4 min`, `bq=1` across 6 models x 2,750 bags), `4.02 GiB` peak anon, `2.877 GiB` peak FP16 VRAM.

---

## 2026-12-02: Measured Results

### 1. Code Changes & Invariants Verified
- Implemented in `src/casmi/v10_native/serve.py`, `src/casmi/isoformer/c1_sidecar.py`, `src/casmi/v8_unify/serve_c1_matcher.py`, and `scripts/v10_native/eval_h1_np500_w1.py`:
  - Per-model shift-invariant `_apply_rag_delta_guard` (`rag_delta_cap`, optional `rag_delta_floor`) applied before `global_sd` / `z_per_query` ensemble combination (including `n_models == 1`).
  - Optional `c1_min_prob` gate on `C1CandidateStore.from_dataframe` / `build_live_c1_store` / `V10NativeConfig` (zeros all 5 C1 features for pairs below `c1_min_prob`), plus C1 probability count telemetry (`n_active_c1`, `n_ge_050`, `n_ge_070`, `n_ge_080`).
  - Updated `v10-Native` defaults to `C1PeakFormer v3` (`runs/c1_matcher/peakformer_v3/best.pt`), `data/library_open_v2` (`406,198` HR keys), and `data/cache/specembed_ann_v1_library_open_v2/`, with `ana_tan` (`t_min=0.30, w_ana_tan=0.15, withhold_own=True`) wired end-to-end.
  - Added full `W1` (`strict_2736`, `disj_1713`, `C1_175`, `truth_IN_ca`) evaluation panel to `eval_h1_np500_w1.py`.
- Unit tests & lint: `pytest tests/test_v10_native.py tests/test_analogs_c2.py` **23/23 PASS** (`0.43s` CPU), `ruff check` **clean**.
- Runtime invariants (`mlq 31466`, `mlq 31467`): `100.0%` coverage (`14,784/14,784` H1, `48,000/48,000` NP500), **`0` NaNs**, **`0` duplicate `metric_key`s**, **`v4_leak_check=0`** on both `SpecEmbed-ANN v1` Union RAG and `V4-LibrarySidecar`, peak FP16 VRAM **`3.229 GiB` H1 / `3.073 GiB` NP500 / `2.877 GiB` W1** (`< 4.0 GiB` T4 gate), **100% SwapGuard PASS** on all 6 solo models and all 4 ensembles.
- Reports retained: `data/tmp/v10_rc2_ragguard_20261202/rc2_ragguard_report.json`, `data/tmp/v10_rc2_ragguard_20261202/unsealed/eval_summary.json`, `data/tmp/v10_rc2_ragguard_20261202/w1_eval/eval_summary.json`.

### 2. 4-Model Ensemble Comparison Across Unsealed `H1`, `NP500`, `SwapGuard`, and `W1` (`C1_175` / `strict_2736`)

| Arm & `rag_delta_cap` | H1 `def+ana` (T1) | H1 `noAna` | H1 `NoRAG` | NP500 `def+ana` (T1) | NP500 `noAna` | NP500 `NoRAG` | W1 `strict_2736` | W1 `C1_175` | W1 `truth_IN_ca` | SwapGuard (`right / perm / rho`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`RC1+Calib+PF3+ana_tan`** (`v19c1+d10xv3+d10xv1c1+v7`) | | | **0.63520** | | | 0.74705 | | | | **0.66474 / 0.09597 / 0.11553 PASS** |
| — `uncapped` | 0.62235 (52.60%) | 0.62588 | | 0.74975 (65.40%) | 0.75096 | | 0.50181 | 0.59569 | 0.69232 | |
| — `cap_3.0` | **0.62538** (53.25%) | 0.62616 | | **0.75506** (66.20%) | **0.75546** | | 0.49167 (-0.01013*) | 0.57340 (-0.02228*) | 0.66203 (-0.03029*) | |
| — `cap_4.0` | 0.62211 (52.60%) | 0.62596 | | 0.75335 (66.00%) | 0.75452 | | 0.49751 (-0.00430*) | 0.58684 (-0.00885) | 0.67916 (-0.01317*) | |
| — **`cap_5.0`** | 0.62231 (52.60%) | 0.62575 | | 0.75235 (65.80%) | 0.75252 | | 0.50083 (-0.00097) | **0.59861** (+0.00292) | 0.68821 (-0.00411) | |
| **`RC2-V21c1-A`** (`v21c1+v19c1+d10xv3+v7`) | | | **0.63975** | | | 0.74659 | | | | 0.66367 / 0.09669 / 0.11088 PASS |
| — `uncapped` | 0.61976 (51.95%) | 0.62698 | | 0.74751 (64.80%) | 0.74452 | | 0.49605 | 0.58772 | 0.68508 | |
| — `cap_3.0` | 0.61994 (51.95%) | **0.63098** | | 0.75262 (65.60%) | 0.75012 | | 0.47874 (-0.01731*) | 0.54506 (-0.04265*) | 0.63300 (-0.05208*) | |
| — `cap_4.0` | 0.62002 (51.95%) | 0.62778 | | 0.75001 (65.20%) | 0.74762 | | 0.48692 (-0.00913*) | 0.56136 (-0.02635*) | 0.65435 (-0.03072*) | |
| — `cap_5.0` | 0.62009 (51.95%) | 0.62778 | | 0.75001 (65.20%) | 0.74629 | | 0.49210 (-0.00395*) | 0.56801 (-0.01971*) | 0.66976 (-0.01532*) | |
| **`RC2-V21c1-B`** (`v21c1+d10xv3+d10xv1c1+v7`) | | | 0.63831 | | | **0.75394** | | | | 0.66173 / 0.09613 / 0.11639 PASS |
| — `uncapped` | 0.61687 (51.95%) | 0.61854 | | 0.75030 (65.40%) | 0.74748 | | 0.50298 | 0.58948 | 0.68606 | |
| — `cap_3.0` | 0.61812 (51.95%) | 0.61990 | | 0.75339 (65.80%) | 0.75317 | | 0.49656 (-0.00642*) | 0.56670 (-0.02277*) | 0.66579 (-0.02028*) | |
| — `cap_4.0` | 0.61676 (51.95%) | 0.61853 | | 0.75195 (65.60%) | 0.75218 | | 0.50056 (-0.00242) | 0.57589 (-0.01358) | 0.67519 (-0.01087*) | |
| — **`cap_5.0`** | 0.61671 (51.95%) | 0.61854 | | 0.75200 (65.60%) | 0.75018 | | **0.50349** (+0.00051) | 0.58578 (-0.00369) | 0.68574 (-0.00032) | |
| **`RC2-V21pf2-B`** (`v21pf2+d10xv3+d10xv1c1+v7`) | | | 0.63831 | | | **0.75394** | | | | 0.66176 / 0.09615 / 0.11639 PASS |
| — `uncapped` | 0.61612 (51.95%) | 0.61822 | | 0.74742 (65.00%) | 0.74648 | | **0.50620** | **0.60106** | **0.69857** | |
| — `cap_3.0` | 0.61812 (51.95%) | 0.61988 | | 0.75379 (66.00%) | 0.75289 | | 0.49631 (-0.00989*) | 0.56574 (-0.03532*) | 0.66462 (-0.03396*) | |
| — `cap_4.0` | 0.61676 (51.95%) | 0.61870 | | 0.75042 (65.40%) | 0.75190 | | 0.50003 (-0.00617*) | 0.57772 (-0.02334*) | 0.67470 (-0.02388*) | |
| — **`cap_5.0`** | 0.61616 (51.95%) | 0.61852 | | 0.74930 (65.20%) | 0.75023 | | 0.50517 (-0.00103) | 0.59687 (-0.00419) | 0.69181 (-0.00677) | |

*(Asterisk `*` denotes statistically significant 95% CI excluding 0 under 5,000-draw paired family-cluster bootstrap vs uncapped on W1.)*

### 3. Solo Models & Spike Audit Under `C1PeakFormer v3` + `library_open_v2` (406k)
- Even under `C1PeakFormer v3` (which produced only `5` pairs `>= 0.70` / `3` `>= 0.80` on H1 and `8` `>= 0.70` / `3` `>= 0.80` on NP500), running with `c1_min_prob=0.0` passed `404` (H1) and `794` (NP500) low-probability C1 rows alongside `71.8%` (H1) / `72.4%` (NP500) `SpecEmbed-ANN v1`-only Union RAG donors.
- Result: ALL 6 models still fired `87.5–100%` FP spikes (`delta = rag - norag > 5.0`), e.g.:
  - H1 `delta > 5`: `v21_c1rag` `1/34` (97.1% FP), `v21_pf2` `1/62` (98.4% FP; `>10`: `1/14`), `v19_c1rag` `1/33` (97.0% FP), `data10x_v3` `5/247` (98.0% FP).
  - NP500 `delta > 5`: `v21_c1rag` `0/72` (100% FP), `v21_pf2` `0/110` (100% FP; `>10`: `0/19`), `v19_c1rag` `0/78` (100% FP), `data10x_v3` `0/102` (100% FP).
  - Solo `v21_c1rag` H1 dropped `-0.02991` from RAG (`0.63807 NoRAG -> 0.60816 uncapped -> 0.61424 cap_5.0`); `v21_pf2` dropped `-0.03647` (`0.63829 -> 0.60182 -> 0.61316 cap_5.0`).

### 4. Diagnosis & GO / NO-GO for Sealed `H2` Gate
- **Prediction falsified (critical `W1 C1_175` check):** `rag_delta_cap=3.0` and `4.0` significantly clip genuine C1 exact-match wins on `W1 C1_175` (`-0.022*` to `-0.043*`) and `truth_IN_ca` (`-0.011*` to `-0.052*`). Only **`rag_delta_cap=5.0`** preserves real W1 C1 hits (`RC1 C1_175 +0.00292 NS`, `RC2-V21c1-B strict +0.00051 NS / tCA -0.00032 NS`), while still lifting NP500 `+0.00260` on `RC1` (`0.74975 -> 0.75235`).
- **GO / NO-GO Verdict:** **HOLD / NO-GO on promoting `v10-RC2` to the ONE-SHOT Sealed `H2` Gate.**
  - At C1-safe `rag_delta_cap=5.0`, **`RC1+Calib+PF3+ana_tan`** (`H1 0.62231`, `NP500 0.75235`, `W1 0.50083`, `SwapGuard 0.66474/0.09597/rho 0.11553 PASS`) still beats all three `RC2` arms on unsealed `H1` and `NP500` (`RC2-V21c1-B`: `H1 0.61671 [-0.00561 NS]`, `NP500 0.75200 [-0.00035 NS]`, `W1 0.50349`; `RC2-V21pf2-B`: `H1 0.61616`, `NP500 0.74930`, `W1 0.50517`).
  - **Why post-hoc capping alone is insufficient & exact next step:** A post-hoc logit cap cannot distinguish `+4..+8` true C1 hits on W1 from `+4..+8` FP spikes on H1/NP500. The fix must happen upstream of Stage-2b: (1) enable `c1_min_prob=0.70–0.80` (now implemented in `C1CandidateStore` & `V10NativeConfig`, cutting H1/NP500 active C1 rows by `99%` from `404->5` and `794->8`), (2) retrain Stage-2b on `C1PeakFormer v3` with calibrated `c1_gate_scale=8` (`stage2b-pf3-cal8`), and (3) replace `SpecEmbed-ANN v1` exact-mass-shortcut donors in Union RAG (e.g., `SpecEmbed-ANN v2` or pure Flash32) before promoting `v21` (`H1 NoRAG 0.63831 / NP500 NoRAG 0.75394 [66.80% T1]`) to sealed `H2`.
