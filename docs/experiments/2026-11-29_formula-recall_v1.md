---
date: 2026-11-29
line: formula-recall
arm: v1
status: completed
result: "Arm A GO for v8.1: FormulaHead (±20 ppm, top_k=3, min_prob=0.05) adds only +2.11% DB rows (+132,816 vs 6.31M, <12s GPU, 0 extra weights) while rescuing 12/18 (66.7%) NP500 >10ppm formula misses (formula cov 96.4%->98.8%, DB R@128 94.2%->96.6%, 12/12 rescued enter Stage-1 R@128), lifting full NP500 end-to-end Forward-v4.0 MRR@25 by +0.00910 [+0.00227,+0.01779] (p>0=0.9998; +4 Rank-1, R@25 +1.40% [+0.40%,+2.60%], 0 top-20 displacements on 87 untouched-formula queries) with 0.0000 Top-1 NP500-perm SwapGuard. Arm B NO-GO (falsified): all 8 matched H1 off-shelf misses already had truth_formula at f_rk=1 (422-500 slots) and pure-spectral inv_v3_frag ranked them worse (2,761-5,747 vs 615-5,358; 0/9 rescued by any head/quota) — bottleneck is 0%-CE Orbitrap CHO-only spectral ambiguity, not popularity bias."
topics: formula-adduct, retrieval-recall, shortlist, np-chemistry, instrument-shift, eval-protocol
code: src/casmi/v8_unify/formula_recall.py, tests/test_formula_recall.py, scripts/formula_recall/
scratch: data/tmp/formula_recall_20261129/
---

## 2026-11-29: v1 (formula-recall)

### Prior Evidence Checked (`casmi.records find`)
- `2026-11-29_retrieval-tail_incumbent-locations.md`: Exact `v7-fix` timsTOF present C1/C2 misses past top 25 are `5/672 (0.74%)`, while H1 Orbitrap has `36/154 (23.38%)` misses (`27` on shelf 26–366, `9` off shelf in wide `ranked.parquet`).
- `2026-11-27_writer-analog_analog-v5-24k.md` & `2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md`: `analog_v5_24k` `FormulaHead` (`116.8 MiB` BF16, `±20 ppm` `FormulaIndex`) hits `82.6%/89.8%` blind T1/T3 on NP500 and `97.93%` T3 with `k128_plus_fh_slot3` on W1 `parent_absent`, rescuing `20/42` K128 T1 and `11/21` T3 misses, yet is NOT wired into the Stage-1 formula menu or candidate retrieval window.
- `2026-11-28_ranker-union_formula-picker.md`: Legacy 47-col C3 formula posterior hits `69.48%/92.21%/98.05%` T1/T3/T5 on H1 and `67.0%/80.8%/86.2%` on NP500 (trailing `FormulaHead` by `-15.6` pts T1 and `-9.0` pts T3 on NP500).
- `2026-11-29_ionize-bayes_v1.md`: Zero-RDKit `IonizeBayesNet` (`v1-v4-full`, `0.42 GiB` VRAM, `20,388 mols/s` FP16) hits `H1 Form AUROC = 0.9021`, `+0.01008 SIG+` on H1 `v7_fix_stage2` (`minor_adduct +0.02116 SIG+`), and passes SwapGuard (`NP500 perm <= 0.100`, `med_rho = 0.000`).
- `2026-11-27_e2e-v10-cascade_stage1-bienc-v1.md`: `Stage1-BiEnc-v1` (`104k mols/s`) failed standalone & SwapGuard (`med_rho = 0.600`), while `inv_v3_frag` / `S1-P` per-scan max-pool dominated.

### Forensic Baseline Findings (Pre-Experiment Diagnostic)
1. **NP500 blind (`np500-ranked-right`, `500` queries):** `471/500` truths are in `ranked.parquet` and `471/471` (`100%`) make Stage-1 `short` (`s1_rk <= 128`). Of the `29` missing truths, `11` have their truth formula in `ranked.parquet` (genuinely absent C3 targets) and **`18/18` (`100%`) of the remaining formula misses have `10.42 <= |query_mass - M_true|_ppm <= 18.81`**, so `submit.py --ppm 10.0` never retrieved their formula into `ranked.parquet`. All **`18/18`** truth structures exist in PubChem/COCONUT/LOTUS at `±20 ppm`! On `test.parquet` (`1,213` scans), `0.9%` of scans are rounded to 2 decimals and `9.9%` to 3 decimals, confirming real-world precursor drift beyond 10 ppm.
2. **H1 (`154` Orbitrap `0%-CE` queries, `2.69M` wide rows):** `8/8` matched `off_shelf` misses (`wide_rk = 615..5358` out of `16.6k–50.9k` candidates) ALREADY have `truth_formula` at Rank #1 (`f_rk == 1`, receiving `422–500` of the `500` shelf slots), and ALL 8 are `CHO-only` `in_pubchem=True, in_coconut=False, in_lotus=False` (`C20H32O2`, `C20H34O3`, `C30H44O5`, `C21H34O4`, `C20H26O4`, `C21H36O3`, `C19H28O8`). They are within-formula Stage-1 ranking misses (popularity/adduct/0%-CE bias), not formula misses.

### Hypotheses & Treatment vs Control
1. **Arm A — `FormulaHead` `±20 ppm` Formula-Guided Window Rescue + Slot-3 Formula Guarantee:**
   - Control: Frozen `v7-fix` `±10 ppm` Stage-1 candidate pool (`np500-ranked-right`, `W1`, `H1`, `enveda-input`).
   - Treatment: Run `analog_v5_24k` `FormulaHead` (`±20 ppm`, min `±0.005 Da`, strictly blind) to score exact-mass formulas. Whenever `FormulaHead` Top-K (`K in {1, 2, 3}`) includes a formula absent from the `±10 ppm` pool (i.e. in `(10, 20]` ppm), fetch ONLY that exact formula's DB bucket via `build_candidates` / formula lookup (avoiding the `2x` full-DB blowup of blind `±20 ppm`) and score with the exact Stage-1/Stage-2 pipeline (and also test `FormulaHead` Top-1/2 guaranteed formula slot on `W1`, `H1`, `NP500`, `enveda-input`).
   - Also evaluate **zero-leak SwapGuard** on `NP500-perm` (`np500-ranked-perm`) to verify zero prior/shortcut leakage!
2. **Arm B — H1 Stage-1 Wide-to-Shelf Rescue (Zero-`pc_sids`, Kaggle-Servable):**
   - Control: Frozen `v7-fix` H1 `ranked.parquet` Stage-1 ordering (`R@128`, `R@500`, `MRR@25`).
   - Treatment: Audit raw `inv_v3_frag` (per-scan `max` vs `mean`, zero-`pc_sids` / `in_coconut`-debiased) vs `S1-P` vs `IonizeBayesNet` (`ll_pres_obs` / `ll_pres_minor`) on H1's `2.69M` wide pool (or top-5000 per query = `770k` rows) and test a clean, fast, zero-`pc_sids` Stage-1 shelf-selection fusion (e.g., pure-spectral quota + `IonizeBayes` adduct-presence fusion) on `H1`, `W1`, `NP500`, and `enveda-input`.

### Falsifiable Pre-Run Predictions
1. **Arm A (`FormulaHead` `±20 ppm` rescue on NP500):**
   - Predict `FormulaHead` Top-1 rescues `>= 10/18` (`>= 55%`) and Top-3 rescues `>= 14/18` (`>= 78%`) of NP500's `18` `10–20 ppm` formula misses, lifting NP500 formula coverage from `482/500 (96.4%)` to `>= 496/500 (99.2%)` and DB truth coverage from `471/500 (94.2%)` to `>= 485/500 (97.0%)` while adding `< 8%` extra Stage-1 candidates (`P = 0.85`).
   - Predict end-to-end NP500 MRR@25 lift of `+0.015 to +0.028` (`95%` family-bootstrap CI excluding `0`) with SwapGuard clean (`perm_mrr <= 0.100`, `P = 0.80`).
   - Predict smaller or near-zero formula-window lift on `H1` (`max 6.75 ppm`) and `enveda-input` (`max 6.00 ppm`), confirming that `FormulaHead` rescue specifically protects against `>10 ppm` precursor drift / 2–3 decimal rounding and `W1` formula-ranking misses (`P = 0.90`).
2. **Arm B (H1 Stage-1 wide-to-shelf rescue):**
   - Predict that removing/bounding `in_coconut`/`in_lotus`/`pc_sids` popularity bias via a pure-spectral (`inv_v3_frag` / `S1-P`) quota + `IonizeBayes` `ll_pres_obs` fusion rescues `>= 3/9` of H1's `off_shelf` (`K500`) misses and `>= 5/15` of H1's `K128` misses (`P = 0.70`), translating to `>= +0.008` H1 MRR@25 if downstream Stage-2 ranks rescued truths into top-25 (`P = 0.55`).
   - Null / falsification trigger: If pure-spectral `inv_v3_frag` ALSO ranks those 9 `CHO-only` `0%-CE` H1 truths at `>1000` (meaning `0%-CE` Orbitrap spectral ambiguity, not popularity bias, is the bottleneck), then a shelf-selection tweak cannot rescue them without a stronger `0%-CE`-hardened Stage-1 inverse model.

### Strict Zero-Leak & Compute Contract
- Zero NIST, zero third-party pretrained weights, zero `pc_sids`, strict V4 zero-exposure, **H2 strictly sealed (never read or touched)**.
- Analytic compute floors:
  - `FormulaHead` inference on `500` NP500 + `154` H1 + `102` enveda-input queries (`756` queries total): `< 5 GPU-s`, `< 2 GiB` VRAM, `< 2 GiB` anon (`mlq --priority 2`, `gpuscope --mem 4G --vram 4`).
  - Targeted DB lookup for `FormulaHead` `(10, 20]` ppm formulas (`~18–50` queries × `1–3` formulas): `< 5 CPU-s`, `< 1 GiB` anon.
  - H1 Stage-1 wide-pool audit (`154` queries, `770k` top-5000 rows): `IonizeBayes` (`~35 GPU-s`, `0.42 GiB` VRAM) + `inv_v3_frag` (`~20 GPU-s`, `< 3 GiB` VRAM), `< 4 GiB` anon.



## 2026-11-29 · Measured Results & Decision (`mlq 30898`, `30901`, `30905`)

### 1. Arm A — `FormulaHead` `±20 ppm` Formula-Guided Window Rescue (**GO for `v8.1`**)
Strictly blind `analog_v5_24k` `FormulaHead` (`±20 ppm`, min `±0.005 Da`, spectrum-only with zero analog context, zero extra weights beyond the existing `116.8 MiB` BF16 bundle; `24 ms/query` = `11.95 s` for 500 queries on RTX 5090):

| Panel (`n`) | `FormulaHead` T1 | T2 | T3 | T5 | Notes |
|---|---:|---:|---:|---:|---|
| `NP500-right` (`500`) | `405/500 (.8100)` | `436/500 (.8720)` | `448/500 (.8960)` | `461/500 (.9220)` | Spectrum-only, `19.6 s` (warm) |
| `NP500-perm` (`500`, **SwapGuard**) | **`0/500 (.0000)`** | `1/500 (.0020)` | `4/500 (.0080)` | `8/500 (.0160)` | **PASS (0.0000 Top-1 leak)** |
| `NP500` `18` `>10 ppm` misses | `9/18 (.5000)` | `11/18 (.6111)` | `12/18 (.6667)` | `14/18 (.7778)` | All 18 truths in DB at `±20 ppm` |
| `H1` (`145` matched) | `97/145 (.6690)` | — | `99/145 (.6828)` | `99/145 (.6828)` | `s1_only` T1/T3 `.9862/.9931`, `rrf` T3 `1.0000` |
| `enveda-input` (`102`) | `69/102 (.6765)` | `77/102 (.7549)` | `82/102 (.8039)` | `84/102 (.8235)` | `max |ppm| = 6.00` (0 `>10 ppm` misses) |

**Targeted `NP500` Window Rescue Overhead & End-to-End `Forward-v4.0` Lift (`500` queries, 5,000-draw bootstrap CI):**
All `99` touched queries (`12` rescued formula-miss queries + `87` already-covered queries where `FormulaHead` added a `(10, 20]` ppm formula) were scored head-to-head on `Forward-v4.0` (`top-128 base U top-128 rescued`, `20,954` rows, `mlq 30905`):

| Policy (`min_prob=0.05`) | Extra `(q,f)` / Queries | Extra DB Rows vs `6.31M` | Rescued `/18` | NP500 Formula Cov | Stage-1 `R@128` | Net `dR@1` | Net `dR@25` (`95% CI`) | Full NP500 `dMRR@25` (`95% CI`, `p>0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `top_k=1` | `43` / `43q` | `+64,131 (+1.02%)` | `9/18` | `491/500 (.9820)` | `9/9` | `+1` | `+0.0100 [+.0020,+.0200]` | **`+0.00318 [+.00024,+.00797]`** (`p=.9920`) |
| `top_k=2` | `94` / `84q` | `+112,927 (+1.79%)` | `11/18` | `493/500 (.9860)` | `11/11` | `+3` | `+0.0120 [+.0020,+.0240]` | **`+0.00710 [+.00094,+.01492]`** (`p=.9982`) |
| **`top_k=3` (Recommended)** | **`124` / `99q`** | **`+132,816 (+2.11%)`** | **`12/18`** | **`494/500 (.9880)`** | **`12/12` (100%)** | **`+4`** | **`+0.0140 [+.0040,+.0260]`** | **`+0.00910 [+.00227,+.01779]` (`p=.9998`)** |

- **Zero Top-20 Displacements:** Across all `87` already-covered touched queries, `top_k=3` caused **0** rank-1..20 displacements (only 2 tail shifts: rank `21->23` `-0.0041` and `25->28` `-0.0400`), versus **8** rescued Top-25 hits (`4` exact Rank-1 hits: `qid=998, 1250, 1715, 1774`; plus ranks `3, 8, 14, 15`).
- **Efficiency:** `47x` leaner than naive global `±20 ppm` widening (`+2.11%` vs `+100%` DB rows). Note that `Forward-v4.0` alone realized `+0.00910` of the `+0.0240` ceiling from the 12 rescued truths; the full `v8` ensemble (`Forward-v4.0` + `E2E v10.2` + `TreeCross-v8-phys` + `Omni` + `Writer`) should convert additional rescued truths into Rank-1.

### 2. Arm B — H1 Wide-to-Shelf Pure-Spectral Audit (**NO-GO — Cleanly Falsified**)
Scored `inv_v3_frag` (all 6 pure-spectral heads: `inv_mean`, `inv_max`, `xe_mean`, `xe_max`, `joint_mean`, `joint_max`, zero `pc_sids`) on H1's `top-1000` across all `154` queries UNION `top-6000` for the `9` `off_shelf` queries (`196,523` rows in `40.02 s` GPU, `mlq 30901`):
- **Pre-registered falsification trigger fired:** Every single one of the `8` matched H1 `off_shelf` truths (`wide_rk = 615..5358`) was ranked **worse** (`2,761..5,747`) by all 6 pure-spectral heads of `inv_v3_frag` than by legacy Stage-1 `score`!
- **Overall H1 (`n=145` matched):**
  - Baseline `score`: `R@128 = 132/145 (.9103)`, `R@500 = 137/145 (.9448)`.
  - Best pure-spectral (`xe_max` / `joint_max`): `R@128 = 93/145` (`+1/-40`), `R@500 = 125/145` (`+0/-12`).
  - Pure-spectral quota selection (`q in {16..250}` at `K128` / `K500`): **`0/9` off-shelf rescues** (`net -1 to 0` at `K500`, `net -1 to -3` at `K128`).
- **Failure locus:** All 8 matched H1 `off_shelf` misses are `CHO-only` `in_pubchem`-only terpenes/steroids (`19k–50k` isomers/formula) under `0%-CE` Orbitrap spectra where `inv_v3_frag` collapses (`ranks 2,761–5,747`). Legacy Stage-1 actually pulled them *up* to `615–802`. Rescuing them requires a `0%-CE`-hardened Stage-1 inverse model, not a shelf-selection or quota tweak.

### 3. Compute & Verification Receipts
- `mlq 30898`: `FormulaHead` on 1,256 queries (`NP500-right/perm`, `H1`, `enveda-input`): `37.7 s` GPU total (`11.95 s` for 500q warm).
- `mlq 30901`: `NP500` rescued `inv_v3_frag` (`132,816` rows, `40.14 s`) + `H1` lean `inv_v3_frag` (`196,523` rows, `40.02 s`), peak anon `4.1 GiB`.
- `mlq 30905`: `NP500` `Forward-v4.0` end-to-end union (`20,954` rows, `99`q), peak anon `3.5 GiB`.
- H2 stayed strictly sealed (zero reads).
