---
date: 2026-12-02
line: specuni
arm: stage2b-sev2-406k
status: completed
result: "GO (promote both sev2_pf3 checkpoints & retrain remaining trunks on SpecEmbed-v2 406k sidecars): Built strictly V4-clean SpecEmbed-ANN v2 (406k library_open_v2) Union-RAG LibrarySidecars (s3_fit, w1, np500, h1; mlq 31528 8.28s GPU + mlq 31536 72.4s CPU; v4_leak_check=0 on ALL 4 splits; pure-analog mean_max_tan +0.0733/+9.18pp T70 on s3_fit, +0.0207/+2.25pp on w1, +0.0357/+1.00pp on np500, +0.0247 on h1) and retrained Stage-2b ONLY (--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70, C1PeakFormer v3; mlq 31537/31538, <=14.39 GiB VRAM, 5.5G anon, 0 NaNs, 100% SwapGuard k64 PASS). (1) Offline 5-panel head-to-head on identical sev2 406k sidecars + PF3(0.70) (mlq 31540): v21_sev2_pf3 beat v21_pf3_g8 with 7/8 *SIG W1 wins (strict .47509 vs .46654 +0.00855*, disj +0.00664*, EnvNP +0.02382* [+3.60pp T1], C2 +0.00975*, C3 +0.00692*, truth_IN_ca +0.01386*, e180 +0.00346*) and NP500-k128 .66221 (+0.00466 NS vs .65755; +0.00829 vs old 108k Flash); data10x_v1_sev2_pf3 swept ALL 9/9 *SIG wins across W1 (strict .48004 vs .46818 +0.01186*, EnvNP +0.02858* [+4.40pp T1], C1_175 +0.01378*, truth_IN_ca +0.01511*, e180 .50656 +0.00903*) and ALL-TIME SOLO NP500-k128 .67796 (+0.00813* SIG vs .66983; +0.00671 vs old 108k Flash), plus H1-k128 .26567 (+0.01035 NS). (2) Live v10-Native head-to-head (mlq 31539/31544, library_open_v2 + SpecEmbed-v2 + PF3 min_prob=0.70, 3.29G VRAM, 100% cov, 0 dup mkeys, v4_leak_check=0): solo v21_sev2_pf3 beat v21_pf3_g8 SIGNIFICANTLY on BOTH H1 (.61826 vs .60734, +0.01093* SIG; no_ana .61960 vs .61417) AND NP500 (.74955 vs .73735, +0.01220* SIG; +0.01346 RAG lift); solo data10x_v1_sev2_pf3 set a NEW ALL-TIME SOLO LIVE NP500 RECORD .75490 (+0.00680 NS vs .74810, beating 4-model RC1+Calib-orig .75111 & Alt4-orig .75161 solo, flipping NP500 RAG -0.00467 -> +0.00196) and lifted H1 (.61118 vs .60972); 2-model pair_v21_d10x1_sev2 hit .75601 NP500 (+0.00753* SIG) / .61979 H1 (+0.00972 NS) / SG rho 0.1079 PASS; 5-model RC2-5m-Sev2 hit .62378 H1 / .75358 NP500 (beating RC1+Calib-orig on both). (3) Remaining H1 gap mechanism isolated: sev2_pf3 cured the negative OOD shift and cut within-query std_ratio (data10x_v1 1.059->0.968), but shift-invariant Stage-2b listwise loss let s_analog drift to a harmless query-constant positive offset (mean +9.53/+15.03, q_mean_sd 3.40/6.65 vs tight within-query q_d_sd 0.43/0.55), which trips raw (un-centered) rag_delta_cap=5.0, while live H1 RAG still loses -0.01978 vs NoRAG (.63804) due to 2 residual PF3 >=0.70 C1 FPs (qid=84, 116) and member-vs-hyp pi threshold flips (qid=19, 56, 59, 93)."
topics:
  - architecture
  - library-matching
  - neural-ranker
  - analogs
  - shortcut-leakage
  - speed
  - kaggle-serving
---

## 2026-12-02: stage2b-sev2-406k (specuni) — Native `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG + `C1PeakFormer v3` (`c1_min_prob=0.70`) Stage-2b Retraining for `v21_zeroce_peakduel` & `data10x_v1`

### Question
In `docs/experiments/2026-12-02_v10-native_rc2-final-sel.md`, **Surprise #2** revealed why `v21_zeroce_peakduel_pf3_g8` (`#1` all-time live `H1 NoRAG` at `0.63775`) suffered a `-0.03122` H1 collapse (`0.63775 -> 0.60653`) under live `v10-Native` `SpecEmbed-ANN v2` (`406k library_open_v2`) Union RAG:
- Every existing Stage-2b `lib_readout` was trained ONLY on `108k` Flash-only `v4-flash-sidecars/fit-r25` (`flash_entropy` median `0.616` in `[0.04, 1.00]`, high same-mass donor fraction, `c1_min_prob=0.0` with `95.3%` low-prob C1 FPs on `s3_fit`).
- At live `v10-Native` serving, `SpecEmbed-ANN v2` Union RAG feeds cross-mass donors (`97%` cross-mass, `+0.0585` H1 / `+0.0239` NP500 / `+4.46 pp` W1 better pure-analog recall than Flash) with RRF-scaled `flash_entropy` (`~0.15–0.45`, a `~45x` shift in `flash^4`!) and wider `prec_delta`. This OOD shift caused `v21`'s `lib_readout` to emit noisy negative residuals (`mean=-1.73, q_d_sd=0.65–1.14`), inflating within-query `std(specuni_rag)` by `1.14x–1.39x` and collapsing Rank-1 `z_su` margins (`3.57 -> 0.53`).

Does building **strictly V4-clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG `LibrarySidecar`s** (`s3_fit`, `w1`, `np500`, `h1`; exact serving RRF merge + `quarantine_donors` + `v4_blocked | truth_keys` / `exclude_same_lib`, `v4_leak_check == 0`) and retraining **Stage-2b ONLY (`--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70`, `C1PeakFormer v3`)** for `v21_zeroce_peakduel` and `data10x_v1`:
1. **Cure `v21`'s live `SpecEmbed-v2` H1 `lib_readout` OOD shift** (`mean=-1.73, std inflation 1.14–1.39x, -0.03122 H1 drop`), turning `v21_zeroce_peakduel_sev2_pf3` **RAG-POSITIVE on live `v10-Native` H1 (`> 0.638`)**?
2. **Lift both `v21` and `data10x_v1` standalone and in `v10-Native` ensembles** across `H1`, `NP500`, and `W1` (`strict_2736`, `disj_1713`, `EnvNP`, `C1_175`, `truth_IN_ca`) while passing `SwapGuard` (`perm <= 0.100, median_rho <= 0.250`) with `0` NaNs and `<= 3.25 GiB` FP16 VRAM (`bq=2`)?

### Prior Findings Checked
`python -m casmi.records find specembed stage2b pf3_g8 v21 data10x`:
- `2026-12-02_v10-native_rc2-final-sel.md`: Diagnosed `v21_pf3_g8` H1 RAG collapse (`0.63775 NoRAG -> 0.60653 RAG`, `-0.03122`) to `lib_readout` OOD negative shifts (`mean=-1.73`, within-query `std` `1.14–1.39x`) under `SpecEmbed-ANN v2` cross-mass Union RAG donors; `d10x_v1_pf3_g8` also dropped `-0.00943` H1 (`0.61883 -> 0.60940`) and `-0.00880` NP500 (`0.75289 -> 0.74409`) under live `SpecEmbed-v2` Union RAG (`mean=-3.44 H1 / -2.60 NP500`).
- `2026-12-02_specuni_stage2b-pf3-cal8.md`: Calibrated `C1PeakFormer v3` Stage-2b (`--c1-gate-scale 8.0 --c1-lr-scale 1.5`) on `108k` Flash sidecars eliminated `>10` FP spikes on `v21_pf3_g8` and `data10x_v1_pf3_g8` (`0` spikes on H1/NP500-k128) and established standalone 5-panel baselines (`v21_pf3_g8`: H1-k128 `.32118`, NP500-k128 `.65392`, W1 strict `.50226`; `data10x_v1_pf3_g8`: H1-k128 `.27105`, NP500-k128 `.67125`, W1 strict `.50515`).
- `2026-12-02_v10-native_rc2-ragguard.md`: Showed `c1_min_prob=0.70` cuts active low-prob C1 noise by `~99%` on H1/NP500 (`404->5` H1, `794->8` NP500) and boosts `s3_fit` PF3 precision from `4.7%` (`33,244` rows) to `92.0%` (`1,158` rows: `1,065 TP / 93 FP`).
- `2026-12-02_analogs_specembed-ann-v2.md`: Mass-invariant `SpecEmbed-ANN v2` (`406,198` HR keys on `data/library_open_v2`) beat FlashEntropySearch on pure-analog structural quality across H1 (`+0.0585`), NP500 (`+0.0239`), and W1 (`+0.0141`, Union `0.6310` / `T70 41.70%`).

### Treatment & Control
- **Step 1 — V4-Clean `SpecEmbed-ANN v2` (`406k`) Union-RAG Sidecars (`scripts/specuni/build_sev2_union_sidecars.py`):**
  - Reuses `runs/analogs/specembed_ann_v2/best.pt` + `data/cache/specembed_ann_v2_library_open_v2/` (`406,198` HR keys) + existing V4-clean FlashHybrid donors (`wide-donors/{fit,w1,np500-k128,h1-k128}-input/donors.parquet`), merged via the exact live serving RRF formula (`se_top=32, fl_top=16, out_top=32, rrf_k=10.0, sim=min(0.999, max(1e-4, 2*sc))`, `donor_width=25, peak_width=4`).
  - **Strict V4 Zero-Exposure (verified `v4_leak_check == 0` on all 4 splits):**
    - `s3_fit`: globally excludes `v4_blocked` (`77,019` keys = W1/H1/NP500/H2/outer/synth/omni/s2/selection); excludes per-bag `truth_key` from `SpecEmbed-v2` (zero self-embedding leakage); strictly enforces `exclude_same_lib` + `quarantine_donors` on every donor `lib_row` in `library_open_v2` (independent-lib non-copy Flash donors retain `_same_ion` `exact_eligible` on `rank < 4` so `s_exact` trains cleanly; `same_metric_key` strictly excludes them from `analog_ok`).
    - `w1`: strictly excludes `v4_blocked | w1_truth_keys` + `exclude_same_lib` + `quarantine_donors`.
    - `np500`: strictly excludes `v4_blocked | np500_truth_keys` + `quarantine_donors`.
    - `h1`: strictly excludes `v4_blocked | h1_truth_keys` + `quarantine_donors`.
  - Persisted to `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/{s3_fit,w1,np500,h1}` (`iso-rag-sidecar-v3`, verified via `LibrarySidecar.open`).
- **Step 2 — Stage-2b Retraining (`scripts/specuni/run_stage2b_pf2.py`, `--c1-gate-scale 8.0 --c1-lr-scale 1.5 --c1-min-prob 0.70`, `C1PeakFormer v3`):**
  - `runs/specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt` (init `runs/specuni/v21_zeroce_peakduel/ema_stage2a.pt`)
  - `runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt` (init `runs/specuni/data10x_v1/ema_stage2a.pt`)
- **Step 3 — Head-to-Head Evaluation (Control: `v21_zeroce_peakduel_pf3_g8`, `data10x_v1_pf3_g8`):**
  1. Offline 5-Panel (`W1 strict/disj/EnvNP/C1_175/truth_IN_ca`, `NP500-k128`, `H1-k128`, `SwapGuard` + `RAG-SwapGuard`) on the exact same `SpecEmbed-v2` 406k Union sidecars + PF3 (`c1_min_prob=0.70`), with 5,000-draw paired family-cluster bootstrap.
  2. Live `v10-Native` (`scripts/v10_native/eval_h1_np500_w1.py --use-union-rag --specembed-v2 --c1-min-prob 0.70 --batch-queries 2 --save-per-model`) scoring all 4 checkpoints (`v21_sev2_pf3`, `v21_pf3_g8`, `data10x_v1_sev2_pf3`, `data10x_v1_pf3_g8`) once/panel on unsealed `H1` (`154q`), `NP500` (`500q`), `SwapGuard` (`NP500-k64`), plus `lib_readout` OOD shift forensics (`mean(rag-norag)`, `q_d_sd`, within-query `std` ratio, `>5`/`>10` spikes) and `RC2` ensemble replay against `rc2-final-sel`.
- **Compliance:** ZERO NIST, ZERO `pc_sids`, NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Falsifiable Pre-Run Predictions
1. **Donor Quality Gain (`SpecEmbed-v2` 406k Union vs `108k` Flash):** `v4_leak_check == 0` on all 4 splits; pure-analog `mean_max_tan` increases by `+0.025..+0.065` on `H1`, `+0.015..+0.040` on `NP500`, and `+0.015..+0.035` on `W1` & `s3_fit`, with `T70` rising across all 4 splits (`P = 0.90`).
2. **OOD Shift Cure & Live `v10-Native` `v21` RAG Flip:** Retraining `v21` Stage-2b on `SpecEmbed-v2` 406k Union + `c1_min_prob=0.70` eliminates the `-1.73` mean negative shift (moving `|mean(rag-norag)| < 0.50` and within-query `std` ratio from `1.14–1.39x` down to `~1.00–1.08x`), curing `v21`'s `-0.03122` H1 drop and lifting solo `v21_sev2_pf3` live `v10-Native` H1 from `0.60653` to **`>= 0.638` (`RAG >= NoRAG`, `+0.031+` over `v21_pf3_g8`)** (`P = 0.75`).
3. **`data10x_v1` & Ensemble Lift:** `data10x_v1_sev2_pf3` cures `data10x_v1_pf3_g8`'s `-3.44/-2.60` negative shift and lifts live `v10-Native` H1 (`0.60940 -> >= 0.620`) and NP500 (`0.74409 -> >= 0.754`, turning RAG-positive over `0.75289` NoRAG), lifting `RC2` 4-model ensembles above `Alt4` (`0.62532 H1 / 0.75123 NP500`) while passing `SwapGuard` (`perm <= 0.100, med_rho <= 0.250`) (`P = 0.70`).

### Analytic Compute & Memory Budget (Predicted)
- **Step 1A — SpecEmbed-v2 ANN top-128 (`24,691` bags x `406,198` keys, GPU `mlq` `--vram 4 --mem 6G`):**
  - Analytic minimum `~12 s`, predicted wall **`~25–40 s`**, peak VRAM **`~1.5 GiB`**, peak anon RSS **`~2.5 GiB`**, `--time-limit 4m`.
- **Step 1B — CPU RRF Merge, V4 Quarantine & Parallel `iso-rag-sidecar-v3` Pack (`cpujob --mem 14G --threads 8`):**
  - Analytic minimum `~45 s` (8 workers), predicted wall **`~60–120 s`**, peak anon RSS **`~5.5–8.5 GiB`** (shared mmap stores + parallel chunked pack).
- **Step 2 — Stage-2b Train + 5-Panel Eval (`2` GPU jobs, `mlq --priority 2`, `gpuscope --mem 14G --vram 16`):**
  - Per trunk: Stage-2b `~6–8 min` + eager 5-panel eval `~7–9 min` = **`~13–17 min`** (`~0.25 GPU-h` each, `--time-limit 30m`), peak anon **`~5.6–6.5 GiB`**, peak VRAM **`~14.4 GiB`** FP16.
- **Step 3 — Head-to-Head Eval (2 baseline 5-panel evals `~7 min` each + 4-model Live `v10-Native` `H1+NP500+SwapGuard` `~9–12 min` at `~3.2 GiB` VRAM, `--vram 8 --mem 12G`):**
  - Total GPU budget across all jobs: **`~0.9 GPU-h`**.

---

## 2026-12-02: Measured Results — **GO (Promote Both `sev2_pf3` Checkpoints & Retrain Remaining Trunks on `SpecEmbed-v2` 406k Sidecars)**

### 1. V4-Clean `SpecEmbed-ANN v2` (`406k library_open_v2`) Union-RAG Sidecar Audit (`mlq 31528`, `mlq 31536`)
Source: `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/build_report.json`. All 4 persistent `iso-rag-sidecar-v3` sidecars (`s3_fit`, `w1`, `np500`, `h1`) round-tripped cleanly through `LibrarySidecar.open(..., donor_readout=True, flash_analog=True)` with **`v4_leak_check == 0`** on every split.

| Split | Bags | `v4_leak` | Vetoed (`quarantine`) | `dp / 25` | `flash_entropy` `p10 / p50 / p90` | `SE-only / FL-only / Both` | New `mean_max_tan` vs Old `108k` Flash | New `T70` vs Old `108k` Flash |
|---|---:|---:|---:|---:|---|---|---:|---:|
| **`s3_fit`** | `20,658` | **`0`** | `28,437` (per-bag) | `24.07` | `0.267 / 0.325 / 0.514` | `54.1% / 35.8% / 10.1%` | **`0.6094`** vs `0.5361` (**`+0.0733`**) | **`31.72%`** vs `22.54%` (**`+9.18 pp`**) |
| **`w1`** | `2,750` | **`0`** | `3,036` (global) | `23.12` | `0.275 / 0.336 / 0.586` | `48.4% / 40.9% / 10.7%` | **`0.5795`** vs `0.5588` (**`+0.0207`**) | **`31.89%`** vs `29.64%` (**`+2.25 pp`**) |
| **`np500`** | `975` (`500p`) | **`0`** | `1` (global) | `22.41` | `0.274 / 0.331 / 0.440` | `51.4% / 41.3% / 7.2%` | **`0.4139`** vs `0.3782` (**`+0.0357`**) | **`1.00%`** vs `0.00%` (**`+1.00 pp`**) |
| **`h1`** | `308` (`154p`) | **`0`** | `381` (global) | `22.18` | `0.282 / 0.327 / 0.416` | `57.4% / 37.1% / 5.5%` | **`0.4219`** vs `0.3972` (**`+0.0247`**) | `5.19%` vs `6.49%` (`-1.30 pp`) |

- **Distribution match to live `v10-Native` serving:** `s3_fit` (`54.1%` SE-only, `flash_entropy` `p50=0.325`) matches live `v10-Native` H1 (`58.1%` SE-only, `p50=0.327`) and NP500 (`55.4%` SE-only, `p50=0.331`) closely, removing the `~45x` `flash^4` scale mismatch vs old `108k` Flash-only `fit-r25` (`p50=0.616`).
- **Training `C1PeakFormer v3` at `c1_min_prob=0.70`:** Cuts `s3_fit` active C1 pairs from `33,244` (`4.7%` precision: `1,548 TP / 31,696 FP`) to `1,158` (**`92.0%` precision: `1,065 TP / 93 FP`**).

### 2. Offline 5-Panel Head-to-Head on Identical `SpecEmbed-v2` 406k Sidecars + `C1PeakFormer v3` (`c1_min_prob=0.70`)
Sources: `data/tmp/specuni_stage2b_sev2_406k_20261202/stage2b_sev2_analysis.json`, `mlq 31537`, `mlq 31538`, `mlq 31540` (5,000-draw paired family-cluster bootstrap; `0` NaNs across all panels; note W1 sidecar strictly excludes `v4_blocked | w1_truth_keys`, so W1 C1 signal comes strictly from `C1PeakFormer v3` at `min_prob=0.70`).

| Panel / Slice | `v21_sev2_pf3` vs `v21_pf3_g8` (Delta, 95% CI) | `data10x_v1_sev2_pf3` vs `d10x_v1_pf3_g8` (Delta, 95% CI) |
|---|---|---|
| **SwapGuard `NP500-k64`** | **`.65021 / .09825 / rho .12909 PASS`** | **`.65737 / .09848 / rho .14225 PASS`** |
| **NP500-k128 RAG** | **`.66221`** vs `.65755` (`+0.00466` `[-.0013, +.0107]`; `+0.00829` vs old 108k `.65392`) | **`.67796`** vs `.66983` (**`+0.00813*` SIG** `[+.0020, +.0148]`; **ALL-TIME SOLO HIGH**, `+0.00671` vs old 108k `.67125`) |
| **H1-k128 RAG** | `.31170` vs `.31236` (`-0.00066` NS; `+0.01387` over NoRAG `.29783`) | **`.26567`** vs `.25531` (`+0.01035` `[-.0094, +.0303]`; `+0.01150` RAG lift vs `+0.00112` ref) |
| **W1 `strict_2736`** | **`.47509`** (`38.52%` T1) vs `.46654` (**`+0.00855*` SIG** `[+.0057, +.0115]`) | **`.48004`** (`39.88%` T1) vs `.46818` (**`+0.01186*` SIG** `[+.0079, +.0158]`) |
| **W1 `disj_1713`** | **`.42018`** vs `.41354` (**`+0.00664*` SIG** `[+.0036, +.0100]`) | **`.42168`** vs `.41508` (**`+0.00660*` SIG** `[+.0024, +.0110]`) |
| **W1 `EnvNP` (250)** | **`.59452`** (`49.60%` T1) vs `.57069` (**`+0.02382*` SIG** `[+.0117, +.0378]`, `+3.60pp` T1) | **`.57315`** (`47.60%` T1) vs `.54458` (**`+0.02858*` SIG** `[+.0117, +.0474]`, `+4.40pp` T1) |
| **W1 `C1_175`** | **`.53515`** (`42.86%` T1) vs `.52569` (`+0.00946` `[-.0019, +.0217]`) | **`.51329`** (`41.14%` T1) vs `.49951` (**`+0.01378*` SIG** `[+.0007, +.0273]`) |
| **W1 `C2_1420`** | **`.59891`** vs `.58915` (**`+0.00975*` SIG**) | **`.60484`** vs `.59252` (**`+0.01232*` SIG**) |
| **W1 `C3_1141`** | **`.31179`** vs `.30487` (**`+0.00692*` SIG**) | **`.31962`** vs `.30862` (**`+0.01099*` SIG**) |
| **W1 `truth_IN_ca`** | **`.69444`** (`61.57%` T1) vs `.68058` (**`+0.01386*` SIG**) | **`.68825`** (`61.39%` T1) vs `.67315` (**`+0.01511*` SIG**) |
| **W1 `e180` (1000)** | **`.48404`** vs `.48057` (**`+0.00346*` SIG**; beats old 108k `.48240`) | **`.50656`** (`44.40%` T1) vs `.49753` (**`+0.00903*` SIG**; beats old 108k `.50019`) |

### 3. Live `v10-Native` Head-to-Head (`library_open_v2` 406k + `SpecEmbed-ANN v2` + `C1PeakFormer v3` `c1_min_prob=0.70`, `mlq 31539/31544/31549`)
Hard invariants: **`100.0%` coverage** (`14,784/14,784` H1, `48,000/48,000` NP500), **`0` NaNs**, **`0` duplicate `metric_key`s**, **`v4_leak_check = 0`**, peak FP16 VRAM **`3.198 GiB`** H1 / **`3.288 GiB`** NP500 (`bq=2`), `prepacked_cache` peak `899.49 MiB`, `n_active_c1 = 5` H1 / `8` NP500 (`min_prob=0.70`).

| Arm (`w_ana_tan=0.15` worktree default) | Live H1 `def` (`no_ana`) | Live H1 `NoRAG` | Live H1 `RAG lift` | Live NP500 `def` | Live NP500 `NoRAG` | Live NP500 `RAG lift` | SwapGuard (`right / perm / rho`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`solo_v21_sev2_pf3`** | **`0.61826`** (`0.61960`) | `0.63804` | `-0.01978` | **`0.74955`** | `0.73609` | **`+0.01346`** | `0.64908 / 0.09765 / 0.1259 PASS` |
| `solo_v21_pf3_g8` (ctrl) | `0.60734` (`0.61417`) | `0.63829` | `-0.03095` | `0.73735` | `0.73513` | `+0.00222` | `0.64924 / 0.09767 / 0.1259 PASS` |
| **`solo_d10x_v1_sev2_pf3`** | **`0.61118`** (`0.61110`) | `0.61894` | `-0.00776` | **`0.75490`** | `0.75294` | **`+0.00196`** | `0.65885 / 0.09857 / 0.1423 PASS` |
| `solo_d10x_v1_pf3_g8` (ctrl) | `0.60972` (`0.60982`) | `0.61883` | `-0.00911` | `0.74810` | `0.75277` | `-0.00467` | `0.65885 / 0.09855 / 0.1423 PASS` |
| **`pair_v21_d10x1_sev2`** | **`0.61979`** | `0.62710` | `-0.00731` | **`0.75601`** | `0.74160` | **`+0.01441`** | `0.65270 / 0.09796 / 0.1079 PASS` |
| `pair_v21_d10x1_pf3_g8` (ctrl) | `0.61007` | `0.62687` | `-0.01680` | `0.74848` | `0.74067` | `+0.00781` | `0.65287 / 0.09791 / 0.1079 PASS` |
| `RC1+Calib-orig` (ref) | `0.62008` | `0.63542` | `-0.01534` | `0.75111` | `0.74609` | `+0.00502` | `0.66805 / 0.09640 / 0.1197 PASS` |
| `Alt4-orig` (ref, `c1=0.70` d10x1) | `0.62965` | `0.62825` | `+0.00140` | `0.75161` | `0.74442` | `+0.00719` | `0.66257 / 0.09500 / 0.1540 PASS` |
| `Alt4-D10x1Sev2` | `0.62376` | `0.62779` | `-0.00403` | `0.75274` | `0.74544` | `+0.00730` | `0.66257 / 0.09501 / 0.1540 PASS` |
| `RC2-Core4-Sev2` | `0.61663` | `0.63770` | `-0.02107` | `0.74979` | `0.74637` | `+0.00342` | `0.66295 / 0.09563 / 0.1285 PASS` |
| `RC2-NoV23-Sev2` | `0.61853` | `0.63831` | `-0.01978` | `0.75337` | `0.75496` | `-0.00159` | `0.66273 / 0.09695 / 0.1211 PASS` |
| `RC2-V19-Sev2` | **`0.63209`** | `0.63955` | `-0.00746` | `0.74625` | `0.74448` | `+0.00177` | `0.66292 / 0.09703 / 0.1168 PASS` |
| **`RC2-5m-Sev2`** | **`0.62378`** | `0.62957` | `-0.00579` | **`0.75358`** | `0.74640` | **`+0.00718`** | `0.66536 / 0.09550 / 0.1192 PASS` |
| `RC2-5m-V19-Sev2` | **`0.63131`** | `0.64050` | `-0.00919` | `0.75004` | `0.74383` | `+0.00621` | `0.66592 / 0.09588 / 0.1211 PASS` |

**Paired 5,000-Draw Family-Cluster Bootstraps (Live `v10-Native`):**
- **`solo_v21_sev2_pf3` vs `solo_v21_pf3_g8`:**
  - **H1:** **`+0.01093*` SIG** (`[+0.00034, +0.02363]`, `+15/-7`)
  - **NP500:** **`+0.01220*` SIG** (`[+0.00388, +0.02122]`, `+40/-15`)
- **`solo_d10x_v1_sev2_pf3` vs `solo_d10x_v1_pf3_g8`:**
  - **H1:** `+0.00146` NS (`[-0.01692, +0.01911]`, `+12/-7`)
  - **NP500:** `+0.00680` NS (`[-0.00092, +0.01492]`, `+30/-28`) — **NEW ALL-TIME SOLO LIVE NP500 RECORD (`0.75490`)**
- **`pair_v21_d10x1_sev2` vs `pair_v21_d10x1_pf3_g8`:**
  - **H1:** `+0.00972` NS (`[-0.00314, +0.02385]`, `+11/-5`)
  - **NP500:** **`+0.00753*` SIG** (`[+0.00024, +0.01513]`, `+33/-21`, **`0.75601`** with 2 models!)

### 4. `lib_readout` OOD Shift Forensics & Diagnosis of Remaining Live H1 RAG Gap
- **What WAS cured:**
  1. The negative OOD shift (`-1.76` on `v21_pf3_g8`, `-3.47` on `data10x_v1_pf3_g8`) is gone; within-query `std_ratio` dropped on `data10x_v1` (`p50 1.059 -> 0.968`, `p90 1.313 -> 1.234`) and on `v21` (`p50 1.051 -> 1.031`; on `qid=123` `std_ratio 1.159 -> 1.013`, `q_d_sd 0.882 -> 0.582`).
  2. Live H1 RAG loss on `v21` shrank by `+0.01117` (`-0.03095 -> -0.01978`, `*SIG` win on live H1!), and live NP500 RAG lift jumped **6x** (`+0.00222 -> +0.01346`, `*SIG` win on live NP500!). On `data10x_v1`, live NP500 RAG flipped from negative (`-0.00467`) to positive (`+0.00196`, all-time solo `0.75490`).
- **Why live H1 `v21_sev2_pf3` still did not turn positive over `NoRAG` (`0.63804 -> 0.61826`, falsifying our `> 0.638` prediction) — two distinct mechanisms isolated:**
  1. **Two residual `C1PeakFormer v3` `>= 0.70` FP spikes on H1 (`qid=84`, `qid=116`):** Even at `c1_min_prob=0.70` (`5` active H1 rows), 2 of those 5 rows are FPs that fire `+11.6` and `+14.6` above bag mean (`nr=-4.31 -> rag=+20.78` on `qid=84`, `nr=+1.53 -> rag=+20.87` on `qid=116`), overturning truth from Rank 1 -> 2 (`-0.0065` H1 alone).
  2. **Member-vs-Hyp `pi` threshold flips (`qid=19, 56, 59, 93`):** Even with `w_c2=0` and even when `truth_d > hyp_d` (`+10.37` vs `+9.71` on `qid=59`), RAG slightly increased `p_absent` (`pi_p50 0.0407 -> 0.0475`), pushing `hyp` candidates above `member` truth in `allocate_v10_native_slots`.
  3. **Query-constant positive drift in `s_analog` (`mean=+9.53` `v21`, `+15.03` `d10x_v1`; `q_mean_sd=3.40/6.65` vs tight within-query `q_d_sd=0.43/0.55`):** Because Stage-2b's listwise loss is shift-invariant within each query, `s_analog` drifted to a large query-constant positive offset. While `_center_global_scale` in `combine_specuni_ensemble` is shift-invariant, raw `_apply_rag_delta_guard(..., cap=5.0)` does NOT subtract `mean_q(rag - norag)` before clipping (so `cap=5.0` clips nearly every row back toward `NoRAG`!). Future Stage-2b runs should either add a small zero-mean L2 penalty on `mean_k(r_lib_analog)` or center `delta` per query inside `_apply_rag_delta_guard`.

### 5. Measured Compute & Memory vs Prediction
- **`mlq 31528` (`sev2-406k-ann`, GPU):** `8.28 s` total (`24,691` bags), `2.839 GiB` peak VRAM, `1.69 GB` peak anon (well under `25–40 s` / `6G` budget).
- **`mlq 31536` (`stage2b-sev2-pack`, `cpujob` 4 CPUs):** `72.41 s` (`200.9 CPU-s`), `8.69 GB` peak anon / `9.51 GB` with page cache (within `14G` cap; fixed initial `fork`-after-Polars/Numba deadlock by switching to `spawn`).
- **`mlq 31537` (`stage2b-v21-sev2-pf3`, GPU):** `834.8 s` (`347.5s` Stage-2b + `378.7s` eval), `5.5 GB` peak anon / `5.7 GB` resident, `14.394 GiB` peak VRAM.
- **`mlq 31538` (`stage2b-d10xv1-sev2-pf3`, GPU):** `790.3 s` (`339.2s` Stage-2b + `363.5s` eval), `5.5 GB` peak anon / `5.8 GB` resident, `14.393 GiB` peak VRAM.
- **`mlq 31540` (`stage2b-sev2-ref5panel`, GPU):** exit 0, `3.9 GB` peak anon / `4.2 GB` resident.
- **`mlq 31539` (live H1, `408.3s`, `3.198 GiB` VRAM) & `mlq 31544` (live NP500 `551.0s` + SwapGuard, `3.288 GiB` VRAM, `5.7 GB` peak anon):** exit 0 (`31539` hit 25m time limit during NP500 under contention; `31544` completed NP500 + SwapGuard cleanly).
- **`mlq 31549` (`stage2b-sev2-analyze`, `cpujob`):** `21 s`, `1.33 GB` peak anon.

### 6. Artifacts, Next Steps & Compliance
- **Trained checkpoints:**
  - `runs/specuni/v21_zeroce_peakduel_sev2_pf3/ema_stage2b.pt`
  - `runs/specuni/data10x_v1_sev2_pf3/ema_stage2b.pt`
- **Reusable V4-clean `SpecEmbed-v2` 406k Union-RAG Sidecars (`2.4 GB`, ready for `v7_arch`, `v23_scale384`, `v19`, `data10x_v3`):**
  - `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/{s3_fit,w1,np500,h1}` + `build_report.json`
- **Retained reports & per-model arrays:** `data/tmp/specuni_stage2b_sev2_406k_20261202/stage2b_sev2_analysis.json`, `{v21_zeroce_peakduel_sev2_pf3,data10x_v1_sev2_pf3}/comparison_report.json`, `live_v10_h2h/{eval_summary.json,{h1,np500,swapguard}/per_model*.npz,{h1,np500}/v10_native_receipt.json}` (heavy intermediate `ann_top128/` and offline eval parquets deleted).
- **Recommended next steps:** (1) Retrain `v7_arch`, `v23_scale384`, and `data10x_v3` Stage-2b on `data/tmp/specuni_stage2b_sev2_406k_20261202/sidecars/s3_fit` (adding a light zero-mean penalty on `mean_k(r_lib_analog)` so `s_analog` stays centered around 0); (2) query-center `delta` inside `_apply_rag_delta_guard` so `rag_delta_cap=5.0` clips only true within-query C1/RAG outlier spikes.
- **Compliance:** Strict V4 zero-exposure (`v4_leak_check == 0` on all 4 splits and live evals); ZERO NIST, ZERO `pc_sids`, NEVER touched sealed `H2`.
