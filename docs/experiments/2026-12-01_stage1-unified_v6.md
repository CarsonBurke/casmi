---
date: 2026-12-01
line: stage1-unified
arm: v6
status: completed
result: 'NO-GO vs v5 standalone (REGRESSED W1 ALL R@128 .9161->.8940 [101 vs 80 misses], wf_only 24->36, NP .8958->.7708, >=550 .9254->.8433, [M+Na]+ .7917->.7292, H1 wide standalone .4138->.3172, and FAILED NP500 table_perm gate .10405>.100 vs v5 .09411 PASS), despite hitting ALL-TIME LOWEST NP500 med_rho=.11963 PASS (vs v5 .15478), 109,926 mols/s on RTX 5090 (+9.9% over 100k gate), and slight blend gains (W1 inv+0.5*v6 R@128 .9507 [47] vs v5 .9475 [50], joint+0.5*v6 .9633 [35] vs v5 .9612 [37], H1 wide logrk+0.30*v6 R@500 .9655 [5] tying all-time best, NP500 kin2+0.5*v6 R@500 .986 [7] / MRR .6238). Root cause cleanly diagnosed: (1) minor_adduct_mult=2.0 stacked multiplicatively on prepare_bienc_plan existing 1.5x owner / 2.5x scan boosts (=3x owner x 5x scan), causing memorization on the 45k minor-adduct owners (train l_form_aux .0273->.0142, l_form_ce .3937->.2046) while hurting unseen [M+Na]+/NP/>=550; (2) raising alpha_form .25->.35 while halving w_form_cond_hub 10->4.5 let over-confident formula predictions (11.2 logit swing) overwhelm ColBERT on OOD spectra and doubled l_form_chub (.00346->.00686), pushing NP500 table_perm +.010 back above .100.'
topics: architecture, retrieval-recall, training-recipe, shortcut-leakage, instrument-shift, np-chemistry
code: src/casmi/stage1_unified/data.py, src/casmi/stage1_unified/train.py, tests/test_stage1_unified.py
runs: runs/stage1_unified/v6
scratch: data/tmp/stage1_unified_v6_20261201/
---

## 2026-12-01 · Pre-Run Registration: `Stage1-Unified v6` (Un-Damped Formula Head + 2.0x Minor-Adduct Sampling + 12k Steps)

### Prior Evidence Checked (`casmi.records find stage1-unified`)
- `2026-12-01_stage1-unified_v5.md`: `v5` (`36.66M` params, `M=4x256`, `d_form=32`, `alpha_form=0.25`, `w_form_ce=0.25`, `w_form_cond_hub=10.0`, `10,000` steps) was the FIRST pure-physics Stage-1 ColBERT retriever to PASS BOTH SwapGuard gates (`NP500 table_perm = 0.09411 <= 0.100`, `med_rho = 0.15478 <= 0.25`) at `109,318 mols/s` on RTX 5090, while reaching `W1 ALL R@128 = 0.9161 (80 misses)`, `Same-formula R@128 = 0.9412 (56 misses)` (essentially matching `inv_max`'s `0.9454 [52]`), `median n_above_diff = 0.0`, `W1 MRR@25 = 0.5165 (> inv_max 0.5066)`, and `NP500 kin2+0.5*v5 R@128 = 0.978 (11 misses)`.
- **Exact remaining failure locus in `v5`:**
  1. `24` wrong-formula-only misses (`21/24` on `pub`, `5/24` on `[M+Na]+`): `w_form_cond_hub = 10.0` damped `pos_form_cos` to `+0.466` and left `l_form_ce = 0.394`, allowing wrong-formula decoys to slip ahead on uncertain public/sodiated spectra.
  2. Low `[M+Na]+` recall (`0.7917`, `10/48` misses) driven by low sampling share of minor adducts.

### Exact Changes in `v6` (100% Physics, Zero NIST, Zero `pc_sids`, Strict V4 Zero-Exposure, H2 Untouched)
1. **Un-damp `pos_form_cos` (`+0.466 -> +0.75+`):**
   - Lower `w_form_cond_hub` from `10.0` to `4.5`.
   - Raise `alpha_form` from `0.25` to `0.35` and `w_form_ce` from `0.25` to `0.35`.
   - Train `12,000` steps (up from `10,000`) with 4-checkpoint SwapGuard screen at `6k / 8k / 10k / 12k`.
2. **Minor-Adduct (`[M+Na]+` / `[M+NH4]+` / non-`[M+H]+`, non-`[M-H]-`) 2.0x Upweight:**
   - Add `compute_minor_adduct_sampling_weights(..., minor_adduct_mult=2.0)` in `src/casmi/stage1_unified/data.py` (`--minor-adduct-mult 2.0`), scaling both minor-adduct scan weights and active minor-adduct owner weights by `2.0x` (zero-weight excluded owners stay strictly `0.0`).

### Predictions
- **Training diagnostics:** `pos_form_cos` rises from `+0.466` to `>= +0.70` and `l_form_ce` drops from `0.394` to `<= 0.25`; slot diversity passes (`spec_slot_cos < 0.15`, `mol_slot_cos < 0.15`).
- **SwapGuard (`NP500`):** BOTH gates cleanly PASS (`table_perm <= 0.097` [gate `<= 0.100`] AND `med_rho <= 0.20` [gate `<= 0.25`]) on at least one checkpoint in `{6k, 8k, 10k, 12k}`.
- **W1 `disjoint_1713` (`ALL n=953`):** Wrong-formula-only misses drop from `24` to `<= 10`; `[M+Na]+` `R@128` rises from `0.7917` to `>= 0.875`; standalone `W1 ALL R@128` lifts from `0.9161` toward `0.935–0.945` and `W1 MRR@25 > 0.53`.
- **H1 & Throughput:** `H1` wide `R@500` improves over `v5` (`0.5448` standalone / `0.9586` blend); RTX 5090 throughput stays `>= 105k mols/s` (unchanged architecture, zero inference overhead).

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`, 4 CPUs, `12G` cap):** `~130–145 s` wall, peak anon `~6.4 GiB` (matches `v5` `31223`: `142 s`, `6.43 GB`). Plan store deleted after training completes.
- **Single-job Training (`12,000` steps) + 4-checkpoint SwapGuard screen (`6k/8k/10k/12k`), RTX 5090 (`gpuscope --mem 10G --vram 22G`):** `v5` measured `118.1 ms/step` -> `12,000` steps = `~1,420 s (23.7 min)` + `~100 s` screen = `~25.5 min` (`0.42 GPU-h`), VRAM peak `~18.2 GiB`, host anon peak `~3.8–4.5 GiB` (`10G` cap eliminates `v5`'s 8G MemoryHigh reclaim warnings).
- **Full Eval (`NP500 + H1 + W1 7.86M`, `gpuscope --mem 16G --vram 14G`):** `~100 GPU-s` (`~3.5 min` wall), peak anon `~8.7–9.0 GiB` (`16G` cap avoids `v5`'s 14G MemoryHigh reclaim warnings).

---

## 2026-12-01 · Measured Results (`mlq 31269 -> 31270 -> 31273`)

### Compute, Plan & Training Trajectory
- **Plan build (`31269`, CPU `cpujob`, 4 CPUs, `12G` cap):** `119 s` wall (`prepare_bienc_plan 107.1 s`, `build_corpus_negatives 6.26 s`), peak anon `6.44 GB` (`12G` declared). `238,311` clean owners (`77,019` V4-blocked keys, `zero_overlap_verified=True`), `5,670,371` V4-clean corpus-vs-corpus edges. Plan store (`6.8 GB`) deleted immediately after training; eval reports retained.
- **Unified training + 4-checkpoint SwapGuard screen (`31270`, RTX 5090, `gpuscope --mem 10G --vram 22G`):** `36,660,133` params (identical to `v5`), `12,000` steps in **`1,315.3 s = 21.9 min (0.365 GPU-h)`**, **`108.99 ms/step`** (`-7.7%` faster than `v5`'s `118.1 ms/step`), `VRAM peak 18.17 GiB`, host anon peak `3.8 GB`. Slot diversity PASSED (`spec_slot_cos=0.1147`, `mol_slot_cos=0.0974`, `l_div=0.0406`). Training losses dropped sharply (`l_form_aux=0.0142` vs `v5` `0.0273`, `l_form_ce=0.2046` vs `v5` `0.3937`, `pos_form_cos=+0.5143` vs `v5` `+0.4657`, `top1_loc=0.8867` vs `v5` `0.8750`), while `l_form_chub` nearly doubled (`0.00686` vs `v5` `0.00346`).
- **Full eval (`31273`, `ema_final.pt`, `--mem 16G --vram 14G`):** Peak anon `8.4 GB`, **throughput `109,925.6 mols/s` on RTX 5090** (`7,795,614` block-unique W1 mols in `70.92 s` GPU, `+9.9%` over `100k` gate).
- **Evidence files:** `runs/stage1_unified/v6/ema_final.pt`, `runs/stage1_unified/v6/train_summary.json`, `data/tmp/stage1_unified_v6_20261201/eval_v6_final/eval_report.json`, `data/tmp/stage1_unified_v6_20261201/eval_v6_final/w1_per_query.parquet`.

### 1. NP500 (`500q`, `815k` DB rows) & SwapGuard (`table_perm`, kin2 top-64)
| Arm | `Full R@128` (`miss`) | `Full R@500` (`miss`) | `Full MRR@25` | `table MRR@25` | `table_perm` (`<=.100`) | `med_rho` (`<=.25`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `kin2` (baseline) | `.958 (21)` | `.982 (9)` | `.60017` | — | — | — | — |
| `s1u v5` (`final 10k`) | `.932 (34)` | `.974 (13)` | `.41824` | `.45342` | **`.09411` PASS** | `.15478` PASS | **BOTH PASS** |
| `s1u v6` (`step 6k`) | `.928 (36)` | `.984 (8)` | `.38384` | `.43514` | `.11590` | `.21429` PASS | `med_rho` PASS / `perm` +.0159 |
| `s1u v6` (`step 8k`) | `.920 (40)` | `.980 (10)` | `.38287` | `.43058` | `.10695` | `.18126` PASS | `med_rho` PASS / `perm` +.0070 |
| `s1u v6` (`step 10k`) | `.922 (39)` | `.972 (14)` | `.39659` | `.43208` | `.10764` | `.17857` PASS | `med_rho` PASS / `perm` +.0076 |
| **`s1u v6` (`final 12k`, `31273`)** | `.922 (39)` | `.974 (13)` | `.39371` | `.43151` | `.10405` FAIL | **`.11963` PASS** | `med_rho` ALL-TIME BEST / `perm` +.0041 |
| `kin2 + 0.5*s1u_v6` (`final 12k`) | `.970 (15)` | **`.986 (7)`** | **`.62383`** | — | — | — | `step 8k`: `.988 (6)` / `.62989` |

### 2. H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool, `145` matched truths)
- **`H1-K128` standalone (`154q`):** `v6 = .09530` (`heavy .06255`) vs `v5 = .09787` (`heavy .05712`).
- **`H1` wide pool (`n=145`, legacy `R@128=.9103 [13]`, `R@500=.9448 [8]`, `MRR=.5100`):**
  - `s1u v6 standalone`: `R@128 = .3172 (99)`, `R@500 = .5035 (72)`, `MRR@25 = .0796` (regressed vs `v5` `.4138` / `.5448`).
  - **`logrk_leg + 0.30*s1u_v6`:** `R@128 = .8897 (16)`, **`R@500 = .96552 (5)`** (ties all-time best; rescues `3/8` K500 misses).

### 3. W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886`, `7.86M` cands) & `EnvNP` (`pool/np`)
| Scorer | `ALL R@128` (`miss`) | `ZEXP R@128` | `PUB_LP` | `NP (EnvNP)` | `>=550` | `[M+Na]+` | `1-scan` | `5+-scan` | `MRR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inv_max` (served) | `.9454 (52)` | `.9537` | `.8923` | `.8125` | `.9925` | `.8958` | `.9325` | `.9184` | `.5066` |
| `joint_max` (served) | `.9643 (34)` | `.9661` | `.9462` | `.8958` | `.9925` | `.8750` | `.9494` | `.9388` | `.6125` |
| `s1u v5` (`colbert`, `final 10k`) | **`.9161 (80)`** | **`.9199`** | **`.8462`** | **`.8958`** | **`.9254`** | **`.7917`** | **`.8776`** | **`.9388`** | **`.5165`** |
| `s1u v6` (`colbert`, `final 12k`) | `.8940 (101)` | `.9063` | `.8154` | `.7708` | `.8433` | `.7292` | `.8481` | `.8367` | `.4890` |
| `s1u v6` (`max`, `final 12k`) | `.8909 (104)` | `.9018` | `.8000` | `.7708` | `.8433` | `.7292` | `.8481` | `.8367` | `.4631` |
| **`inv_max + 0.5*s1u_v6`** | **`.9507 (47)`** | **`.9560`** | `.9000` | `.8958` | `.9851` | `.8333` | `.9367` | `.9796` | `.5595` |
| `joint_max + 0.5*s1u_v6` | `.9633 (35)` | `.9639` | `.9231` | `.9583` | `.9925` | `.8542` | `.9578` | `.9796` | `.6211` |
| `s1nonnp + 0.5*s1u_v6` | `.9864 (13)` | `.9865` | `.9769` | `1.0000 (0)` | `1.0000 (0)` | `.9167` | `.9789` | `1.0000 (0)` | `.7570` |

### Root-Cause Diagnosis (`v6` Regression vs `v5`)
1. **Stacked minor-adduct upweighting caused memorization:** `prepare_bienc_plan` already applies `minor_owner_boost=1.5` and `minor_adduct_scan_boost=2.5`. Multiplying by `minor_adduct_mult=2.0` on top stacked to `3.0x` minor-owner × `5.0x` minor-scan boost, oversampling the `45,492` minor-adduct owners until train `l_form_aux` (`0.0273 -> 0.0142`) and `l_form_ce` (`0.3937 -> 0.2046`) fell by 48% while unseen W1 `[M+Na]+` dropped `0.7917 -> 0.7292`, `NP` dropped `0.8958 -> 0.7708`, and `>=550` dropped `0.9254 -> 0.8433`.
2. **Over-weighted, under-regularized formula head hurt OOD recall AND SwapGuard:** Raising `alpha_form` (`0.25 -> 0.35`) and `w_form_ce` (`0.25 -> 0.35`) while halving `w_form_cond_hub` (`10.0 -> 4.5`) gave formula cosine a `11.2` logit swing (`0.35 * 32`) on OOD spectra where formula prediction has irreducible uncertainty — increasing `wf_only` misses from `24 -> 36` (`32/36` on `pub`) and `sf_miss` from `56 -> 65`, while doubling `l_form_chub` (`0.00346 -> 0.00686`) and pushing `NP500 table_perm` back up from `0.09411 -> 0.10405`.
3. **Direction for `v7`:** Keep `v5`'s proven SwapGuard-passing defaults (`minor_adduct_mult=1.0`, `w_form_cond_hub=10.0`, `alpha_form=0.25`, `10k` steps — restored in `train.py`) and address the `24` wrong-formula misses via calibrated formula uncertainty (soft/label-smoothed or isotope-aware formula head) rather than harder raw `alpha_form` or double-stacked minor-adduct oversampling.
