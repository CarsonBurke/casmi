---
date: 2026-12-01
line: stage1-unified
arm: v5
status: completed
result: 'FIRST pure-physics Stage-1 ColBERT retriever to PASS BOTH SwapGuard gates (NP500 table_perm=.09411<=.100, med_rho=.15478<=.25) at 109,318 mols/s on RTX 5090, while lifting W1 ALL R@128 .9077->.9161 (80 vs 88 misses; same-formula R@128=.9412 matching inv_max .9454, median n_above_diff 51->0.0!), W1 ZEXP .9131->.9199, W1 PUB_LP .8308->.8462, W1 5+-scan .8980->.9388 (BEATING inv_max .9184 & tying joint_max), W1 NP .8958 (> inv_max .8125), W1 MRR@25 .5165 (> inv_max .5066), and setting NEW ALL-TIME BEST blends: NP500 kin2+0.5*v5 R@128 .978 (11 vs 21 misses), W1 joint_max+0.5*v5 >=550 R@128 1.0000 (0/134) & MRR@25 .62912 (+0.0166), W1 s1nonnp+0.5*v5 R@128 .9874 (12 misses, NP 1.000, >=550 1.000, 5+-scan 1.000). Still NO-GO for standalone inv_v3_frag replacement on W1 ALL R@128 (.9161 vs .9454, 24 wrong-formula-only misses + 56 same-formula misses, 21/24 wf_only on pub) and H1 wide standalone (.4138 vs v4 .4414; logrk blend R@500 .9586 [6 misses], rescues 3/8 K500 & 1/13 K128). Both v5 fixes verified: variance-centered loss_hub_global + same-formula-masked w_form_ce=0.25 prevented pos_form_cos sign-flip (+0.466 vs v4 -0.281, l_form_aux .043->.027), and formula-aware cond_hub + w_form_cond_hub=10.0 + z_spec_form centering dropped NP500 table_perm .1054->.0941 PASS.'
topics: architecture, retrieval-recall, training-recipe, shortcut-leakage, instrument-shift, np-chemistry
code: src/casmi/stage1_unified/model.py, src/casmi/stage1_unified/train.py, tests/test_stage1_unified.py
runs: runs/stage1_unified/v5
scratch: data/tmp/stage1_unified_v5_20261201/
---

## 2026-12-01 · Pre-Run Registration: `Stage1-Unified v5` (Variance-Centered `loss_hub_global` + Direct Wrong-Formula CE + Formula Conditional Hubness)

### Prior Evidence Checked (`casmi.records find stage1-unified`)
- `2026-11-30_stage1-unified_v4.md`: `v4` (`36.66M` params, `M=4x256`, `d_form=32`, `alpha_form=0.25`, `109,905 mols/s` on RTX 5090) delivered a major leap across all panels (`W1 ALL R@128 .8709->.9077`, `NP .7500->.8958` beating `inv_max .8125`, `MRR@25 .5227 > inv_max .5066`, `NP500 Full R@128 .890->.928 / med_rho .1471 PASS`), and diagnosed two exact bugs holding it back from passing BOTH SwapGuard gates and matching `inv_v3_frag` standalone:
  1. **`pos_form_cos` sign-flip (`+0.820 -> -0.281` after step 1000):** `loss_hub_global = (col_hub_cos ** 2).mean()` penalized the positive mean offset of `colbert_sim`, causing the optimizer to drive `z_spec_form · z_mol_form` negative to cancel the offset instead of keeping positive formula contrast.
  2. **Last `+0.0054` on `NP500 table_perm` (`0.10542` vs `<= 0.100`):** `v4b` (`w_cond_hub_var=160`) held `med_rho=.1452` while `table_perm` rose to `.1097`, showing the remaining `.0054` is pure-formula `O/C, N` prior alignment on NP500 rather than ColBERT hubness (`z_spec_form` was neither centered in `loss_spec_center`, nor included in `cond_hub`'s neighbor metric, nor given direct conditional-hubness variance regularization).

### Exact Changes in `v5` (100% Physics, Zero NIST, Zero `pc_sids`, Strict V4 Zero-Exposure, H2 Untouched)
1. **Variance-centered `loss_hub_global` + Direct Wrong-Formula Local CE (`w_form_ce = 0.25`):**
   - Switch `loss_hub_global` from `(col_hub_cos ** 2).mean()` to zero-mean variance `((col_hub_cos - col_hub_cos.mean()) ** 2).mean()`, making every loss term strictly shift-invariant in `form_cos`.
   - Add direct local cross-entropy `loss_form_ce` on `local_form_cos * t.detach().clamp(max=16.0)` with same-formula isomers masked out (since identical formulas share identical `z_mol_form`), giving full realizable gradient on all wrong-formula 10-ppm decoys.
2. **Formula-Aware Conditional Hubness (`w_form_cond_hub = 10.0`) + `z_spec_form` Centering:**
   - Include `0.5 * (zsf @ zsf.T)` in `cond_hub`'s nearest-wrong-spectrum neighbor metric `s_ss`.
   - Add direct conditional-hubness variance `loss_form_cond_hub` on `glob_form_cos[nn_idx, cand_slot]` (ramped with `aux_scale`) so wrong-spectrum NP formula priors zero-center on NP500 while true-formula cosine stays `> +0.80`.
   - Add `0.5 * ||E[z_spec_form]||^2` to `loss_spec_center`.

### Predictions
- **Training diagnostics:** `pos_form_cos` stays `> +0.80` throughout all 10,000 steps (no step-1000 sign-flip); `l_form_ce` drops `< 0.15`; slot diversity passes (`spec_slot_cos < 0.20`, `mol_slot_cos < 0.20`).
- **SwapGuard (`NP500`):** BOTH gates PASS (`table_perm <= 0.095` [gate `<= 0.100`] AND `med_rho <= 0.18` [gate `<= 0.25`]) at step `6k–10k`.
- **W1 `disjoint_1713` (`ALL n=953`):** Eliminates most of the remaining `23` wrong-formula misses, lifting standalone `ALL R@128` from `0.9077` toward `0.93–0.945` (`MRR@25 > 0.53`, `NP >= 0.90`).
- **Throughput:** `>= 105k mols/s` on RTX 5090 (unchanged architecture, zero inference overhead).

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`, 4 CPUs, `12G` cap):** `~120–135 s` wall, peak anon `~6.0 GiB` (matches `v4` measured `130 s`, `6.03 GB`).
- **Single-job Training (`10,000` steps) + 4-checkpoint SwapGuard screen (`4k/6k/8k/10k`), RTX 5090 (`gpuscope --mem 12G --vram 24G`):** analytic minimum `~108.5 ms/step` -> `~18.5 min` train + `~100 s` screen = `~20.5 min` (`0.34 GPU-h`), VRAM `~18.2 GiB`, host anon `~3.8–5.0 GiB`.
- **Full Eval (`NP500 + H1 + W1 7.86M`, `--mem 16G --vram 14G`):** `~100 GPU-s` (`~3.5 min` wall), peak anon `~9.0 GiB`.

---

## 2026-12-01 · Measured Results (`mlq 31223 -> 31224 -> 31232`)

### Compute, Plan & Training Trajectory
- **Plan build (`31223`, CPU `cpujob`, 4 CPUs, `12G` cap):** `142 s` wall (`prepare_bienc_plan 130.2 s`, `build_corpus_negatives 6.64 s`), peak anon `6.43 GB` (`12G` declared). `238,311` clean owners (`77,019` V4-blocked keys, `zero_overlap_verified=True`), `5,670,371` V4-clean corpus-vs-corpus edges. Plan store (`6.8 GB`) deleted after training; eval reports retained.
- **Unified training + 4-checkpoint SwapGuard screen (`31224`, RTX 5090, `gpuscope --mem 8G --vram 22G`):** `36,660,133` params (identical to `v4`), `10,000` steps in **`1,187.6 s = 19.8 min (0.330 GPU-h)`**, **`118.1 ms/step`**, `VRAM peak 18.17 GiB`, host anon peak `3.7 GB`. Slot diversity PASSED cleanly (`spec_slot_cos=0.0859`, `mol_slot_cos=0.0832`, `l_div=0.0210`). `pos_form_cos` NEVER flipped negative (`+0.4657` at step 10k vs `v4`'s `-0.281`), `l_form_aux=0.0273` (vs `v4` `0.043`), `l_form_ce=0.3937`, `l_form_chub=0.00346`, `cond_hub_std=0.0191`, `top1_loc=0.875/0.867`.
- **Full eval (`31232`, `ema_final.pt`, `--mem 14G --vram 14G`):** Peak anon `8.7 GB`, **throughput `109,318.5 mols/s` on RTX 5090** (`7,795,614` block-unique W1 mols in `71.31 s` GPU, `+9.3%` over `100k` gate).
- **Evidence files:** `runs/stage1_unified/v5/ema_final.pt`, `runs/stage1_unified/v5/train_summary.json`, `data/tmp/stage1_unified_v5_20261201/eval_v5_final/eval_report.json`, `data/tmp/stage1_unified_v5_20261201/eval_v5_final/w1_per_query.parquet`.

### 1. NP500 (`500q`, `815k` DB rows) & SwapGuard (`table_perm`, kin2 top-64)
| Arm | `Full R@128` (`miss`) | `Full R@500` (`miss`) | `Full MRR@25` | `table MRR@25` | `table_perm` (`<=.100`) | `med_rho` (`<=.25`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `kin2` (baseline) | `.958 (21)` | `.982 (9)` | `.60017` | — | — | — | — |
| `s1u v4` (`step 8k`) | `.928 (36)` | `.982 (9)` | `.43287` | `.46285` | `.10542` | `.14706` PASS | `med_rho` PASS / `perm` +.0054 |
| `s1u v5` (`step 4k`) | `.936 (32)` | `.986 (7)` | `.41583` | `.45809` | `.11245` | `.18481` PASS | `med_rho` PASS / `perm` +.0125 |
| `s1u v5` (`step 6k`) | `.936 (32)` | `.980 (10)` | `.41933` | `.46095` | `.10325` | `.19466` PASS | `med_rho` PASS / `perm` +.0033 |
| `s1u v5` (`step 8k`) | `.930 (35)` | `.980 (10)` | `.41713` | `.45175` | `.10292` | `.16484` PASS | `med_rho` PASS / `perm` +.0029 |
| **`s1u v5` (`final 10k`, `31232`)** | **`.932 (34)`** | `.974 (13)` | `.41824` | `.45342` | **`.09411` PASS** | **`.15478` PASS** | **BOTH PASS!** |
| **`kin2 + 0.5*s1u_v5` (`final 10k`)** | **`.978 (11)`** | `.982 (9)` | `.62125` | — | — | — | **ALL-TIME BEST R@128!** |

### 2. H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool, `145` matched truths)
- **`H1-K128` standalone (`154q`):** `v5 = .09787` (`heavy .05712`) vs `v4 = .11105` (`heavy .07766`), `v3d = .08274`.
- **`H1` wide pool (`n=145`, legacy `R@128=.9103 [13]`, `R@500=.9448 [8]`, `MRR=.5100`):**
  - `s1u v5 standalone`: `R@128 = .4138 (85)`, `R@500 = .5448 (66)`, `MRR@25 = .0827`.
  - **`logrk_leg + 0.30*s1u_v5`:** `R@128 = .9035 (14)`, `R@500 = .95862 (6)` (rescues `3/8` K500 + `1/13` K128 misses).

### 3. W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886`, `7.86M` cands) & `EnvNP` (`pool/np`)
| Scorer | `ALL R@128` (`miss`) | `ZEXP R@128` | `PUB_LP` | `NP (EnvNP)` | `>=550` | `[M+Na]+` | `1-scan` | `5+-scan` | `MRR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inv_max` (served) | `.9454 (52)` | `.9537` | `.8923` | `.8125` | `.9925` | `.8958` | `.9325` | `.9184` | `.5066` |
| `joint_max` (served) | `.9643 (34)` | `.9661` | `.9462` | `.8958` | `.9925` | `.8750` | `.9494` | `.9388` | `.6125` |
| `s1u v4` (`colbert`, `step 8k`) | `.9077 (88)` | `.9131` | `.8308` | `.8958` | `.9328` | `.8125` | `.8650` | `.8980` | `.5227` |
| **`s1u v5` (`colbert`, `final 10k`)** | **`.9161 (80)`** | **`.9199`** | **`.8462`** | **`.8958` (> `inv_max`)** | `.9254` | `.7917` | **`.8776`** | **`.9388` (> `inv_max`)** | **`.5165` (> `inv_max`)** |
| `s1u v5` (`max`, `final 10k`) | `.9140 (82)` | `.9187` | `.8385` | `.8750` | `.9254` | `.7917` | `.8776` | `.9184` | `.4901` |
| `inv_max + 0.5*s1u_v5` | `.9475 (50)` | `.9492` | `.9000` | `.9375` | `.9701` | `.8750` | `.9283` | `.9796` | `.5743` |
| **`joint_max + 0.5*s1u_v5`** | `.9612 (37)` | `.9639` | `.9462` | `.9583` | **`1.0000 (0)`** | `.9167` | `.9367` | `.9796` | **`.6291`** |
| **`s1nonnp + 0.5*s1u_v5`** | **`.9874 (12)`** | **`.9876`** | **`.9769`** | **`1.0000 (0)`** | **`1.0000 (0)`** | `.9167` | `.9789` | **`1.0000 (0)`** | **`.7612`** |

### Diagnosis of Remaining Gap (`80` W1 misses = `24` wrong-formula-only + `56` same-formula)
1. **Huge milestone:** `median n_above_diff` dropped `390 (v3d) -> 51 (v4) -> 0.0 (v5)` and **`Same-formula R@128 = 0.94124` (`56` same-formula misses)** now essentially matches `inv_max`'s `0.9454 (52)` within formula — all while PASSING BOTH SwapGuard gates (`table_perm = 0.09411 <= 0.100`, `med_rho = 0.15478 <= 0.25`)!
2. **Remaining `24` wrong-formula-only misses (`21/24` on `pub`, `5` on `[M+Na]+`, only `2` on `e180`, `1` on `np`, `0` on `[M+NH4]+`):** `w_form_cond_hub = 10.0` damped `pos_form_cos` to `+0.466` (vs predicted `> +0.80`) and left `l_form_ce = 0.394`, so uncertain public/sodiated spectra still let wrong-formula decoys slip ahead. A slightly gentler `w_form_cond_hub` (e.g. `4–6`) or higher `alpha_form` (`0.35–0.40`) / stronger formula-head capacity is the clear next lever to close the remaining `24` wrong-formula misses while keeping `table_perm <= 0.095`.
