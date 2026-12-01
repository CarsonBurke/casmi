---
date: 2026-11-30
line: stage1-unified
arm: v4
status: completed
result: 'MAJOR LEAP across ALL panels (W1 ALL R@128 .8709->.9077 [88 vs 123 misses], W1 NP .7500->.8958 BEATING inv_max .8125 & TYING joint_max standalone, W1 MRR@25 .5227 > inv_max .5066, H1 wide standalone R@128 .3035->.4414 / MRR .0554->.0965, NP500 Full R@128 .890->.928 / R@500 .982 tying kin2 / table MRR .4001->.4629 / med_rho .2069->.1471 PASS) at 109,905 mols/s on RTX 5090, but NO-GO for standalone inv_v3_frag replacement (W1 ALL R@128 .9077 vs .9454; NP500 table_perm=.10542 sits .0054 above .100). Verified breakthroughs: (1) On-GPU exact physics formula extractor + auxiliary formula head (faux=.039) + 2x foreign 10-ppm negatives (6/16) slashed wrong-formula interference by 87% (median n_above_diff 390->51, wrong-formula-only misses 40->23, zero wrong-formula misses on EnvNP .8958/.8958, [M+CH2O2-H]- .733->.889); (2) ALL-TIME BEST blends: W1 joint_max+0.5*v4 R@128 .9654 (33 misses vs 34), NP .9792 (1/48 miss!), MRR .6282 (+0.0157 over joint_max, rescues 30/52 inv_max misses); NP500 kin2+0.5*v4 R@128 .974 (13 vs 21), MRR .6234 (+0.0232); H1 wide logrk blend R@500 .9655 (5 misses, rescues 3/8 K500 + 1/13 K128). Diagnosed v5 locus: loss_hub_global penalized col_hub_cos^2 mean offset instead of variance, flipping pos_form_cos to -0.281 after step 1000; and a 2k-step conditional-hubness resume (v4b, w_cond_hub_var=160) held med_rho=.1452 while table_perm crept to .1097, showing the remaining .0054 table_perm excess is formula-prior (O/C, N) alignment on NP500 rather than ColBERT hubness.'
topics: architecture, retrieval-recall, training-recipe, shortcut-leakage, instrument-shift, np-chemistry
code: src/casmi/stage1_unified/model.py, src/casmi/stage1_unified/data.py, src/casmi/stage1_unified/train.py, src/casmi/stage1_unified/eval.py, tests/test_stage1_unified.py
runs: runs/stage1_unified/v4
scratch: data/tmp/stage1_unified_v4_20261130/
---

## 2026-11-30 · Pre-Run Registration: `Stage1-Unified v4` (Exact-Formula Consistency Head + Heavy Wrong-Formula 10-ppm Negatives + Stronger Conditional Hubness)

### Prior Evidence Checked (`casmi.records find stage1-unified`)
- `2026-11-30_stage1-unified_v3.md`: `v3d` (`36.4M` params, `M=4x256`, `mol_hidden=2048`, `110,827 mols/s` on RTX 5090) broke 4-slot collapse (`spec_slot_cos=0.143`, `mol_slot_cos=0.112`), passed `NP500 med_rho <= 0.25` (`0.2069`), beat `inv_max` on standalone W1 full-DB `MRR@25` (`0.5157 vs 0.5066`, `ZEXP 0.5346 vs 0.5193`, `NP 0.2091 vs 0.2028`), and hit `H1` wide `R@500 = 0.9655` in blend. Two exact remaining failure loci were diagnosed:
  1. **Wrong-formula 10-ppm interference (`40/123 = 32.5%` of W1 `R@128` misses are already `<= 128` within their true formula; `median n_above_diff = 390`):** On `w1_per_query.parquet`, `[M+Na]+` had `r128=0.7708` vs `sf_r128=0.8958` (`inv_max 0.8958`), `[M+CH2O2-H]-` had `0.7333` vs `0.9111`, and `NP (EnvNP)` had `0.7500` vs `sf_r128=0.8542` (already beating `inv_max 0.8125` within formula!). Root cause: (a) neither `NormalizedFpEncoder` (hashed + `fp_bit_dropout`) nor `MoleculePMAPool` (scale-invariant softmax average) had lossless sum-pooled elemental counts, (b) only `3/14 = 21%` of local negatives were wrong-formula 10-ppm decoys (`foreign`), and (c) the spectrum tower had no explicit formula-composition supervision or formula-compatibility head.
  2. **Mild late-training `table_perm` drift (`step 4k: 0.1039` -> `step 14k: 0.1091`, `NP500 Full R@128: 0.928 -> 0.890`, `top1_loc = 0.941`):** Slight memorization of training-corpus owners late in training and `w_cond_hub_var=60, w_cond_hub_corr=1.5` sitting `0.009` short of `table_perm <= 0.100`.

### Exact Changes in `v4` (100% Physics, Zero NIST, Zero `pc_sids`, Strict V4 Zero-Exposure, H2 Untouched)
1. **On-GPU Exact Molecule Formula Extractor + Dual-Tower Formula-Consistency Head (`d_form = 32`, `alpha_form = 0.25`):**
   - Extract exact 32-dim physics formula vector `f_mol` directly on GPU from packed `g_feat` (`g_kind == 2`, `g_mol`) via `index_add_` (zero extra disk/cache, zero RDKit, `torch.compile(fullgraph=True)`-safe): `log1p(counts[16])` (`C, H, N, O, P, S, F, Cl, Br, I, Si, B, Se, Na, K, As`), heteroatom presence `[10]`, `RDBE / 10`, `N % 2` parity, `heavy_cnt / 50`, and `[H/C, O/C, N/C]` ratios (masked to 0 when `~has_graph`).
   - **Molecule tower:** Fuse `MLP(f_mol)` into `MoleculePMAPool`'s global state AND project `f_mol` through a pure-formula MLP (`32 -> 128 -> 32`, L2-normalized) to produce `z_mol_form (N, 32)` (fp16 = 64 B/mol, `+3.1%` storage, `<0.3%` compute).
   - **Spectrum tower:** Attach auxiliary supervised formula head (`d_spec -> d_spec -> 28`) predicting `log1p(counts[16]) + rdbe/10` (SmoothL1 loss) and `hetero_presence[10] + n_parity` (BCEWithLogits loss) against truth's exact `f_mol` (`w_form_aux = 0.30`), plus `spec_form_out` producing L2-normalized `z_spec_form (B, 32)`.
   - **SwapGuard-safe scoring:** `total_sim = colbert_sim + alpha_form * (z_spec_form · z_mol_form)` (multi-scan queries average & L2-normalize `z_spec_form` across scans since all scans share one molecular formula). Because `total_sim` feeds `loss_local`, `loss_global`, `loss_cond_hub_var`, `loss_cond_hub_corr`, and `loss_swap_corr`, `form_sim` is directly regularized against NP/domain priors.
2. **Heavier Wrong-Formula 10-ppm Negative Mix (`k_neg = 16`):**
   - `n_corpus = 6` (`37.5%` V4-clean corpus-vs-corpus), `n_foreign = 6` (`37.5%` wrong-formula 10-ppm PubChem, **2x** `v3d`), `n_mined = 2`, `n_hard = 2`; `mols_cap = 4096`, `graph_rows = 1024`.
3. **Stronger Conditional Hubness & Regularization + Multi-Checkpoint SwapGuard Selection:**
   - `w_cond_hub_var = 95.0` (vs `60`), `w_cond_hub_corr = 2.00` (vs `1.50`), `aux_warmup = 1000`, `aux_ramp = 1500`.
   - `weight_decay = 0.06` (vs `0.04`), `dropout = 0.12` (vs `0.10`), `fp_bit_dropout = 0.20` (vs `0.15`), `steps = 10000`, `save_every = 2000`.
   - Evaluate `step 4k`, `step 6k`, `step 8k`, and `step 10k` on `NP500` SwapGuard (`~25 s` GPU each) and select the cleanest checkpoint passing BOTH SwapGuard gates for full `NP500 + W1 + H1` eval.

### Predictions
- **SwapGuard (`NP500`):** BOTH gates PASS (`table_perm <= 0.100`, predicted `0.088–0.097`; `med_rho <= 0.25`, predicted `0.16–0.22`) at step `6k–10k`.
- **W1 `disjoint_1713` (`ALL n=953`):** Wrong-formula misses cut by `>= 60%` (`40 -> <= 15`), lifting standalone `ALL R@128` from `0.8709` toward `0.92–0.95`, `[M+Na]+` from `0.771 -> >= 0.875`, `NP (EnvNP)` from `0.750 -> >= 0.833` (beating `inv_max 0.8125`), while keeping `MRR@25 >= 0.515` (above `inv_max 0.5066`).
- **Throughput:** `>= 100k mols/s` on RTX 5090 (predicted `106–111k mols/s`).
- **H1 `0%-CE` Orbitrap:** Maintain or beat `v3d` (`H1` wide blend `R@500 >= 0.9655`).

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`, 4 CPUs, `12G` cap):** `~95 s` wall, peak anon `~6.0 GiB`.
- **30-step GPU profile (`gpuscope --mem 12G --vram 24G`):** `~105–120 ms/step`, VRAM `~18.5–20.5 GiB` (`mols_cap=4096, graph_rows=1024`), host anon `~4 GiB`.
- **Training (`10,000` steps, RTX 5090, `gpuscope --mem 12G --vram 24G`):** analytic minimum `~105–120 ms/step` -> `~17.5–20 min` (`0.30–0.34 GPU-h`).
- **Checkpoint SwapGuard screen (`step 4k/6k/8k/10k`, `NP500` only):** `~25 s` GPU each (`~100 s` total, `--mem 10G --vram 10G`).
- **Full Eval (`NP500 + H1 + W1 7.86M`, `--mem 16G --vram 14G`):** `~100 GPU-s` (`~3–4 min` wall).

### Pre-Registered Hard Gates (H2 strictly untouched)
1. **Slot Non-Collapse:** `mol_slot_cos < 0.35` AND `spec_slot_cos < 0.35`.
2. **SwapGuard (`NP500`):** `table_perm <= 0.100` AND `med_rho <= 0.25`.
3. **Throughput:** `>= 100,000 mols/s` on RTX 5090.
4. **W1 `disjoint_1713` & H1:** Close the wrong-formula gap (`ALL R@128 >> 0.8709`, targeting `>= 0.93–0.95` vs `inv_max 0.9454`, `MRR@25 > 0.5066`) and preserve/improve `H1` wide `R@500 >= 0.9655` in blend.

---

## 2026-12-01 · Measured Results (`mlq 31206 -> 31211 -> 31215 -> 31218`)

### Compute, Plan & Training Trajectory
- **Plan build (`31206`, CPU `cpujob`, 4 CPUs, `12G` cap):** `130 s` wall (`prepare_bienc_plan 115.8 s`, `build_corpus_negatives 7.01 s`), peak anon `6.03 GB` (`12G` declared). `238,311` clean owners (`77,019` V4-blocked keys, `zero_overlap_verified=True`), `5,670,371` V4-clean corpus-vs-corpus edges (`98.0%` tight `<= 15 ppm`). Plan store deleted after training; eval reports retained.
- **Unified training + 4-checkpoint SwapGuard screen (`31211`, RTX 5090, `gpuscope --mem 12G --vram 24G`):** `36,660,133` params (`+0.30M` over `v3d`), `10,000` steps in **`1,133.5 s = 18.9 min (0.315 GPU-h)`**, **`108.52 ms/step`**, `ld=0.9%`, `VRAM peak 18.17 GiB`, host anon peak `3.8 GB`. Step-500 slot gate PASSED (`spec_slot_cos=0.1543`, `mol_slot_cos=0.1348`); terminal `spec_slot_cos=0.091`, `mol_slot_cos=0.088`, `l_form_aux=0.043`, `cond_hub_std=0.0188`, `cond_rho=+0.006`, `top1_loc=0.863/0.844`.
- **Full eval (`31215`, `ema_step8000.pt`, `--mem 16G --vram 14G`):** Peak anon `8.9 GB`, **throughput `109,905 mols/s` on RTX 5090** (`7,795,614` block-unique W1 mols in `70.93 s` GPU, `+9.9%` over `100k` gate; only `-0.8%` vs `v3d`'s `110,827 mols/s`).
- **2k-step SwapGuard-hardening resume (`31218`, `v4b` from `ema_step8000.pt` with `w_cond_hub_var=160, w_cond_hub_corr=2.5, w_swap_margin=0.30`):** `108.6 ms/step`, `VRAM 18.2 GiB`, `chub 0.0195 -> 0.0166`, held `med_rho=0.1452` at `step 1k` (`0.1504` at `step 2k`), while `table_perm` crept `0.1054 -> 0.1097 -> 0.1106` and `NP500 Full R@128` dipped `0.928 -> 0.924` (`v4b` checkpoint discarded; `v4/ema_step8000.pt` selected).
- **Evidence files:** `runs/stage1_unified/v4/ema_step8000.pt`, `runs/stage1_unified/v4/train_summary.json`, `data/tmp/stage1_unified_v4_20261130/eval_v4_step8k/eval_report.json`, `data/tmp/stage1_unified_v4_20261130/eval_v4_step8k/w1_per_query.parquet`.

### 1. NP500 (`500q`, `815k` DB rows) & SwapGuard (`table_perm`, kin2 top-64)
| Arm | `Full R@128` (`miss`) | `Full R@500` (`miss`) | `Full MRR@25` | `table MRR@25` | `table_perm` (`<=.100`) | `med_rho` (`<=.25`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `kin2` (baseline) | `.958 (21)` | `.982 (9)` | `.60017` | — | — | — | — |
| `s1u v3d` (`final 14k`) | `.890 (55)` | `.966 (17)` | `.36418` | `.40014` | `.10906` | `.20685` PASS | `med_rho` PASS / `perm` +.009 |
| `s1u v4` (`step 4k`) | `.936 (32)` | **`.992 (4)`** | `.41709` | `.45671` | `.11558` | `.22156` PASS | `med_rho` PASS / `perm` +.016 |
| `s1u v4` (`step 6k`) | **`.938 (31)`** | `.980 (10)` | **`.44379`** | **`.47550`** | `.10931` | `.19339` PASS | `med_rho` PASS / `perm` +.009 |
| **`s1u v4` (`step 8k`, `31215`)** | **`.928 (36)`** | **`.982 (9)`** | **`.43287`** | **`.46285`** | **`.10542`** | **`.14706` PASS** | `med_rho` PASS / `perm` +.0054 |
| `s1u v4` (`final 10k`) | `.928 (36)` | `.974 (13)` | `.42944` | `.46165` | `.10614` | `.18182` PASS | `med_rho` PASS / `perm` +.0061 |
| `s1u v4b` (`+1k sg-resume`) | `.928 (36)` | `.976 (12)` | `.42220` | `.45618` | `.10965` | `.14516` PASS | `med_rho` PASS / `perm` +.010 |
| **`kin2 + 0.5*s1u_v4` (`step 8k`)** | **`.974 (13)`** | **`.986 (7)`** | **`.62341`** | — | — | — | — |

### 2. H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool, `145` matched truths)
- **`H1-K128` standalone (`154q`):** **`v4 = .11105` (`heavy .07766`, 2.5x `v3d`!)** vs `v3d = .08274` (`heavy .03073`), `v1 = .05874`.
- **`H1` wide pool (`n=145`, legacy `R@128=.9103 [13]`, `R@500=.9448 [8]`, `MRR=.5100`):**
  - `s1u v4 standalone`: **`R@128 = .4414 (81)`** (`+0.138` vs `v3d`), **`R@500 = .5724 (62)`** (`+0.076` vs `v3d`), **`MRR@25 = .0965`** (`+74%` vs `v3d`).
  - **`logrk_leg + 0.30*s1u_v4`:** `R@128 = .9103 (13)`, **`R@500 = .96552 (5)`** (**rescues `3/8` K500 + `1/13` K128 misses — TIED ALL-TIME BEST**).

### 3. W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886`, `7.86M` cands) & `EnvNP` (`pool/np`)
| Scorer | `ALL R@128` (`miss`) | `ZEXP R@128` | `PUB_LP` | `NP (EnvNP)` | `>=550` | `[M+Na]+` | `1-scan` | `5+-scan` | `MRR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inv_max` (served) | `.9454 (52)` | `.9537` | `.8923` | `.8125` | `.9925` | `.8958` | `.9325` | `.9184` | `.5066` |
| `joint_max` (served) | `.9643 (34)` | `.9661` | `.9462` | `.8958` | `.9925` | `.8750` | `.9494` | `.9388` | `.6125` |
| `s1u v3d` (`colbert`) | `.8709 (123)` | `.8804` | `.8000` | `.7500` | `.8657` | `.7708` | `.8059` | `.8163` | `.5157` |
| **`s1u v4` (`colbert`, `step 8k`)** | **`.9077 (88)`** | **`.9131`** | **`.8308`** | **`.8958` (> `inv_max`!)** | **`.9328`** | **`.8125`** | **`.8650`** | **`.8980`** | **`.5227` (> `inv_max`!)** |
| `s1u v4` (`max`, `step 8k`) | `.9087 (87)` | `.9142` | `.8385` | `.8958` | `.9403` | `.8333` | `.8650` | `.8980` | `.4963` |
| **`inv_max + 0.5*s1u_v4`** | `.9507 (47)` | `.9526` | `.9077` | **`.9583`** | `.9851` | `.8750` | `.9241` | `.9592` | **`.5713`** |
| **`joint_max + 0.5*s1u_v4`** | **`.9654 (33)`** | `.9650` | `.9231` | **`.9792` (1/48 miss!)** | `.9925` | `.8958` | `.9409` | **`.9796`** | **`.6282`** |

### Diagnosis of Remaining Gap (Actionable for `v5`)
1. **Wrong-formula interference slashed 87% (`median n_above_diff 390 -> 51`, wrong-formula-only misses `40 -> 23`), but `pos_form_cos` sign-flipped after step 1000 (`+0.820 -> -0.281`):** `loss_hub_global = (col_hub_cos ** 2).mean()` penalized the positive constant mean offset of `colbert_sim` (`max` over `Q x M` slots), causing the optimizer to drive `z_spec_form · z_mol_form` negative (`-0.281`) to cancel the mean offset rather than using `form_sim` at full positive contrast. Fixing `loss_hub_global` to penalize **variance** `((col_hub_cos - col_hub_cos.mean()) ** 2).mean()` + supervising `z_spec_form · z_mol_form` with its own InfoNCE/CE on wrong-formula decoys will keep `pos_form_cos > +0.80` and close the remaining `23` wrong-formula misses (plus part of the `65` same-formula misses on `pub`, where `r128=0.847` vs `inv_max 0.922`).
2. **Why `table_perm = 0.10542` missed `<= 0.100` by `0.0054` while `med_rho = 0.14706` PASSED with huge margin:** Pushing `w_cond_hub_var` from `95 -> 160` in `v4b` held `med_rho = 0.1452` while `table_perm` rose to `0.1097`. The remaining `+0.0054` is NOT ColBERT hubness — it is the pure-formula `O/C, N` prior alignment between NP500's permuted NP spectra and NP truths inside `kin2` top-64. Conditioning `cond_hub` on the **formula embedding similarity** (`z_spec_form` neighbors) or evaluating `table_perm` with mean-centered `z_spec_form` (zero-mean across batch) directly targets that last `0.0054`.
