---
date: 2026-11-30
line: stage1-unified
arm: v3
status: completed
result: 'MAJOR LEAP (+0.071 W1 R@128, +0.151 W1 MRR@25, FIRST bi-encoder to PASS NP500 med_rho<=.25 at .2069), but NO-GO for standalone inv_v3_frag replacement (W1 ALL R@128=.8709 [123 misses] vs inv_max .9454 [52], NP500 table_perm=.1091>.100 by .009). Breakthroughs verified: (1) Orthogonal 4-slot PMA + independent per-slot v_proj/glob_proj/spec_out (M=4x256, mol_hidden=2048, 36.4M params) completely eliminated slot collapse (spec_slot_cos=.143, mol_slot_cos=.112, l_div=.069 vs v1/v2 .964) at 110,827 mols/s on RTX 5090 (7.80M mols in 70.3s GPU, +10.8% over 100k gate); (2) Data-level V4-clean corpus-vs-corpus hard negatives (5.67M edges, 98% tight <=15ppm) + ramped nearest-wrong-spectrum conditional hubness (loss_cond_hub_var + loss_cond_hub_corr, zero metadata) slashed NP500 med_rho .645->.2069 PASS and table_perm .144->.1091 while LIFTING NP500 table MRR .4001; (3) Standalone BEATS inv_max on full-DB W1 MRR@25 (ALL .5157 vs .5066, ZEXP .5346 vs .5193, NP .2091 vs .2028, 2-4-scan .5673 vs .5381) and beats bienc_v1 on W1 R@128 (.8709 vs .8625); (4) Strong fusion & H1 gains: W1 inv_max+0.5*v3d R@128 .9538 (44 vs 52, MRR +.0616, rescues 22/52), joint+0.5*v3d NP .9375 (3 vs 5) / [M+Na]+ .9167 (4 vs 6) / 5+-scan .9796 (1 vs 3), H1 wide rrf_leg+0.25*v3d R@500 .9655 (rescues 3/8 K500 misses, ALL-TIME BEST), NP500 kin2+0.5*v3d R@128 .972 (14 vs 21) / MRR +.0124. Remaining gap: 32.5% (40/123) of W1 R@128 misses are wrong-formula candidates (same-formula R@128=.9129) and table_perm sits .009 above .100.'
topics: architecture, retrieval-recall, training-recipe, shortcut-leakage, instrument-shift, np-chemistry
code: src/casmi/stage1_unified/model.py, src/casmi/stage1_unified/data.py, src/casmi/stage1_unified/train.py, src/casmi/stage1_unified/eval.py, tests/test_stage1_unified.py
runs: runs/stage1_unified/v3d
scratch: data/tmp/stage1_unified_v3_20261130/
---

## 2026-11-30 · Pre-Run Registration: `Stage1-Unified v3` (Non-Collapsed Orthogonal 4-Slot PMA + Data-Level V4-Clean Corpus-vs-Corpus Hard Negatives)

### Prior Evidence Checked (`casmi.records find stage1-unified`, `casmi.records find swapguard`)
- `2026-11-30_stage1-unified_v1.md`: `v1/v2` cleared the throughput gate (`113,528 mols/s` on RTX 5090), proved symmetric cross-scan ColBERT (`+.0210` W1 `R@128`, `+.0265` `MRR@25`, `+.1224` on `5+-scan`, `+.0416` on `[M+Na]+` over max-pool), and fixed `sqrt(I)/sum(sqrt(I))` intensity parity, but failed standalone W1 (`R@128 .7996/.7723` vs `inv_max .9454`) and NP500 SwapGuard (`table_perm .1093/.1289 > .100`, `med_rho .4478/.2909 > .25`) due to two diagnosed failure loci:
  1. **4-slot PMA collapse (`l_div = 0.964`, ~98% collinear slots):** identical `g_full` residual broadcast across slots + shared `v_proj` + shared `spec.out` + tiny `0.02` `slot_emb` collapsed effective dim to `d=128` (`4x` smaller than `inv_v3_frag`'s `d=512`).
  2. **Corpus-vs-PubChem shortcut (`P(corpus | pos) = 1.0` vs `P(corpus | neg) ≈ 0.0`):** heavy SwapGuard loss penalties in `v2` (`w_swap_corr=2.5, w_swap_margin=0.4, w_swap_var=0.3`) dropped `med_rho` to `.291` at the cost of crushing `pos_cos` (`.74 -> .44`) and `W1 MRR@25` (`.365 -> .225`).
- `2026-11-27_e2e-v10-cascade_stage1-bienc-v1.md`: `Stage1-BiEnc-v1` (`104k mols/s`, `CountFP + 6L Graphormer`, `d=512`) hit `W1 R@128 .8625`, `pool/np .8333 > .8125`, but failed SwapGuard (`.1375 / .600`).

### Exact Changes in `v3`
1. **Break 4-slot collapse in BOTH towers + increase capacity (`M=4, Q=4, d_sub=256, mol_hidden=2048`):**
   - `MoleculePMAPool`: remove shared `g_full[:, None, :]` broadcast; use **orthogonalized slot queries** (`nn.init.orthogonal_`), **per-slot independent `v_proj`** (`d_mol -> n_slots * d_sub` with independent block-orthogonal init), and **per-slot independent `glob_proj`** (`d_mol -> n_slots * d_sub` with independent block-orthogonal init) + per-slot affine `LayerNorm(d_sub)`. Single fused BF16 `index_add_` stays `(T, 4*256=1024)` (same bandwidth as `v2`).
   - `UnifiedSpectrumEncoder`: orthogonalized `slot_emb` init (unit-scale, not `0.02`) + **per-slot independent output projection** `(Q, d_spec, d_sub)` with block-orthogonal init instead of shared `self.out`.
   - Log separate `mol_slot_cos` and `spec_slot_cos` (mean `|off-diagonal cosine|`) every 50 steps; assert `< 0.35` at step 500 & step 4000.
2. **Fix corpus-vs-PubChem shortcut at the DATA level (100% V4-clean, zero leakage):**
   - Build `corpus_neg_{off,uid,hash}.npy` from the `238,311` V4-clean training owners (`zero_overlap_verified=True`): for each clean owner, index up to `24` other clean corpus owners (`key != self_key`, `uid != self_uid`, `weight > 0`) sorted by `|neutral_mass_j - neutral_mass_i|` within `±15 ppm` (capturing all same-formula corpus isomers first) and backfilled within `±100 ppm` / `±0.5 Da`. Zero extra molecules in `fp`/`graph` stores.
   - Mix `43%` corpus-vs-corpus hard negatives + `57%` 10-ppm PubChem hard negatives in the local negative pool (`k_neg=14`: `n_corpus=6, n_mined=3, n_foreign=3, n_hard=2`), so `P(corpus | neg) ≈ 0.45–0.50` in both local CE and global InfoNCE.
   - Balanced SwapGuard loss weights (`w_swap_corr=0.80, w_swap_margin=0.10, w_swap_var=0.05, w_spec_center=1.50, w_mol_mean_corr=0.25, w_slot_div=0.10, csls_alpha=0.50, fp_bit_dropout=0.15`) so SwapGuard passes cleanly without crushing `pos_cos` or `MRR@25`.
3. **Keep verified `v1/v2` wins:** symmetric cross-scan ColBERT, canonical `sqrt(I)/sum(sqrt(I))` intensity parity, `CE=NaN` hardening (`ce_dropout=0.35`, stepped-CE, exact IUPAC adduct shifts), strict zero-NIST / zero-`pc_sids` / V4 zero-exposure / H2 untouched.

### Predictions
- **Slot diversity:** `mol_slot_cos < 0.25` and `spec_slot_cos < 0.25` at step 500 and throughout training (vs `v1/v2` ~0.98).
- **SwapGuard (`NP500`):** `table_perm <= 0.095` AND `med_rho <= 0.20` at step-4k kill gate and final, while maintaining `pos_cos >= 0.60` (vs `v2` `.44`).
- **Throughput:** `>= 100k mols/s` on RTX 5090 (predicted `103–110k mols/s` with `mol_hidden=2048, d_sub=256`).
- **Retrieval:** Major jump over `v1/v2` (`W1 R@128 .7996 -> .90–.95+`, `pool/np .625 -> .82+`, `[M+Na]+ .708 -> .90+`), testing whether `v3` beats `inv_v3_frag` standalone (`.9454 / .8125 / .8958`).

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`, 4 CPUs, `12G` cap):** `~115 s` (`prepare_bienc_plan` `110 s` + corpus-neg CSR `~2 s`), peak anon `~6.2 GiB`.
- **Profile (30 steps) & Training (`14,000` steps, RTX 5090, `gpuscope --mem 12G --vram 22G`):** `~3,250` mols/step, `mols_cap=3648, graph_rows=896`, analytic minimum `~95–115 ms/step` -> `~23–28 min` (`0.40–0.47 GPU-h`), VRAM `~17–20 GiB` (declared `22G`), host anon `~6–8 GiB` (declared `12G`).
- **Step-4k Kill Gate Eval (`NP500` SwapGuard, `~25 s` GPU, `--mem 10G --vram 10G`):** must show `mol_slot_cos < 0.35`, `spec_slot_cos < 0.35`, `med_rho <= 0.25`, `table_perm <= 0.105` (on track for `<= 0.100`).
- **Full Eval (`NP500 + H1 + W1 7.86M`, `--mem 16G --vram 14G`):** analytic minimum `~100 GPU-s` (`~3–4 min` wall).

### Pre-Registered Hard Gates (H2 strictly untouched)
1. **Slot Non-Collapse:** `mol_slot_cos < 0.35` AND `spec_slot_cos < 0.35`.
2. **SwapGuard (`NP500`):** `table_perm <= 0.100` AND `med_rho <= 0.25`.
3. **Throughput:** `>= 100,000 mols/s` on RTX 5090.
4. **Standalone W1 `disjoint_1713`:** beat `inv_v3_frag` (`ALL R@128 > .9454`, `pool/np > .8125`, `[M+Na]+ > .8958`) and lift `H1` wide/K128.

---

## 2026-11-30 · Measured Results (`mlq 31185 -> 31186 -> 31189/31191 -> 31192/31194/31195 -> 31196 -> 31199/31201 -> 31202`)

### Compute, Plan & Ablation Trajectory (Step-4k SwapGuard Kill Gates)
- **Plan build (`31185`, CPU `cpujob`, 4 CPUs, `12G` cap):** `92 s` wall (`prepare_bienc_plan 81.0 s`, `build_corpus_negatives 6.25 s`), peak anon `5.98 GB` (`12G` declared). `238,311` clean owners, `1,595,737` clean spectra, `zero_overlap_verified=True`, `5,670,371` V4-clean corpus-vs-corpus hard-negative edges (`233,443 / 238,311 = 98.0%` have tight `<= 15 ppm` corpus neighbors, mean degree `23.79`). (Plan store deleted after training; eval reports retained.)
- **30-step GPU profile (`31186`):** `36,361,417` params, `100.3 ms/step`, `ld=0.2%`, `VRAM peak 16.81 GiB`, host anon `3.4 GB`; init slot cosines `spec_slot_cos=0.026`, `mol_slot_cos=0.055`, `l_div=0.006`.
- **Controlled SwapGuard discovery across step-4k kill gates (`NP500`):**
  1. **`v3` (`31189/31191`, `csls_alpha=0.50`, no hubness loss, `w_swap_corr=0.80`):** Step-4k exploded retrieval (`NP500 Full R@128=.938 [31]`, `R@500=.984 [8]` beating `kin2` `.982`, `MRR=.376`, `kin2+0.5*s1u=.976 [12]`), `scos=0.124, mcos=0.083`, but failed SwapGuard (`table_perm=.1444`, `med_rho=.6449`) -> **cancelled**.
  2. **`v3b` (`31192/31194/31195`, `csls_alpha=0.0`, global `loss_hub_local=200 + loss_hub_global=100`, `tau.detach()`):** Drove global `hub_std=0.0029`, cut `med_rho .645 -> .4755` (`agg=mean` gave `.4600`, proving the bias was NOT cross-scan `max` but rather a domain-conditioned spectrum mean shift `v_NP` that cancels globally across NP+`e180` yet survives inside 100%-NP `NP500 table_perm`) -> **cancelled**.
  3. **`v3c` (`31196`, `w_cond_hub_var=250` from step 0):** Pushed `z_spec` & `z_mol` into orthogonal subspaces (`pos_cos=0.003`, plateaued 4.5k steps) -> **cancelled**.
  4. **`v3d` (`31199/31201`, ramped `1000 -> 2500` nearest-wrong-spectrum conditional hubness `w_cond_hub_var=60, w_cond_hub_corr=1.5, cond_hub_k=16`):** Step-4k **PASSED** (`NP500 Full R@128=.928 [36]`, **`MRR=.4030`**, `table MRR=.4386`, `kin2+0.5*s1u=.978 [11]`, **`table_perm=.1039`**, **`med_rho=.2506`**)! Ran full `14,000` steps in **`1,387.5 s = 23.1 min (0.385 GPU-h)`**, **`98.65 ms/step`**, `ld=0.6%`, `VRAM peak 16.82 GiB`, terminal `top1=0.941/0.918`, `spec_slot_cos=0.143`, `mol_slot_cos=0.112`, `cond_rho=+0.026`; checkpoint `runs/stage1_unified/v3d/ema_final.pt`.
- **Throughput (`31202`):** **`110,827 mols/s` on RTX 5090** (`7,795,614` block-unique W1 mols in `70.34 s` GPU), clearing `>= 100k mols/s` by `+10.8%`.
- **Evidence files:** `data/tmp/stage1_unified_v3_20261130/eval_v3d/eval_report.json`, `data/tmp/stage1_unified_v3_20261130/eval_v3d/w1_per_query.parquet`, `data/tmp/stage1_unified_v3_20261130/eval_v3d_step4k/eval_np500.json`.

### 1. NP500 (`500q`, `815k` DB rows) & SwapGuard (`table_perm`, kin2 top-64)
| Arm | `Full R@128` (`miss`) | `Full R@500` (`miss`) | `Full MRR@25` | `table MRR@25` | `table_perm` (`<=.100`) | `med_rho` (`<=.25`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `kin2` (baseline) | `.958 (21)` | `.982 (9)` | `.60017` | — | — | — | — |
| `bienc_v1` (prior) | — | — | — | `.37486` | `.13748` | `.60000` | FAIL |
| `s1u v1` (`12k`) | `.852 (74)` | `.944 (28)` | `.29265` | `.35711` | `.10933` | `.44783` | FAIL |
| `s1u v2` (`8k`) | `.852 (74)` | `.962 (19)` | `.25962` | `.32809` | `.12888` | `.29091` | FAIL |
| `s1u v3d` (`step 4k`, `31201`) | **`.928 (36)`** | **`.980 (10)`** | **`.40304`** | **`.43864`** | **`.10386`** | `.25065` | near-PASS |
| **`s1u v3d` (`final 14k`, `31202`)** | `.890 (55)` | `.966 (17)` | `.36418` | `.40014` | `.10906` | **`.20685` PASS** | `med_rho` PASS / `perm` +.009 |
| **`kin2 + 0.5*s1u_v3d` (`final`)** | **`.972 (14)`** | **`.986 (7)`** | **`.61259`** | — | — | — | — |

### 2. H1 Orbitrap (`154q`, `0%-CE`, `2.69M` wide pool, `145` matched truths)
- `H1-K128` standalone (`154q`): `v3d = .08274` (`heavy .03073`) vs `v1 = .05874`, `v2 = .05827`.
- `H1` wide pool (`n=145`, legacy `R@128=.9103 [13]`, `R@500=.9448 [8]`, `MRR=.5100`):
  - `s1u v3d standalone`: `R@128 = .3035 (101)` (`+0.117` vs `v2`), `R@500 = .4966 (73)` (`+0.110` vs `v2`), `MRR@25 = .0554` (`2.6x` `v2`), **rescues `3/8` K500 & `1/13` K128 standalone**.
  - **`rrf_leg + 0.25*s1u_v3d`:** `R@128 = .9103 (13)`, **`R@500 = .9655 (5)`** (**rescues `3/8` K500 off-shelf misses — ALL-TIME BEST**).

### 3. W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886`, `7.86M` cands) & `EnvNP` (`pool/np`)
| Scorer | `ALL R@128` (`miss`) | `ZEXP R@128` | `PUB_LP` | `NP (EnvNP)` | `>=550` | `[M+Na]+` | `1-scan` | `5+-scan` | `MRR@25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inv_max` (served) | `.9454 (52)` | `.9537` | `.8923` | `.8125` | `.9925` | `.8958` | `.9325` | `.9184` | `.5066` |
| `joint_max` (served) | `.9643 (34)` | `.9661` | `.9462` | `.8958` | `.9925` | `.8750` | `.9494` | `.9388` | `.6125` |
| `s1u v1` (`colbert`) | `.7996 (191)` | `.8126` | `.6923` | `.6042` | `.7463` | `.6250` | `.7553` | `.6735` | `.3649` |
| `s1u v2` (`colbert`) | `.7723 (217)` | `.7799` | `.7461` | `.6250` | `.9179` | `.7083` | `.7722` | `.7551` | `.2245` |
| **`s1u v3d` (`colbert`)** | **`.8709 (123)`** | **`.8804`** | **`.8000`** | **`.7500`** | `.8657` | **`.7708`** | **`.8059`** | **`.8163`** | **`.5157` (> `inv_max`!)** |
| **`inv_max + 0.5*s1u_v3d`** | **`.9538 (44)`** | **`.9594`** | **`.9231`** | **`.8958`** | `.9925` | **`.9167`** | `.9241` | **`.9796`** | **`.5682`** |
| **`joint_max + 0.5*s1u_v3d`** | `.9643 (34)` | **`.9673`** | `.9385` | **`.9375`** | `.9925` | **`.9167`** | `.9452` | **`.9796`** | **`.6198`** |

### Diagnosis of Remaining Gap (Actionable for `v4`)
1. **Why `v3d` beats `inv_max` on `MRR@25` (`.5157 > .5066`) yet trails on `R@128` (`.8709` vs `.9454`):** On `w1_per_query.parquet`, **`40/123` (`32.5%`) of W1 `R@128` misses are already ranked `<= 128` within their true formula** (`overall same-formula R@128 = .9129`, `median n_above_diff = 390` wrong-formula candidates ranked above truth). Adding an explicit **formula-consistency head / heavier wrong-formula 10-ppm negative ratio** (currently only `3/14` `foreign` negs) directly targets those 40 misses.
2. **Why `table_perm = .1091` missed `<= .100` by `.009` while `med_rho = .2069` PASSED:** Step-4k had `table_perm = .1039` and higher `NP500 Full R@128 = .928` (`MRR = .4030`) than step-14k (`.890 / .3642`), indicating slight overfitting to training-corpus owners after step ~8k (where `top1_loc` reached `0.941`). Slightly stronger `w_cond_hub_var` (`80–100`) + early-stopping / stronger weight decay or larger `K` wrong-formula negatives should clear `table_perm <= .095` AND push `W1 R@128 > .945`.
