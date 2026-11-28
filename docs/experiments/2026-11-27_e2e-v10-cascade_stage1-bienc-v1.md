---
date: 2026-11-27
line: e2e-v10-cascade
arm: stage1-bienc-v1
status: completed
result: FAILED standalone gate on W1 disjoint_1713 (ALL R@128 .8625 [131 misses] / ZEXP .8725 [113] vs v3_inv_max .9454 [52] / .9537 [41]; NP500 table_perm .1375 > .100, med_rho .600; H1 0%-CE .1092), despite huge +0.1521 R@128 / +2.08x MRR jump over zero-training tc_bi (.7104 [276], MRR .1616 -> .3358), beating v3_inv_max standalone on pool/np (.8333 [8] vs .8125 [9]), and cutting inv_max NP misses 9->4 & PUB_LP misses 22->13 in 0.5x blend (joint_max+0.5*bienc .9685 [30], >=550 1.000 [0]). Diagnosed 4 causes (1-scan -0.148 gap, 2.7 owner-epochs undertraining, weak mean-only perm penalty allowing E[z_spec] corpus-vs-DB direction, no neutral-mass shift); NOT promoted to serving or GeMS C.0.
topics: architecture, training-recipe, shortcut-leakage, np-chemistry, instrument-shift
code: src/casmi/treecross/bienc.py, tests/test_stage1_bienc.py
runs: runs/treecross/stage1-bienc-v1
scratch: data/tmp/stage1_ret_20261127/
---

## 2026-11-27 · Pre-Run Registration: `Stage1-BiEnc-v1` (10-ppm Hard-DB Fine-Tuned Multi-Scan Bi-Encoder)

### Prior Evidence Checked (`casmi.records find` + `27792` + `27797`)
- **Stage-1 retrieval bottleneck exposed on sealed zero-shot `H2` (`407`q):** Legacy Stage-1 `inverse.pt` (`inv_v3_frag`) drops `24/384` (`6.25%`) C2 truths (`20/200 = 10%` of `H2-MultiplexHeavy`, `6/107 = 5.6%` of `H2-EnvedaExt`) before Stage-2 ever sees them.
- **Full-DB `W1 disjoint_1713` census & zero-training dual bi-encoder benchmark (`27792`, `953` truth-in-DB queries, `7,863,973` 10-ppm DB candidates, `7,142,407` unique SMILES, 100% cached in `fp_cache` & `graph_cache`):**
  - Served `inv_v3_frag.inv_max` gets `R@128 = .9454` (`52` misses; `ZEXP n=886: .9537`, `41` misses), dropping **`18.8%` of `pool/np` (`9/48`)** and **`10.4%` of `[M+Na]+` (`5/48`)**; `W1` popularity priors hid `45/52` of those misses until popularity-hard `H2` exposed them.
  - Zero-training `E2E v10.2 e2e_bi`: `R@128 = .1763` (`785` misses, `z_mol offdiag = 0.9893` cone collapse — no cross-batch InfoNCE + `s3_con_perm_gauge=0.12`).
  - Zero-training `TreeCross-v7b tc_bi`: `R@128 = .7104` (`276` misses, `MRR = .1616`) — `60.6%` of candidates beating truth on misses had **wrong formulas** (`100/276` misses had `same_formula_rk <= 128`) because `TreeCross-v7b`'s `Q=2048` FIFO drew arbitrary-mass corpus molecules instead of 10-ppm DB hard negatives, plus `fp_bit_dropout=0.30`.
  - **Throughput proof:** Single 6L `d=256` Graphormer (`tc.mol`) runs at **`~120,000 mols/s` on RTX 5090** (`~7–9 min` on Kaggle T4 FP16 for `8M` DB candidates, `~5.8 GiB` VRAM).
- **Part `(A)` on-disk Stage-1 full-DB benchmark (`27797`, `161.1 s` GPU):**
  - `v3_inv_max` (served bi): `ALL .9454 (52)` / `ZEXP .9537 (41)` / `NP .8125 (9)` / `PUB_LP .8957 (22)` / `>=550 .9925 (1)` / `Na+ .8958 (5)`, `MRR .5066`.
  - `v3_joint_max` (served + cross): `ALL .9643 (34)` / `ZEXP .9661 (30)` / `NP .8958 (5)` / `PUB_LP .9479 (11)` / `>=550 .9925 (1)` / `Na+ .8750 (6)`, `MRR .6125`.
  - `m8_joint_max` (`v3_mined8x`, `oct1_splits` exposed `67` W1 truths): `ALL .9738 (25)` / `ZEXP .9729 (24)` / `NP .9583 (2)` / `>=550 1.000 (0)` / `Na+ .8750 (6)`, `MRR .6573`.
  - `s1p_mean` (`S1-P` physics-only, `s1-novel-z` exposed `43` W1 truths): `ALL .9517 (46)` / `ZEXP .9503 (44)` / `NP .9167 (4)`, rescues `25/52` `v3_inv_max` misses; `v3_joint_max + 0.5*s1p_max` reaches `ALL .9717 (27)` / `ZEXP .9718 (25)` / `Na+ .9167 (4)`.

### Architecture & Training Recipe (`Stage1-BiEnc-v1`)
- **Warm-start (100% V4 zero-exposure clean):** Extract `MultiScanBagEncoder` (`6L d=384`) + `GraphTowerNoLeak` (`NormalizedFpEncoder` with `fp_bit_dropout=0.10` + `6L d=256 GraphEncoder -> d=512`) from `runs/treecross/v7b-rag/ema_fixed.pt`, plus learnable `log_tau` (init `log(16.0)`, clamped `<= log(32.0)`). Drop CrossHead/PoE/RAG completely (`~15.5M` params).
- **Strict V4 zero-exposure closure:** Union of `build_blocked_keys` (`data/splits`, `series-guard-v2`, `NP500`, `H1-K128`, `W1`) + `CLEAN_SERIES` + `omni_np_v4/blocked-keys.parquet` (`77,019` keys) + `blocked-owners.npy` + `blocked-copy-scans.npy` + `s1p_excl`, applied to **BOTH training owners AND every decoy** (`mined`, `foreign`, `hard`, `decoys`). Sealed `H2` is strictly untouched.
- **10-ppm Hard-DB Negative Bank (pre-packed compact `fp + graph` mmap store, zero RDKit, zero fragments):**
  - Per clean owner (`~238k` owners, `1.596M` clean spectra): up to `16 mined` (`rank < 16`) + `12 foreign` (wrong-formula 10-ppm DB) + `10 hard` (high-Tanimoto same-formula DB) + same-formula DB fallback (`decoys.parquet`).
  - Sampling (`B=128` query bags, `K=24` 10-ppm DB negatives/bag = `8 mined + 8 foreign + 8 hard`, `<= 3,200` mols/step packed statically into `1024 x 136` graph rows):
    - `e180`-only `0.25x` vs public/NP `1.0x`; `>=550 Da` `2.0x` (`>=650 Da` `2.5x`); minor-adduct owners `1.5x` + per-scan `sp_adduct_weight` (`2.5x` minor / `1.4x` `[M-H]-` / `1.0x` `[M+H]+`).
    - Multi-scan bags (`P=96, S=6`, `single_scan_prob=0.35`, `ce_dropout=0.35`, `trunc_prob=0.35`).
- **Objective:** `0.55 * local_25way_ce + 0.45 * global_inbatch_infonce + 0.03 * perm_bias_sq` (key-collision masked in both local & global InfoNCE; zero-cost rolled-spectrum truth-vs-decoy cosine bias penalty to enforce `NP500 table_perm <= 0.100`).
- **Optimization:** `NorMuon` (`lr=1.5e-3, wd=0.02`) + `AdamW` (`lr=2.0e-4, wd=0.02`), `6,000` steps (`warmup=300`, cosine to `0.05x`, `EMA decay=0.997`), `bf16` + `torch.compile(fullgraph=True)` on both 6L transformers.

### Analytic Compute & Memory Minimum
- **Plan build (`prepare`, CPU `cpujob`):** `~6.4M` unique SMILES mapped via Polars Rust hash joins + sequential chunked slice of `fp_cache` & `graph_cache` (`~7.3 GB` compact store). Predicted: `~45–90 s` wall, `< 6 GiB` RSS (`10G` cap, `4` CPUs).
- **Training (`6,000` steps, RTX 5090):** `3,200` mols/step at `~120k mols/s` fwd -> `~27 ms` fwd + `~54 ms` bwd + `~25 ms` `MultiScanBagEncoder` + opt = analytic minimum **`~105–125 ms/step` (`~660–750 GPU-s = 11–13 min`)**; predicted peak anon `~5–7 GiB` (`11G` cap), peak VRAM `~10–13 GiB` (`16G` declared), Priority 2. Verified first via 20-step GPU profile before launching full fit.
- **Full-DB Eval (`W1 disjoint_1713` `953`q / `7.86M` cands + `NP500` perm + `H1` `0%-CE`):** analytic minimum `~75 GPU-s` (`1.3 min`); predicted wall `~2.5 min`, `10G` host, `8G` VRAM, Priority 2.

### Pre-Registered Predictions & Hard Gates (DO NOT touch sealed `H2`!)
- **Standalone (`W1 disjoint_1713`, `n=953` / `ZEXP n=886`):**
  - Crush zero-training `tc_bi` (`.7104` / `276` misses / `60.6%` wrong-formula beats) down to `<= 35` misses (`R@128 >= .963`), beating served `v3_inv_max` (`.9454` [52] / `ZEXP .9537` [41]) on BOTH `ALL` and `ZEXP` while being **100% V4 zero-exposure clean**!
  - Strong gains on `pool/np` (`>= .90`, cutting `v3_inv_max`'s `9` misses by `>= 50%`), `[M+Na]+` (`>= .93`), and `>=550 Da` (`>= .99`).
- **Blend / K=128 Union with served `v3_inv_max` & `v3_joint_max`:**
  - `v3_inv_max + Stage1-BiEnc-v1` beats `v3_inv_max + s1p_max` (`.9601 / 38` misses) cleanly (`>= .970 / <= 28` misses).
  - `v3_joint_max + Stage1-BiEnc-v1` beats `v3_joint_max + 0.5*s1p_max` (`.9717 / 27` misses), reaching `>= .978` (`<= 21` misses) on `ZEXP`!
- **Hygiene & Double-Duty (`0%-CE` GeMS C.0 readiness):**
  - `NP500` `table_perm <= .100`, `median_rho <= .20`, and `H1` (`0%-CE`) standalone `MRR@25` beats `v3_inv_max` cleanly.

### Results (`2026-11-27`, `mlq 27808 -> 27825 -> 27831`, Snapshot `23bb7b752ef0`, `HEAD c97772fe`, `dirty: false`) — FAILED Standalone & Perm Gates (Do NOT Promote)

- **Checkpoint:** `runs/treecross/stage1-bienc-v1/ema_fixed.pt` (`tau = 23.77`, `25,440,693` params, 100% V4 zero-exposure clean: `0` overlap across all `77,019` V4 blocked keys).
- **Measured Compute & Memory:**
  - Plan build (`27808`, CPU `cpujob`, `4` CPUs): `169.4 s` (`pack 139.6 s`), peak anon `6.18 GiB` (`8.66 GiB` w/ page cache of `12G` cap); `238,311` clean owners, `1,595,737` clean spectra, `6,610,485` unique molecules, `8,957,479` 10-ppm DB negative edges (`3.77M mined + 2.82M foreign + 2.36M hard+fb`).
  - Fit (`27825`, `5,000` steps after `GpuFpStore` `4.33 GiB` VRAM + `MADV_RANDOM` + `graph_rows 1024->768` `3.6x` speedup): **`742.7 s = 12.4 min`** (`147.2 ms/step`, **`ld_pct 1.3%`**, `anon peak 3.6 GiB`, `memory.peak 4.5 GiB`, `VRAM peak 16.8 GiB`, `GPU busy 61%`, `stalled 1%`); terminal `loss 1.469`, `l_local 1.276`, `l_global 1.455`, `top1_loc 56.48%`, `top1_glob 54.49%`, `pos_cos 0.7364`, `off_cos -0.0192`, `perm_margin +0.0069`.
  - Full-DB + Hygiene Eval (`27831`, `953` W1 queries / `7,863,973` rows / `7,848,712` block-unique mols + `NP500` + `H1`): **`239.9 s` total (`75.3 s` GPU = `104,274 mols/s` on RTX 5090 -> `~8 min` Kaggle T4 FP16 for `8M` DB candidates)**, `anon peak 8.3 GiB`, `VRAM peak 7.5 GiB`.
- **Evidence files:** `data/tmp/stage1_ret_20261127/bienc_v1_report.json`, `data/tmp/stage1_ret_20261127/bienc_v1_per_query.parquet`, `data/tmp/stage1_ret_20261127/bienc_v1_plan/manifest.json`.

#### W1 `disjoint_1713` Full 10-ppm DB (`ALL n=953` / `ZEXP n=886` strictly zero exposure; misses in parens)

| Scorer | `ALL R@128` (`mrr25`) | `ZEXP R@128` | `PUB_LP (211)` | `NP (48)` | `>=550 (134)` | `[M+Na]+ (48)` | `RESCUE /52` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tc_bi` (zero-train, `27792`) | `.7104 (276)` (`.1616`) | — | — | `.6458 (17)` | `.8284 (23)` | `.4792 (25)` | `6/52` |
| **`bienc_v1` (V4-clean)** | **`.8625 (131)` (`.3358`)** | **`.8725 (113)`** | `.8199 (38)` | **`.8333 (8)`** | `.9478 (7)` | `.6667 (16)` | `18/52` |
| `v3_inv_max` (served bi) | `.9454 (52)` (`.5066`) | `.9537 (41)` | `.8957 (22)` | `.8125 (9)` | `.9925 (1)` | `.8958 (5)` | `0/52` |
| `s1p_mean` (`S1-P`, `27797`) | `.9517 (46)` (`.5295`) | `.9503 (44)` | `.9052 (20)` | `.9167 (4)` | `.9627 (5)` | `.8750 (6)` | `25/52` |
| `inv_max + 0.5*bienc_v1` | `.9549 (43)` (`.5425`) | `.9571 (38)` | **`.9384 (13)`** | **`.9167 (4)`** | `.9925 (1)` | `.8542 (7)` | `23/52` |
| `v3_joint_max` (served + xe) | `.9643 (34)` (`.6125`) | `.9661 (30)` | `.9479 (11)` | `.8958 (5)` | `.9925 (1)` | `.8750 (6)` | `21/52` |
| `joint_max + 0.5*bienc_v1` | **`.9685 (30)` (`.6258`)** | `.9684 (28)` | **`.9574 (9)`** | **`.9375 (3)`** | **`1.0000 (0)`** | `.8750 (6)` | `29/52` |
| `s1_non_np` (served ranker) | `.9885 (11)` (`.7573`) | `.9887 (10)` | `.9716 (6)` | `1.0000 (0)` | `1.0000 (0)` | `.9375 (3)` | `44/52` |
| `s1_non_np + 0.5*bienc_v1` | **`.9895 (10)` (`.7652`)** | **`.9898 (9)`** | **`.9763 (5)`** | `1.0000 (0)` | `1.0000 (0)` | `.9375 (3)` | `44/52` |

- **Formula Error Decomposition (`bienc_v1` vs `tc_bi` / `inv_max`):** Cross-formula share of beats on misses dropped from `60.6%` (`tc_bi`) -> **`42.7%`** (`bienc_v1`, matching `inv_max`'s `40.0%`); `38/131` misses were cross-formula-only (`8` with `same_formula_rk <= 10`). In `joint_max + 0.5*bienc_v1`, cross-formula share fell to `29.9%` with **`0`** misses having `sf_rk <= 10`.
- **NP500 Anti-Prior & H1 (`0%-CE`) Hygiene:**
  - `NP500`: `table MRR@25 = .37486` (vs `tc_bi .28665`, `+.0882`), **`table_perm = .13748 > .100` FAIL** (vs `tc_bi .12087`), **`median_rho = .600`** (vs `tc_bi .357`).
  - `H1-K128` (`0%-CE`, `154`q): `ALL = .10916` (vs `tc_bi .05871`, `+86%` rel), `heavy = .06968`.

#### Root-Cause Diagnosis (Why `bienc_v1` Trailed `inv_v3_frag` & `S1-P` + Why `med_rho = .600`)
1. **Single-scan collapse in `MultiScanBagEncoder` (`sc_bin` breakdown):** On `5+` scans (`n=49`), `bienc_v1` nearly tied `inv_max` (`.8980` vs `.9184`, `-.020`); on `2–4` scans (`n=667`), `-.064` (`.8876` vs `.9520`); on **`1` scan (`n=237`), `-.148` (`.7848` vs `.9325`)** — and on sparse **`[M+Na]+` (`n=48`), `-.229` (`.6667` vs `.8958`)**. `InverseModel` (`inv_v3_frag` / `S1-P`) encodes each scan independently with neutral-mass/carrier shifting and takes `max` over scans, whereas `MultiScanBagEncoder` pools into a single bag vector without neutral-mass shifting and was trained with `single_scan_prob=0.35`, `ce_dropout=0.35`, `trunc_prob=0.35`.
2. **Severe epoch undertraining (`2.7` owner-epochs):** `5,000 * 128 = 640k` owner draws over `238k` owners (`1.596M` spectra) meant >50% of `[M+H]+`/`[M-H]-` public spectra were seen `0` times (and loss was still dropping linearly at step `5,000`: `1.51 -> 1.47`), vs `~25–30` full-corpus epochs for `inv_v3_frag` / `S1-P`.
3. **Mean-only perm penalty left a strong `E[z_spec]` corpus-vs-DB direction (`med_rho = .600`):** `w_perm = 0.03` penalized only `mean(cos_perm_truth - cos_perm_neg)` (`l_perm` grew `0.46 -> 3.73`, `std(tau*diff) = 1.93`) while training corpus truths against PubChem-heavy DB decoys. That direction helped `pool/np` (`.8333 > .8125`) while driving `NP500 med_rho` from `.357 -> .600` (`perm .1375 FAIL`) and hurting pure-spectral precision on `pub` (`97` vs `38` misses) and `e180` (`26` vs `5`).
4. **Actionable Path Forward:** Do **NOT** promote `Stage1-BiEnc-v1`. Reuse the already-built V4-clean 10-ppm hard-DB plan (`bienc_v1_plan`, `0` V4 overlap) and `GpuFpStore` to train a **V4-clean, `0%-CE`-hardened `InverseModel` (`S1-P` / `v3_mined8x` per-scan `max`-pool + neutral-mass architecture)** for full convergence (`~15–20` epochs) with a direct permuted-score **variance** penalty (`std(z_spec_perm @ z_mol)`) so `NP500 table_perm <= .100` & `med_rho <= .15`.

