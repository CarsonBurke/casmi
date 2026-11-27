---
date: 2026-11-27
line: e2e-v10-cascade
arm: stage1-bienc-v1
status: running
result: pending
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
