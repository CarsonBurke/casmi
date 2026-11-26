---
date: 2026-11-26
line: gemini
arm: pretrain-qbag-v2
status: running
result: "unknown"
topics: architecture, neural-ranker, training-recipe, np-chemistry, shortcut-leakage, spectrum-density
code: src/casmi/isoformer/contrastive.py, src/casmi/isoformer/model.py, src/casmi/isoformer/pretrain_qbag.py
runs: runs/isoformer/pretrain-qbag-v2
scratch: data/tmp/gemini_20261125/pretrain_v2/
---

## 2026-11-26: pretrain-qbag-v2 (gemini)

### Question

In `2026-11-25_gemini_pretrain-qbag-v1.md`, Stage A failed its standalone gate (`NP500 .1902`, `table_perm 0.1212 FAIL`, `pub_c2_disj .1531`, `np_c2_disj .0197`). Our code-level red-team audit of `S1-P` (`src/casmi/inverse/model.py:282-310`, `train.py:116`) vs `pretrain-qbag-v1` showed that `S1-P` `inv_mean` ALONE still adds **`+0.0422` on `pub_c2_disj`**, **`+0.0439` on `np_c2_disj`**, and **`+0.0177` on `disjoint_1713`** over `E2E v7`, and identified the exact 5 fixes that killed `v1`:

1. **`csls_alpha=0.0` + `SIGReg(64)` (`0.05`) + `max_log_tau=3.2` (`tau<=24.5`):** eliminates `v1`'s mean-vector cone collapse (`mean cos 0.7335`) and `tau=54.6` saturation.
2. **Zero `AuxBitHead` (`bit_weight=0.0`) + donor-centred `offdiag_gauge=0.25`:** eliminates `v1`'s `fp_nnz` `table_perm` leakage (`corr +0.323 -> 0.1212`).
3. **2.08M fresh same-formula DB decoys (`data/decoys/decoys.parquet` + `data/decoys/fp/`, `source=='db'`, excluding `series-guard/v2` + eval truth keys, `k_decoys=12`) + `fp_mlp_dropout=0.15` + `wd=0.05`:** eliminates `v1`'s static rival hash memorization (100% formula overlap: `48,072 / 48,072` corpus formulas!).
4. **6–7 epochs ONLY (`steps=6000`, `batch_bags=256`, `e180_share=0.55`):** matches `S1-P`'s documented peak at epoch 7 (vs `v1`'s 33-epoch memorization).
5. **Eval-matched multi-scan packing (`s_max=8, p_max=160, single_scan_prob=0.50, trunc_prob=0.15`):** stops crushing multi-scan NP500 queries to 13 peaks/scan.

Does **`pretrain-qbag-v2`** clear our strict standalone hard gate (`NP500 >= 0.35`, `table_perm <= 0.100`, `E2E v7 + 0.5z(s_con) >= +0.012` on `W1 disjoint_1713`, `pub_c2_disj >= 0.22`) in `~10 min` (`<= 30m`, `~7 GiB` VRAM backfill)?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- `6,000` steps at `B=256` (`p_max=160, s_max=8`, `M ~ 3,500` mols/step via dense bf16 GEMM + mmap CSR decoys): `~10–14 steps/s` -> **`~8–12 min`** GPU wall time (`<= 25m` limit), `anon peak ~3.8 GiB`, `VRAM peak ~8.5 GiB` (backfills cleanly beside `E2E v8`!).
- Declarations: fit `6.0G / 11.0G` (`25m`, `3` CPUs), gate `6.0G / 4.5G` (`10m`, `2` CPUs).
- Submitted jobs (snapshot `50756c3ba0be`, `HEAD 4cff2852`, `dirty: false`, after fixing `data/splits` + `held-corpus.parquet` path from 5s `26684` fail): fit `26689` (`6.0G / 8.5G`), gate `26690` (`6.0G / 4.5G`).

### Pre-Registered Predictions & Falsifiers

1. **Hard Standalone Gate (MUST ALL PASS before ANY Stage B transfer into `E2E v9`):**
   - `np500_table_perm_k64 <= 0.100` (strictly `<= 0.10`, zero `fp_nnz` leak!)
   - `np500_k128 >= 0.35` (vs `v1 .1902`)
   - `W1 pub_c2_disj >= 0.22` (vs `v1 .1531`, approaching `S1-P inv_mean ~ .22–.24`!)
   - `W1 disjoint_1713`: `E2E v7 + 0.5z(pre_s_con)` gains **`>= +0.012`** over `E2E v7`!
   - `top30_e180_z_corr >= 0.95` (density invariance preserved).
2. **Falsifiers:**
   - If `NP500 < 0.30` even with `2.08M` fresh DB decoys + `fp_mlp_dropout=0.15` + `csls_alpha=0.0` + `SIGReg`, then pure CountFP MLP without a 6L Graphormer truly cannot match `S1-P`'s `GraphTower`, and Stage A v3 must fuse a Graphormer (`Omni v4` frozen `mol_gnn` + `2L GraphAdapter` + CountFP).
