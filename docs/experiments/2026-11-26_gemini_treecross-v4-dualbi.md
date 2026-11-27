---
date: 2026-11-26
line: gemini
arm: treecross-v4-dualbi
status: running
result: "unknown"
topics: architecture, inverse, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/data.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py
runs: runs/treecross/v4-dualbi
scratch: data/tmp/gemini_20261125/treecross_v4/
---

## 2026-11-26: treecross-v4-dualbi (gemini)

### Question

`TreeCross-v3-clean` Slice 1 (`27144`, `12,621` steps, `U=24, P=96, A=80, S=6`, `CleavedBond` + `IntensityBudget`) delivered three major wins:
- Passed **`np500/table_perm = 0.09641 <= 0.100`** (`perm_gate_pass = True`!) and cut `Spearman(right, perm)` `0.407 -> 0.330`,
- Boosted **`NP500 >= 650 Da` by `+0.0626`** (`0.5168 -> 0.5794`) and **`>= 5 scans` by `+0.0294`** (`0.4656 -> 0.4950`),
- Set a **new all-time `NP500` 5-fold family-OOF record `0.67117`** (`+0.0122` on top of `e2e_v7 + kin2 + s1p_xe`!).

HOWEVER, our 5-second forensic check on `27144`/`27145` exposed **three exact, surgical training-loss bugs** that held back `v3-s1` (`<550 Da`, `H1`, and `Spearman`):
1. **Stale `Q=2048` FIFO queue collapsed `bi` to a rank-1 mass ring (`np500_bi = 0.1079`, `h1_bi = 0.0185`, `diag cos = 0.9813`, `top1_sv = 0.34`):** 2,094 stale different-mass negatives vs 1 same-formula rival starved all 6 layers of `GraphEncoder` + `MultiScanBagEncoder` of structural isomer supervision.
   - **FIX:** Drop the stale FIFO queue (`bi_queue_size = 0`) and replace with **Dual Fresh In-Batch `bi`**: `0.40 * bi_cross` (fresh symmetric owner-to-owner `B_q x B_q`) + **`0.60 * bi_iso_cent`** (donor-centered 16-way same-formula isomer CE + qce over ALL `(U, K_mem, C)` `switch1 + gen_far + corpus + DB` candidates!). Algebraically immune to `mols0`-vs-`mols1` prior, makes rank-1 mass-ring collapse mathematically impossible, and gives 16x denser same-formula supervision to both 6L towers!
2. **`ann_zero` on `S_perm` created a 1-bit dead-switch cheat (`train sd_perm = 0.010` vs `eval table_perm sd_perm = 0.103`, `diff-pmz rho = 0.3105`):** on real `table_perm`, `annotate(cand_formula, wrong_mz)` still finds accidental subformula matches.
   - **FIX:** Compute **bit-exact `annotate(cand_formula[bp], mz[src_q], deltas[src_q])`** in `TreeCrossBatchDataset` (`< 0.4 ms` CPU) and pass real `perm_ann` into `S_perm`, matching `eval.py` `table_perm` 100% bit-for-bit!
3. **Unnormalized L2 `gauge` (`l_off=0.40, l_t=0.80`) & `perm_var` shrank score variance 2-3x (`sd_v3 = 0.260` vs `v2 0.477`, `H1 heavy = 0.127` vs `0.369`, `ce_match` stalled at `0.926` vs `v2 0.496`):**
   - **FIX:** **Scale-invariant variance-ratio `gauge` & `L_perm_var`**, normalizing both by `stop_grad(row_std_right).clamp(min=0.5)` (`offdiag_gauge=0.20, truth_gauge=0.35, perm_var=0.50`) so shrinking `sd_right` gives ZERO reduction in `gauge` or `perm_var`!

### Analytic Compute & Memory Minimums (Exact Match to `27144` Measured Peaks)

- Identical model & batch geometry as `27144` (`U=24, K=2, C=16, P=96, A=80, S=6`, `B_perm=12`, `31,276,413` params): warm Inductor cache hit, **`~116 ms/step`**, measured `4.1 GiB` anon / `18.4 GiB` VRAM -> declare **`--memory-max 7.0G --vram 18.5 --cpus 4`**, `28m` limit (`stop_after_sec=1500` -> `~12,600` steps in Slice 1; Slice 2 resumes `12.6k -> 24k`).
- Split chained eval gates (`--after-success`): `nph1` (`6m`, `5.0G / 8.5G`) + `w1` (`8m`, `5.0G / 8.5G`), `eval_s_max=8, eval_p_max=128`.

### Pre-Registered Predictions & Falsifiers

1. **Hard Anti-Shortcut Gate (Mandatory Pass on Slice 1 BEFORE Slice 2!):**
   - Native `tc_score`: **`np500/table_perm <= 0.092`** (vs `v3 0.0964`), **`median Spearman(right, perm) <= 0.24`** (`diff-pmz <= 0.15`, vs `v3 0.3105`), **`sd_right >= 0.45+`** (no score-scale shrinkage!).
2. **`bi` Recovery & Standalone Jump (Slice 1, `~12.6k` steps):**
   - **`np500_table_k64_bi >= 0.42+`** (4x jump over `v3-s1 0.1079`!) and **`h1_bi >= 0.07+`** (4x jump over `v3-s1 0.0185`!).
   - **`NP500` k=64 standalone:** **`>= 0.575`** (`>= 650 Da >= 0.61+`, beating 7-epoch `S1-P`'s `0.566` in a single 25m slice!), `NP500` 5-fold family-OOF `v7 + k2 + s1p + tc` **`>= 0.675+`**!
   - **`H1-154` (`S=8, P=128`):** **`>= 0.165`** (2x jump over `v3-s1 0.0844`, beating `v2-hard 0.1350`, with `H1 heavy >= 0.085+`!).
   - **`W1 disjoint_1713`:** standalone **`>= 0.275`** (`np_c2_disj >= 0.135`), **`W1 noprov + tc` OOF lift `>= +0.009`**, **`W1 full + v7 + tc` OOF lift `>= +0.004–0.008`** on `disjoint_1713`!
3. **Slice 2 (`12.6k -> 24k` steps, only if Slice 1 passes all gates):**
   - Target `NP500 >= 0.61–0.64+`, `H1-154 >= 0.20–0.23+`, `W1 disjoint_1713 >= 0.32–0.36+`, `W1 full + v7 + tc` OOF lift `>= +0.008–0.015+` on `disjoint_1713`.
