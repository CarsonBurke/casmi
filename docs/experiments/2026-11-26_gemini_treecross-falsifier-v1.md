---
date: 2026-11-26
line: gemini
arm: treecross-falsifier-v1
status: running
result: "unknown"
topics: architecture, inverse, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/data.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py
runs: runs/treecross/falsifier-v1
scratch: data/tmp/gemini_20261125/treecross_v1/
---

## 2026-11-26: treecross-falsifier-v1 (gemini)

### Question

Every `Omni v4`-backed `IsoFormer-E2E` (`v5–v8`) hit a structural collinearity ceiling inside `W1 full`: `E2E v7`'s `+.0163` lift on `strict_2736` came 100% from `exact_1023` (`+.0443`) while **`disjoint_1713` lift is `-0.0004` (exact null)**, because `W1 full` already contains `Omni` and `E2E` shares `Omni v4`'s forward-kinetics representation and runs `15–25x` fewer pairs/sec than `inverse`. Meanwhile, `s1p_xe` — a completely independent discriminative cross-attention scorer — adds **`+.0253` on `NP500`** (`e2e_v7 .6250 -> e2e_v7 + s1p_xe .6503`, `w=0.909`, 2x `v7`!) despite scoring 1 scan at a time, 1 candidate at a time, with legacy union masks, no fragmentation-tree overlap, no cut-free formula-difference attention, no `Atom <- Peak` accounting, and an unguarded `f(c)` prior (`rho=.70`, `~12%` of lift).

Can **`TreeCrossFormer`** — a clean, zero-`Omni-v4`-collinearity, **Multi-Scan Bidirectional Fragmentation-Tree Cross-Attention** architecture trained on the full leak-safe `245,077`-molecule / `1,642,415`-spectrum (`22,245` multi-owner formula groups, `1.03M` clean DB decoys) `inverse_store` corpus — break BOTH walls simultaneously?

Core architectural mechanisms tested in `treecross-falsifier-v1`:
1. **Multi-scan bag encoder (6L, `d=384`)** with exact float64 `MassRoPE`, `scan_pair_mlp` cross-CE breakdown bias, `q_strip_density` (zero peak-density features; 40% random top-30+1% truncation + 50% bag CE dropout).
2. **Leak-proof CountFP-seeded `GraphTowerNoLeak` (6L, `d=256`, `hidden=1024`)**: `1/sqrt(nnz)` normalized CountFP + `fp_bit_dropout=0.30`, with `glob` strictly dropped before CrossHead KV so `Peak -> Atom` attends ONLY to heavy atoms.
3. **Cut-free MIST pair bias (`B_mist`) + 0.08-ms Fragmentation-Tree overlap bias (`B_tree` from `O = M @ M.T`)**: teaches parent-daughter containment (`O_ij / |A_j|`), complementary cleavage (`O_ij == 0` & `|A_i|+|A_j| <= N_atom`), Jaccard overlap, and exact formula differences `f_i - f_j` + cascade subset + cross-CE breakdown across all `(P, P)` peak pairs.
4. **3 factorized bidirectional `TreeCrossAxial` layers**: `Peak -> Atom` + `Peak <-> Peak (MassRoPE + B_mist + B_tree)` + bidirectional `Atom <- Peak` + 1-hop `BondNeighborAttn` (propagating corroboration/falsification across chemical bonds) + `CandComparativeBlock` (comparing candidates at every peak AND post-pool).
5. **Anti-shortcut donor-centered objective (`(U=32, K=2, C=16)`)**:
   - Formula-group donor-centered matching (`ce_match + 0.50 * qce`) + explicit `offdiag_gauge=0.15` + `truth_gauge=0.20` (algebraically penalizes query-independent candidate prior `f(c)`!).
   - Training-only detached `poe_head(stop_grad(z_mol))` (`poe_ce=0.25`, discarded at eval!) absorbs DB-vs-corpus prior cleanly without leaking into the scorer.
   - Cross-formula symmetric `bi` InfoNCE (`0.50`, `tau <= 25`) + truth-only cut-free peak intensity/subformula anchor (`0.20`).
6. **Hardware-efficient GPU-resident `GpuMoleculeStore`**: compacts ONLY the `245k` clean owners + `1.03M` active clean DB decoys into `~3.9 GiB` VRAM (zero random SSD seeks after ~4 s startup, `< 3 ms` CPU batch prep, `< 2 GiB` host anon).

### Analytic Compute & Memory Minimums (Pre-Run Estimate & Profile Measurements)

- **Measured GPU profile progression (`26824 -> 26833 -> 26835`):**
  - `26824` (`96x96`, `device_lrs` fixed): `313.65 ms/step`, `19.6 GiB` VRAM, `3.6 GiB` anon.
  - `26833` (`64x64` train / `96x96` zero-shot eval; `99.1%` of corpus & `99.2%` of decoys have `<= 64` heavy atoms): `194.9 ms/step` (`fwd=26.7ms`, **`bwd=135.6ms` — 5.1x fwd!**), `14.9 GiB` VRAM.
  - `26835` (replaced 4M-thread `bond_bias` & `frag_code_emb` embedding `atomicAdd`s with head-major one-hot matmul): **`bwd` dropped `2.91x` (`135.6 -> 46.6 ms`, `2.19x` of `fwd=21.2ms`!)**, hot step time = **`82.2 ms/step`** (`data=0.8ms asm=5.1ms fwd=21.8ms bwd=46.5ms opt=8.0ms`), peak VRAM = **`13.62 GiB` (`14.6 GiB` RSS)**, peak anon = **`4.0 GiB`**.
- **Falsifier fit budget (`12,000` steps, `U=32, K=2, C=16, P=64, A=64`, `workers=3, prefetch_factor=4` -> `12.29M` isomer pairs, `~85x` `E2E v7`'s pair count!):**
  - Predicted runtime: `12,000 * 0.085–0.100 s` = **`17–20 min` hot + `~1 min` load/warm-compile = `18–21 min`** (limit `26m`, `stop_after_sec=1440`, strictly `<= 30m`).
  - Declarations from `26835` measured peaks (`4.0 GiB` anon, `14.6 GiB` VRAM): **`--memory-max 5.5G --vram 16.5 --cpus 4`** (Priority 2, leaves `13.5 GiB` VRAM free on 5090!).
- **Eval gate (`casmi.treecross.eval`, `--after-success`):** zero-RDKit GPU eval at full `96x96` across `np500/table`, `np500/table_perm`, `B_tree=0` ablation, `H1-K128 (154)`, and `W1 (2,736 / 1,713 disjoint)` (`--memory-max 5.0G --vram 12.0 --cpus 3`, `12m` limit).

### Pre-Registered Predictions & Falsifiers

1. **Hard Anti-Shortcut Gate (`np500/table_perm`, true `kin2.parquet` k=64):**
   - **`table_perm <= 0.100`** (strict falsifier: fail if `> 0.110`; compare `s1p_xe` ~`0.12–0.14`).
   - **Within-query `right-vs-perm` Spearman `<= 0.30`** (compare `s1p_xe` `0.70`!).
   - **`right - perm` contrast MRR** stays within `0.015` of standalone `right` MRR.
2. **Standalone + Orthogonal Fusion Lift (Step-Change Gate):**
   - **Standalone `NP500` (kin2 top-64):** **`>= .605`** (after only 15k steps / ~16 min!) and **`np500_table_k64 > np500_table_k64_notree`** (proving `B_tree` contributes measurable lift).
   - **5-fold family-OOF `e2e_v7 + TreeCrossFormer` on `NP500`:** **`>= .662+`** (beating `e2e_v7` `.6250` by **`>= +.037`** and beating `e2e_v7 + s1p_xe` `.6503` by **`>= +.012`**!).
   - **`W1 disjoint_1713` fusion lift:** **`full_plus_tc25` lifts `>= +.012` over `full`** (breaking the `-0.0004` `E2E v7` collinearity wall!), AND `v7_plus_tc50` lifts `>= +.020` over `e2e_v7`, AND `np_c2_disj` standalone `>= .28+` (vs `pretrain-qbag-v3`'s `.009`).
   - **`H1-K128` (0% CE):** standalone `>= .19+`.
3. **Falsifiers & Branching:**
   - **If `table_perm > 0.105` or `Spearman > 0.35`:** CountFP seed leaked prior despite `1/sqrt(nnz) + bit_dropout=0.30 + gauge + PoE` -> immediately run clean A/B with `--no-fp-seed` (`mol_tower=graph_nofp`) and/or stronger `offdiag_gauge=0.30`.
   - **If `W1 disjoint_1713` fusion lift `< +.005` or `e2e_v7 + tc < .650`:** inspect `B_tree=0` vs `B_mist=0` and `W1 top-30` density correlation before scaling.
   - **If ALL gates PASS:** scale to 2–3 resumable 20-min slices (`45k–60k` steps) + add `mols5`/`mols6` hard/switch near-isomer rivals (`1-switch` edits!) + fuse with `IsoFormer-E2E v9` -> target `NP500 >= .68–.70+` and `W1 full disjoint_1713 >= +.02–.03+`.
