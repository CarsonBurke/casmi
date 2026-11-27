---
date: 2026-11-26
line: gemini
arm: treecross-v3-clean
status: completed
result: "MIXED (PASS table_perm 0.09641 & ALL-TIME NP500 OOF 0.67117 & >=650 Da +0.0626; FAIL bi collapse 0.108 -> W1/H1 regression): Slice 1 (27144, 12,621 steps, 25.2m, 116ms/step, 4.1G/18.4G). NP500: tc=0.49813 (notree 0.49324, >=650 Da 0.5794 vs v2 0.5168 +0.0626!, >=5 scans 0.4950 +0.0294), table_perm=0.09641 PASS (<=0.100), Spearman=0.3302 (diff-pmz 0.3105, same-pmz 0.6996), 5-fold OOF v7+k2+s1p+tc=0.67117 (+0.0122 ALL-TIME RECORD!). Regressions: bi collapsed to rank-1 mass ring (np500_bi=0.1079, w1 e180_bi=0.0173, diag_cos=0.9813) due to stale Q=2048 FIFO queue without EMA, unnormalized gauge shrank score std 2-3x, ann_zero created 1-bit perm cheat -> H1=0.0844, W1 disj=0.1781. Skipped Slice 2; all 3 bugs fixed in treecross-v4-dualbi."
topics: architecture, inverse, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/data.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py
runs: runs/treecross/v3-clean
scratch: data/tmp/gemini_20261125/treecross_v3/
---

## 2026-11-26: treecross-v3-clean (gemini)

### Question

`TreeCross-v2-hard` (`16,518` steps = `0.6` epochs from random init) broke through the `W1 noprov disjoint_1713` wall (`+0.00488`, 11x `e2e_v7`; `pub_c2 +0.0148`, `np_c2 +0.0086`), beat 7-epoch `S1-P` by `+43%` on `W1 np_c2_disj` (`0.10476` vs `0.0733`), moved `W1 full + v7` positive (`+0.00160` disj / `+0.01675` strict), and pushed `NP500` 5-fold family-OOF to an all-time record `0.66850` (`Spearman(tc, v7) = 0.327`, `Spearman(tc, s1p) = 0.343`).

Our forensic autopsy + adversarial red-team audit (`0e8d54b5`) proved the **exact 4 upgrades** needed to turn `TreeCross` into a true step-change scorer that **clears BOTH anti-shortcut gates natively** AND jumps `+0.08–0.14` standalone while scaling `W1 full disjoint_1713` fusion:

1. **Dual Anti-Shortcut Objective (`L_perm_var` + Upgraded PoE + Cranks on `l_off`/`l_t` Gauge):**
   - `v2-hard` failed `table_perm = 0.1076` (`> 0.100`) and `Spearman(right, perm) = 0.4074` (`diff-pmz 0.398`, `same-pmz 0.561`) because `poe_head` only saw saturated 64-way `z_mol.detach()` at weight `0.25`, while `0.65 * ce_cent` cancelled shared same-formula spectral evidence against decoys.
   - **Fix (red-teamed against algebraic self-cancellation):**
     - `ce_match = 0.50 * ce_cent + 0.50 * ce_adj` with upgraded training-only `poe_head([z_mol, a_mean, log1p(n_atoms), log1p(n_frags)].detach())` at `poe_weight = 0.50` (discarded at eval!).
     - Checkpointed wrong-formula swapped-spectrum variance penalty **`L_perm_var = mean((S_perm - mean_c(S_perm))^2)` (`weight = 0.60`)** on a `25%` slice (`B_perm = 12` queries, cyclic shift `u -> (u+1)%U`, **zeroed `ann`** matching `table_perm`, exact GPU `match_fragments`) -> crushes `diff-pmz` `f_0(c)` (`0.398 -> <= 0.12`).
     - Strong same-formula gauge **`offdiag_gauge = 0.40, truth_gauge = 0.80`** -> crushes match-gated `same-pmz` `f_1(c)` (`0.561 -> <= 0.25`) at zero extra compute.
2. **Ambiguity-Gated On-the-Fly Cleaved-Bond Chemistry + Observed-Intensity Mass-Accounting Budget:**
   - Directly targets the `-0.1115` `>= 650 Da` gap vs `cut_only` (`Fwd-v2`) and `H1 >= 550 Da` (`0.0589`).
   - From `frag_mask` & `bond_adj` already on GPU (strictly excluding diagonal `5` and gating out `full_mol_union` corruption measured at `10.1%` on `>= 45` atoms!): 1-GEMM `in_border` / `out_border` cleaved-endpoint atom pooling + 8-dim cleaved bond-type (`single, multi, arom, heteroatom`) & unambiguity features (`is_unambig`, `cleaved_tot / best_cuts`, `not_full_union`).
   - 13-dim strictly spectrum-grounded **Observed-Intensity Budget**: `[w_0cut, w_1cut, w_2cut_clean, w_2cut_h2, w_subform_unexplained, w_unmatched, w_2c_excess (n_frags-adjusted), w_abs_err, w_unambig, per-scan e_min/mean/max/std]`.
3. **100% From-Scratch Clean + Symmetric Paired `Q = 2048` FIFO `bi` Queue (NO `S1-P` Warm-Start):**
   - Red-team disqualified `S1-P` init (no `MassRoPE`, no `1/sqrt(nnz)` FP norm, `136/176` W1 C1 overlap, destroys `rho = 0.343` orthogonality).
   - Symmetric `(z_spec_q, z_mol_q, hash_q)` ring buffer (`Q = 2048`, `16 MB` VRAM, exact `truth_hash` duplicate masking, dynamic fill from step `400`, `bi_weight = 0.40`) raises clean owner-only `bi` negatives **32x (`64 -> 2,096`)** while keeping `0/2,750 W1` leak-free purity and full orthogonality.
4. **Heavy-NP & Multi-Scan Scaling + Zero-Sync GPU Fragment Matching:**
   - `U = 24, K = 2, C = 16` (`B_q = 48, N_pair = 768`), **`P = 96, A = 80, S = 6`** train (`eval_s_max = 8, eval_p_max = 128, A = 96` eval -> cuts heavy-NP atom truncation `-57%` to `-79%` and doubles H1/NP500 multi-scan coverage!).
   - Replaced per-scan `torch.nonzero` GPU-CPU sync loops in `GpuFragmentAssembler` with ONE batched `match_fragments` call + disjoint `index_add_` (handles both real and swapped-perm pairs in `< 1.0 ms`).

### Analytic Compute & Memory Minimums (Measured via 20-Step GPU Profile `27140`)

- `GpuMoleculeStore`: `2,789,779` active clean molecules (`mols0 + mols1 + mols5 + mols6`), **`7.45 GiB` VRAM** loaded in **`28.8 s`**.
- **Measured `27140` profile (`U=24, K=2, C=16, P=96, A=80, S=6`, `B_perm=12`, per-layer + perm checkpointing, `31,276,413` params):**
  - Median step time: **`122.11 ms/step`** (`120.4 ms/step` steady state; `data=0.60ms`, `asm=5.02ms`, `fwd=26.43ms`, `bwd=75.28ms`, `opt=13.16ms`; zero recompiles, zero NaNs).
  - Measured peaks: **`5.2 GiB` anon** (`8.1 GiB` incl. page cache; declare `--memory-max 7.0G`), **`15.60 GiB` allocated / `17.7 GiB` reserved VRAM** (declare **`--vram 18.5`**).
- **Budget:** Slice 1 (`0 -> ~12k` steps, `--steps 24000 --stop-after-sec 1500`, `28m` limit, strictly `<= 30m`) + two split `--after-success` eval gates (`s1-nph1`: `6m`, `5G/8.5G`; `s1-w1`: `8m`, `5G/8.5G`). Slice 2 (`~12k -> 24k`) launches only after Slice 1 clears the anti-shortcut gate!

### Pre-Registered Predictions & Falsifiers

1. **Hard Anti-Shortcut Gate (Mandatory Pass on Slice 1 BEFORE Slice 2!):**
   - Native `tc_score`: **`np500/table_perm <= 0.095`** (hard gate `<= 0.100`, vs `v2 0.1076`), **`median Spearman(right, perm) <= 0.25`** (`diff-pmz <= 0.15`, `same-pmz <= 0.30`, vs `v2 0.4074`), **`contrast MRR >= 0.48+`**.
2. **Slice 1 (`~13k` steps, `~25 min`) Standalone & Fusion Targets:**
   - **`NP500` k=64 standalone:** **`>= 0.560`** (`tc_bi >= 0.42+`, `>= 650 Da >= 0.57+`, `>= 5 scans >= 0.53+`) and `table_k64 > notree`.
   - **`NP500` 5-fold family-OOF:** `v7 + k2 + s1p + tc` **`>= 0.670+`** (new all-time record).
   - **`H1-154` (`eval_s_max=8, p_max=128`):** **`>= 0.175`** (`>= 550 Da >= 0.11+`, ~2x `v2 0.0589`).
   - **`W1 disjoint_1713`:** standalone **`>= 0.275`** (`np_c2_disj >= 0.135`), **`W1 noprov + tc` OOF lift `>= +0.008–0.012`**, **`W1 full + v7 + tc` OOF lift `>= +0.004–0.008`** on `disjoint_1713`!
3. **Slice 2 (`13k -> 26k` steps, ~1.0 epoch, only if Slice 1 passes anti-shortcut gate):**
   - Target `NP500 >= 0.60–0.63+`, `H1-154 >= 0.20–0.23+`, `W1 disjoint_1713 >= 0.32–0.36+`, `W1 noprov + tc >= +0.015+`, `W1 full + v7 + tc >= +0.008–0.015+` on `disjoint_1713`!
4. **Falsifiers:**
   - If `27034` profile exceeds `21.5 GiB` VRAM or `135 ms/step`, tune `U` or `a_max`/`p_max` BEFORE launching Slice 1.
   - If Slice 1 still fails `table_perm <= 0.100` or `Spearman <= 0.28`, stop before Slice 2 and diagnose whether `L_perm_var` weight (`0.60 -> 1.20`) or `budget_proj` is leaking.


### Measured Results (Slice 1: `27144`, `27145`, `27148`; Slice 2 Skipped for `v4-dualbi`)

- **Training (`27144`):** `12,621 / 24,000` steps (`stop_after_sec=1500`, `116 ms/step`, `4.1 GiB` anon / `18.4 GiB` VRAM, 83% GPU busy). Final step `12,600`: `ce_match=0.9262`, `qce=0.1716`, `gauge=0.3670`, `poe_ce=0.8360`, `perm_var=0.0002`, `bi=3.1335`, `top1_raw=0.7798`, `top1_cent=0.7690`.
- **Eval (`27145` NP500/perm/H1 `94.5s` `2.1G/8.5G`, `27148` W1 `283.2s` `2.4G/8.5G`, `eval_s_max=8, eval_p_max=128`):**

| Panel / Metric | `TreeCross-v2-hard` (16.5k) | `TreeCross-v3-s1` (12.6k) | Delta / Verdict |
|---|---:|---:|---|
| **`NP500` k=64 standalone (`tc_score`)** | `0.50685` | `0.49813` (`notree 0.49324`) | `-0.0087` overall, **BUT `>= 650 Da` jumped `+0.0626` (`0.5168 -> 0.5794`)** and **`>= 5 scans` jumped `+0.0294` (`0.4656 -> 0.4950`)**! |
| **`NP500` k=64 (`tc_bi`)** | `0.32322` | **`0.10789`** | **FATAL BUG:** rank-1 mass-ring collapse (`diag_cos=0.9813`, `top1_sv=0.34`) from stale un-momentumized `Q=2048` FIFO queue! |
| **`NP500/table_perm` k=64 (`<= 0.100`)** | `0.10764` | **`0.09641`** | **PASS (`-0.0112`, first clean native pass!)** |
| **`NP500` median `Spearman(right, perm)`** | `0.4074` | **`0.33024`** (`diff 0.3105`, `same 0.6996`) | `-0.0772` better, still `> 0.300` due to `ann_zero` 1-bit dead-switch (`train sd_perm=0.01` vs `eval 0.103`) |
| **`NP500` 5-fold family-OOF `v7+k2+s1p+tc`** | `0.66446` | **`0.67117`** | **`+0.0067` over `v2`, `+0.0122` over `v7+k2+s1p` (ALL-TIME RECORD!)** |
| **`H1-154` (0% CE)** | `0.13504` | `0.08440` (`bi 0.01855`, `heavy 0.01534`) | Regressed due to collapsed `bi` + 2-3x score-scale shrinkage (`H1 heavy sd 0.127` vs `0.369`) |
| **`W1 disjoint_1713` standalone** | `0.23793` | `0.17806` (`e180 0.4255`, `pub 0.1320`, `np 0.0228`) | Regressed due to 12.5x `bi` collapse (`e180_bi 0.0173` vs `0.2170`) + unnormalized gauge shrinkage (`sd 0.583` vs `1.001`) |

### Decision
Skip Slice 2 on `v3-clean` — all three verified bugs (`Q=2048` stale-queue rank-1 `bi` collapse -> dual fresh `bi_cross + bi_iso_cent`; `ann_zero` 1-bit cheat -> bit-exact `annotate()` `perm_ann`; unnormalized L2 gauge score shrinkage -> scale-invariant variance-ratio `gauge`/`perm_var`) are fixed in `2026-11-26_gemini_treecross-v4-dualbi.md`.
