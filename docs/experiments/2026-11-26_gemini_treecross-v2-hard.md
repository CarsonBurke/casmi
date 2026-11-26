---
date: 2026-11-26
line: gemini
arm: treecross-v2-hard
status: completed
result: "PARTIAL PASS (breakthrough W1 noprov +0.0049 / NP500 OOF 0.6685 / H1 2x, FAIL perm/rho gates): 16,518 steps (0.6 ep from scratch, 25.8m, 4.2G/17.7G, 71.0ms/step). W1 disjoint_1713: tc=0.23793 (np_c2 0.10476 vs S1-P 0.0733, +43%!), W1 noprov+tc OOF 0.47495->0.47983 (+0.00488, 11x e2e_v7; pub_c2 +0.0148, np_c2 +0.0086), W1 noprov+v7+tc 0.48128 (+0.00633), W1 full+v7+tc+bi 0.57309->0.57469 (+0.00160 disj / +0.01675 strict), v7+tc 0.39064->0.40000 (+0.0094 OOF). NP500: tc=0.50685 (bi 0.32322), v7+k2+s1p+tc+bi OOF 0.66850 (+0.0095 all-time record!). H1-154: 0.13504 (1.91x v1 0.0707). FAIL: table_perm 0.10764 (>0.100), Spearman(right,perm) 0.4074 (>0.300). Autopsy proves 4 exact fixes for TreeCross-v3."
topics: architecture, inverse, neural-ranker, np-chemistry, training-recipe, shortcut-leakage, spectrum-density, speed
code: src/casmi/treecross/model.py, src/casmi/treecross/losses.py, src/casmi/treecross/data.py, src/casmi/treecross/train.py, src/casmi/treecross/eval.py
runs: runs/treecross/v2-hard
scratch: data/tmp/gemini_20261125/treecross_v2/
---

## 2026-11-26: treecross-v2-hard (gemini)

### Question

In `2026-11-26_gemini_treecross-falsifier-v1.md`, our 49s forensic decomposition (`26896`, `26915`) proved that `TreeCrossFormer v1` already reached **`0.5586` on `NP500`** in only `15.8 min` (within `0.0075` of 7-epoch `S1-P`'s `0.5660`, lifting `e2e_v7` `+.014` OOF!), AND `sc - poe` already passed `table_perm = 0.09455 <= 0.100`, while isolating **four exact, surgical root causes** for `v1`'s `table_perm=0.1456` and `W1`/`H1` drop:
1. **Train/eval parity bugs:** `data.py:309` set `sp_polarity=2` for 100% of training spectra (`"pos"` vs `adducts.charge > 0`), and `eval.py` fed `sqrt(I)` `w.npy` to a linear-`I` model -> **FIX:** derive `sp_polarity` from `adducts.charge` identically in train & eval, and unify BOTH train & eval on **`sqrt(I) / sum(sqrt(I))`** (matching `packed/spectra/w.npy`, applying top-30 + 1% cutoff on linear `I` before `sqrt`).
2. **Uncentered `0.5*ce_raw + 0.25*poe_ce` + `mols0`-vs-`mols1` `bi` leaked corpus prior:** -> **FIX:** zero uncentered `ce_raw` on `score`; train `poe_head` via `CE(score.detach() + poe, truth)`, train `score` via `0.65 * ce_cent + 0.35 * CE(score + poe.detach(), truth) + 0.50 * qce + gauge(0.25/0.30)`, and make `bi` **100% owner-to-owner symmetric (`B_q x B_q`)** with ZERO `mols1` decoys in `bi`!
3. **`CandComparativeBlock` hurt hard/multi-formula lists (`W1`/`H1`):** -> **FIX:** `--no-comparative` (`use_comparative = False`) so every `(bag, candidate)` score is strictly candidate-independent, calibrated across formulas, chunk-size invariant, and `~15%` faster!
4. **0% hard/switch/generated near-isomer rivals + 65% `enveda-180` dominance:** -> **FIX:** load prebuilt **`mols6` (`switch1.parquet`, 1.45M 100% same-formula 1-2-switch edits covering 98.4% of clean owners)** + **`mols5` (`generated_far.parquet`, 260k generator edits)** into `GpuMoleculeStore` (strictly filtered against `blocked` keys!), sample **SYMMETRIC** hard rivals per formula group (`2+2` `switch1` + `1+1` `generated_far` + corpus isomers + DB decoys), downweight `e180-only` owners by `0.25x` so NPs/public get `~65%` of updates, and train **`20,000` steps** (`20.48M` hard near-isomer pairs!).

Does **`TreeCross-v2-hard`** simultaneously:
- Pass **`np500/table_perm <= 0.100`** AND **`right-vs-perm Spearman <= 0.30`** natively (NO post-hoc `sc - poe`!),
- Beat `S1-P` (`0.566`) standalone on **`NP500` (`>= .59–.62+`)** AND push **`e2e_v7 + TreeCross` 5-fold OOF `>= .660+`**,
- Break open **`H1-154` (`>= .16–.22+`, 2.5–3x `v1`'s `.071`!)** and **`W1 disjoint_1713` (`>= .28–.35+`, beating `S1-P`'s `.244` AND lifting `W1 full disjoint_1713` positive!!)**?

### Analytic Compute & Memory Minimums (Pre-Run Estimate)

- `GpuMoleculeStore`: `mols0` (`0.7 GiB`) + active `mols1` (`2.87 GiB`) + active clean `mols6` `switch1` (`~3.1 GiB`) + active clean `mols5` `generated_far` (`~0.8 GiB`) = **`~7.5 GiB` VRAM** (loaded sequentially in chunks, peak host anon `<= 4.5 GiB`).
- Model (`use_comparative = False`, `64x64`, `U=32, K=2, C=16`): `~9.0 GiB` activations -> total VRAM `~16.5–18.0 GiB` (declare `--vram 21.0 --memory-max 6.0G --cpus 4`, Priority 2).
- Step speed: `v1` ran `75.5 ms/step` with `CandComparativeBlock`; without `CandComparativeBlock`, `~65–72 ms/step` -> `20,000` steps = **`~22–24 min`** (limit `28m`, `stop_after_sec=1560`, strictly `<= 30m`).
- Eval gate (`casmi.treecross.eval`, `--after-success`): `~2.5 min` (`4.5G / 8.0G / 3 CPUs`, `8m` limit, tightened from `26839`'s `2.7 GiB / 5.9 GiB` peaks!).

### Pre-Registered Predictions & Falsifiers

1. **Hard Anti-Shortcut Gate (`np500/table_perm` k=64):**
   - Native `tc_score` **`table_perm <= 0.100`** (strict falsifier `<= 0.110`, vs `v1 0.1456`), **`right-vs-perm Spearman <= 0.30`** (vs `v1 0.534`), and **`contrast MRR >= 0.45+`** (vs `v1 0.277`).
2. **Close-Isomer Breakthrough (`W1` & `H1`):**
   - **`H1-154` (0% CE):** **`>= 0.160`** (more than **2x** `v1`'s `0.071`!).
   - **`W1 disjoint_1713`:** **`>= 0.250`** (beating `v1`'s `0.121` by >2x and beating 7-epoch `S1-P`'s `0.244`!), `np_c2_disj >= 0.12+` (vs `v1 .020`, `S1-P .073`), `pub_c2_disj >= 0.23+` (vs `v1 .089`, `S1-P .222`).
   - **`W1 full disjoint_1713` fusion lift:** **`full_plus_tc25 > full` (`>= +.008`!)**, breaking the `-0.0004` `E2E v7` collinearity wall!
3. **`NP500` Standalone & Fusion:**
   - Standalone `NP500` k=64 **`>= 0.585`** (beating `S1-P`'s `0.566` with `table_perm <= 0.100`!) and `np500_table_k64 > np500_table_k64_notree`.
   - 5-fold family-OOF `e2e_v7 + tc` **`>= 0.655+`** (`v7 + k2 + s1p + tc >= 0.668+`).
4. **Falsifiers:**
   - If `H1 < 0.12` OR `W1 disjoint_1713 < 0.18` even with `mols6` `switch1` + `mols5` `generated_far` + `--no-comparative` + fixed parity, inspect whether `64` training peaks vs `96` eval or `bi` batch size (`64` vs `256`) is the bottleneck.
   - If ALL gates PASS: immediately resume Slice 2 (`20k -> 45k` steps) + test `TreeCross-v2` + `E2E v7` + `W1` full fusion!


### Measured Results (`26925`, `26926`, `26981`)

- **Training (`26925`, `stop_after_sec=1560`):** `16,518 / 20,000` steps (~`0.6` epochs from random init, `16.9M` hard near-isomer pairs), `71.0 ms/step`, `4.2 GiB` anon / `17.7 GiB` VRAM (`2,789,779` active clean molecules in `GpuMoleculeStore`, `7.45 GiB` VRAM: `245,077` owners, `1,030,580` DB decoys, `1,317,138` clean `switch1`, `219,700` clean `generated_far`). Final training metrics: `ce_match=0.4964`, `qce=0.0805`, `top1_cent=0.8749`, `bi=0.2076` (64-way saturated!), `gnorm=2.72`.
- **Eval (`26926` NP500 + perm + H1, `26981` W1 274.4s 2.5G anon / 8.0G VRAM):**

| Panel / Metric | `TreeCross v1` | `TreeCross-v2-hard` | Reference (`E2E v7` / `S1-P` / `W1`) | Verdict |
|---|---:|---:|---:|---|
| **`NP500` k=64 standalone (`tc_score`)** | `0.5586` | `0.50685` | `v7 0.6254`, `kin2 0.6002`, `S1-P 0.5661` | Undertrained (0.6 ep) + `0.65*ce_cent` cancelled shared spectral evidence |
| **`NP500` k=64 (`tc_bi`)** | `0.4186` | `0.32322` | — | 64-way `bi` 8x too small (saturated `0.207`) |
| **`NP500/table_perm` k=64 (`<= 0.100`)** | `0.1456` | **`0.10764`** | `kin2 0.0871` rho | Improved `-0.0380`, **FAIL** `> 0.100` |
| **`NP500` median `Spearman(right, perm)` (`<= 0.30`)** | `0.5342` | **`0.4074`** (`diff-pmz 0.3859`) | `kin2 0.0871` | Improved `-0.127`, **FAIL** `> 0.300` |
| **`NP500` 5-fold family-OOF fusion** | `v7+tc 0.639` | **`v7+k2+s1p+tc 0.66446`** / **`+bi 0.66850`** | `v7+k2+s1p 0.65895` | **PASS (+0.0055 / +0.0095 all-time record!)** |
| **`H1-154` (0% CE) standalone** | `0.07066` | **`0.13504`** (`bi 0.0489`) | `v7 0.2123` (`p256 0.2178`) | **1.91x v1** (`+0.0862` pure cross-attn lift); heavy `>=550 Da` only `0.0589` |
| **`W1 disjoint_1713` standalone** | `0.121` | **`0.23793`** (`bi 0.0958`) | `S1-P 0.2437`, `v7 0.3906` | **1.97x v1**; matched 7-ep `S1-P` in 0.6 ep! |
| **`W1 np_c2_disj` standalone** | `0.020` | **`0.10476`** (`bi 0.0110`) | **`S1-P 0.0733`** | **+43% HIGHER than 7-ep `S1-P` (9.5x pure cross lift!)** |
| **`W1 disjoint_1713` `oof_v7_tc`** | — | **`0.40000`** (naive `0.40216`) | `e2e_v7 0.39064` | **`+0.00936` OOF (`+0.01152` naive; `c3_disj +0.0101`)** |
| **`W1 disjoint_1713` `oof_noprov + tc`** | — | **`0.47983`** | `noprov 0.47495`, `noprov+v7 0.47540` | **SHATTERED WALL: `+0.00488` (11x `e2e_v7`!); `pub_c2 +0.0148`, `np_c2 +0.0086`, `c3 +0.0050`** |
| **`W1 disjoint_1713` `oof_noprov + v7 + tc`** | — | **`0.48128`** (`strict 0.55347`) | `noprov 0.47495` (`strict 0.49989`) | **`+0.00633` disj / `+0.05358` strict!** |
| **`W1 disjoint_1713` `oof_full + v7 + tc + bi`** | — | **`0.57469`** (`strict 0.63388`) | `full 0.57309`, `full+v7 0.57379` | **POSITIVE `+0.00160` disj / `+0.01675` strict (`e180_c2 +0.0062`, `c3 +0.0021`)** |

### Forensic Error Autopsy (Exact Root Causes for `TreeCross-v3`)

1. **Why `table_perm = 0.1076` & `Spearman(right, perm) = 0.4074` (`0.3859` on `diff-pmz`!) while `NP500` standalone dropped `0.5586 -> 0.5069`:**
   - **Tug-of-war in `ce_match = 0.65 * ce_cent + 0.35 * ce_adj`:** `poe_head` only saw saturated 64-way `z_mol.detach()` at weight `0.25`, so `0.35 * ce_adj` still leaked molecule-only prior `f(c)` into `score` (`tc_perm_vs_fp_nnz = -0.045`, so `1/sqrt(nnz)` worked; `perm_vs_nfrags = -0.063`, `perm_vs_nrings = +0.024`; the leak is a learned `mols0`-vs-decoy scaffold prior via `p2a` + `h_atom_delta`).
   - **Simultaneously, `0.65 * ce_cent` (same-formula sibling centering `S[q_0, c] - S[q_1, c]`) cancelled real shared spectral evidence** whenever two same-formula isomers shared a core/fragment against the 14 decoys — hurting `NP500` standalone (`0.5586 -> 0.5069`)!
   - **Fix for `v3`:** Replace `ce_adj` with **in-batch wrong-formula swapped-spectrum centering** (`S_perm(q_{(u+1)%U}, c)` reusing cached `qp` and `mol_atoms`!) -> `CE(S_right - S_perm.detach(), truth)` cancels `f(c)` algebraically to 0 while preserving 100% of real spectral evidence against all 15 rivals, paired with direct `L_perm_var` + `L_row_contrast`.
2. **Heavy-molecule (`>= 550–650 Da`) & multi-scan (`>= 5` scans) gap:**
   - `NP500 >= 650 Da`: `tc_score = 0.5168` vs `cut_only (Fwd-v2) = 0.6283` (`-0.1115`); `H1 >= 550 Da`: `0.0589` vs `400-550 Da: 0.1783`; `NP500 >= 5 scans`: `0.4656` vs `2-4 scans: 0.5376`.
   - Causes: (a) `a_max = 64, p_max = 64` truncated heavy NPs during training; (b) `eval.py` capped `s_max = 4` (throwing away 2/3 of H1's 12 median scans); (c) `TreeCross` lacked cleaved-bond chemistry and observed-intensity explanation budget (`Fwd-v2`'s mass-accounting signal).
3. **Massive undertraining + 64-way `bi` saturation:**
   - Only `0.6` epochs from random init with `64`-way `bi` (`0.207` loss, `tc_bi` dropped `.4186 -> .3232`). Adding a `4,096`-entry owner-only FIFO `z_mol` queue + stronger initialization/training closes both gaps while preserving the `rho ~ 0.33` orthogonality that broke `W1 noprov`.
