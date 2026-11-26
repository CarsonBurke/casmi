---
date: 2026-11-26
line: gemini
arm: treecross-v2-hard
status: running
result: "unknown"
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
