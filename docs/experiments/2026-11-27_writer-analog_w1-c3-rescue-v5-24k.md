---
date: 2026-11-27
line: writer-analog
arm: w1-c3-rescue-v5-24k
status: running
result: unknown
topics: writer, analogs, c3-absent-truth, generation, formula-adduct, kaggle-serving
---

## 2026-11-27: w1-c3-rescue-v5-24k (writer-analog)

### Prior findings searched
`python -m casmi.records find w1-c3-rescue analog-v5-24k core-decorator`:
- `2026-11-26_writer-analog_w1-c3-rescue.md`: `analog_v4_24k` (512 draws, K128 `full_analog_mixed` blind formulas) rescued `399/531 (75.14%, @48=72.1%)` `parent_absent` + `32/111 (28.8%)` `k128_pruned` under `blind_top1`, rising to **`414/531 (77.97%)` + `36/111 (32.4%)`** under `blind_top3` (`oracle_top1 425/531 = 80.04%`; top-48 ceiling `+0.1535` W1 MRR; writer-only gated `+0.03442`).
- `2026-11-27_writer-analog_analog-v5-24k.md`: `analog_v5_24k` shattered W1 `boardw +2q` (`0.75672 -> 0.77280, +0.01609`), NP500 C3 `@512` (`205 -> 221/500`), and `FormulaHead` blind recall on W1's `531` parent misses (`k128_plus_fh_slot3` lifts Top-3 `510 -> 520/531 = 97.93%`, cutting Top-3 formula misses nearly in half from `21 -> 11`). Also proved high orthogonality (`Spearman 0.785–0.811`) vs `analog_v4_24k`, with `v4_24k | v5_24k | CoreDec-v2 (2-tier)` reaching `267/500 (53.4%)` on NP500.

### Question
1. How much W1 `parent_absent` (`n=531`) & `k128_pruned` (`n=111`) blind C3 rescue does `analog_v5_24k` + `FormulaHead` `k128_plus_fh_slot3` routing achieve standalone vs `analog_v4_24k`, and how much combined W1 strict/disjoint C3 portfolio reach & ceiling (`+` gated/routed net W1 MRR) do we gain from **`v4_24k + v5_24k + 2-tier CoreDecorator-v2 + k128_plus_fh_slot3`**?
2. What is the exact Kaggle serving weight and runtime footprint of `analog_v5_24k` + `FormulaHead` (+ `CoreDecorator-v2`)?

### Predictions (pre-run)
1. **`analog_v5_24k` + `k128_plus_fh_slot3` W1 C3 rescue (`w1_c3_rescue.py`, 892 queries, 11 x 64 draws = ~6 min GPU, `--memory-max 6.5G --vram 11 --cpus 4`):**
   - `blind_top3` (`k128_plus_fh_slot3`, `520/531 = 97.93%` formula coverage vs `v4`'s `510/531 = 96.05%`): standalone `analog_v5_24k` hits `~395–415/531` (`74–78%`) `parent_absent` (slightly higher on `pub` and lower on `e180` than `v4_24k`, matching `v5_24k`'s W1 cell profile) and `>= 35/111` `k128_pruned`.
   - **Combined `v4_24k | v5_24k` (`k128_plus_fh_slot3`) union:** lifts `parent_absent` blind reach from `414/531 (78.0%)` -> **`>= 438/531 (82.5%+)`** (SURPASSING `v4_24k`'s `oracle_top1` `425/531` purely blindly!!), and `k128_pruned` from `36 -> >= 46/111 (41%+)`.
2. **2-tier `CoreDecorator-v2` on W1 `531` `parent_absent` (`prep` ~45s CPU, `decode` ~120s GPU at `5G` VRAM, `canon` ~8m CPU):**
   - Standalone blind top-1 reach `>= 260/531` (`49%+`), adding **`>= +12` brand-new rescues** on top of `v4_24k | v5_24k` -> **`>= 450/531 (84.7%+)`** strictly blind 3-engine C3 reach on W1 `parent_absent` (top-48 W1 MRR ceiling `>= +0.170` vs `v4` `+0.1535`, with strict and disjoint scope breakdown!).
3. **Kaggle serving footprint:** `analog_v5_24k/best.pt` is `61.16M` params (`~122 MB` in bf16/fp16 vs `245 MB` fp32); `FormulaHead` adds `< 0.5 ms/query` (amortized ~`3.5M` extra params inside the same backbone); Q32 C3 decode runs `~120–160 draws/s` on 5090 (`~25–35 draws/s` on T4/L4).

### Treatment & Control
- **Control:** `w1_c3_rescue_v4_24k` (`analog_v4_24k`, K128 `full_analog_mixed` blind formulas, `414/531` `blind_top3`, `425/531` `oracle_top1`).
- **Treatment:**
  1. `w1_c3_rescue_v5_24k`: `analog_v5_24k/best.pt` + `--formula-routing eval/analog_v5_24k/formula_head/w1_misses_formula_routing.parquet --routing-mode k128_plus_fh_slot3` (exact same 892-query W1 cohort, exact same 512-draw budget).
  2. `eval/core_decorator_v2_2tier` on `w1_pa` (`531` parent-absent queries, strictly blind top-1 formula, strictly non-truth donors, 2-tier 4-close + 4-deep core bank, 8 cores x 64 draws = 512 draws).
  3. Combined strict/disjoint W1 portfolio evaluation (`v4_24k`, `v5_24k`, `CoreDecorator-v2 (2-tier)`) including active-v6 / strict/disjoint scope breakdown and Kaggle serving weight/runtime profiling.
