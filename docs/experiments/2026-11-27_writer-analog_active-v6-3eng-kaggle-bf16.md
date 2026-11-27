---
date: 2026-11-27
line: writer-analog
arm: active-v6-3eng-kaggle-bf16
status: running
result: unknown
topics: writer, analogs, c3-absent-truth, generation, formula-adduct, kaggle-serving, eval-protocol
---

## 2026-11-27: active-v6-3eng-kaggle-bf16 (writer-analog)

### Prior findings searched
`python -m casmi.records find active-v6 0.70935 c3-rerank kaggle-serving`:
- `2026-11-26_codex-c3-active-v6_qualification.md`: Active-v6 (20% `549`-query prefix using old K5/80-draw writer verified by Omni V4 + E2E v7 + 30% `807`-query widened suffix using `v4_24k` `blind_top1` K16 verified by Omni V4 risk=2) achieves **`0.709353` strict / `0.683187` disjoint** (`0.709539 / 0.683874` with E2E K16 prefix; `0.711802 / 0.686190` with Omni+E2E risk=1 suffix) with **`0` C1/C2 evictions** (parent `legacy_2q`: `0.656187 / 0.610662`).
- `2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md`: 3-engine C3 portfolio (`v4_24k` + `v5_24k/k128_plus_fh_slot3` + 2-tier `CoreDecorator-v2`) lifts W1 `parent_absent` blind reach `414 -> 441/531` (`83.05%`), `k128_pruned` `36 -> 53/111` (`47.75%`), and inside the `549`-query active-v6 prefix lifts `parent_absent` reach from **`149/214 -> 175/214 (+26)` (`Equal-48`) / `178/214 (+29)` (`Top-64`)** plus **`+3` `k128_pruned`**, while total 3-model bf16 weight footprint is **`357.0 MiB`**.
- `2026-11-27_codex-v7-c3-portfolio_c3-routing.md`: Highlighted why missing present-query draws make partial-tape replays inconclusive — every routed query in our replay MUST have complete, label-free draws (`0` missing actions!).

### Question
1. **End-to-end active-v6 Stage-3 verifier W1 replay:** When we replace active-v6's old K5/80-draw `549`-query prefix (`route_rank 1..550`, `468` admitted) with our **100%-complete, label-free 3-engine fixed-budget C3 pool** (`Equal-48: v4(20)+v5(20)+cd2(8)` and `Top-64: v4(24)+v5(24)+cd2(16)`), verified jointly by the exact exposure-qualified **Omni V4 (`ema_15528.pt`, FP16)** + **E2E v7 (`ema_fixed.pt`)** + **`v5_24k` `writer_canon`** under **5-fold family-OOF `WidePlacement`** (exact tie-boundary `exact_geometry`, exact acquisition guard, combined with the disjoint frozen active-v6 suffix `route_rank 551..1375`), what exact W1 **strict (`n=2,736`) / selection-qualified (`n=2,721`) / disjoint (`n=1,713`)** MRR gain over active-v6 (`.709353 / .683187`) do we achieve with **zero C1/C2 evictions**?
2. **Kaggle bf16 serving export + FP16/BF16 parity:** Do stripped bf16 checkpoints for **`analog_v5_24k` (+ `FormulaHead`)** (`116.7 MiB`), **`CoreDecorator-v2`** (`127.1 MiB`), and **`analog_v4_24k`** (`113.2 MiB`) preserve full numerical, ranking, formula-routing, and decode parity under **both native BF16 (L4/5090)** and **T4-emulated FP16 eager mode (`force_fp16`, Flash/CuDNN SDP disabled)**?

### Predictions (pre-run)
1. **Kaggle bf16 export + parity (`scripts/aligned/export_kaggle_bf16.py`, GPU ~`3 min`, `--vram 6 --memory-max 5G`):**
   - Exact exported sizes: `analog_v5_24k` `~117 MiB`, `CoreDecorator-v2` `~127 MiB`, `analog_v4_24k` `~113 MiB` (`357 MiB` combined, `2.0x` smaller than fp32).
   - `analog_v5_24k` DB scoring (`w1` + `np500` sample): `100%` finite in both BF16 and T4-FP16 eager; Spearman `>= 0.9999`, MRR delta `<= 0.001`, median abs diff `<= 0.02 nats`.
   - `FormulaHead`: `>= 99%` Top-1 and Top-3 exact agreement across BF16 and T4-FP16 vs fp32 reference.
   - `analog_v5_24k` Q32 decode & `CoreDecorator-v2` 2-tier decode: `100%` finite, valid SMILES rate within `+-1%` of fp32 reference, peak VRAM `<= 6 GiB` (safe for 16 GiB Kaggle T4/P100).
2. **Active-v6 3-engine `Equal-48` & `Top-64` W1 Stage-3 verifier replay (zero missing actions across all `549` prefix queries):**
   - Decoding the `286` missing prefix present queries (`v4_24k` + `v5_24k/fh_slot3`) + `335` (`CoreDecorator-v2` 2-tier): `~3.5 min` GPU (`--vram 9 --memory-max 6G`), CPU global-dedup canon `~8 min` (`cpujob --mem 4G --threads 4`).
   - Packing & scoring the complete `549`-query `Top-64` novel pool (`~28k` rows, strictly containing `Equal-48`) with `Omni V4` (FP16) + `E2E v7` + `v5_24k` `writer_canon`: `~5 min` GPU (`--vram 5 --memory-max 6G`).
   - **End-to-end 5-fold family-OOF W1 MRR (new 3-engine prefix + frozen active-v6 suffix):**
     - `Equal-48` (`v4(20)+v5(20)+cd2(8)`) beats active-v6 (`.709353 / .683187`) by **`+0.006 to +0.010` strict (`>= .7155`)** and **`+0.008 to +0.013` disjoint (`>= .6915`)** with **`0` C1/C2 evictions**!
     - `Top-64` (`v4(24)+v5(24)+cd2(16)`) matches or edges `Equal-48` by `+0.0005 to +0.0015` strict (`>= .7165 / >= .6925`, `0` C1/C2 evictions).

### Treatment & Control
- **Control:**
  1. Original fp32 checkpoints (`analog_v5_24k/best.pt`, `core_decorator_v2/best.pt`, `analog_v4_24k/best.pt`).
  2. Active-v6 frozen W1 replay (`0.709353` strict / `0.683187` disjoint with Omni K16 prefix + Omni risk-2 suffix; `0.709539 / 0.683874` with E2E K16 prefix; `0.711802 / 0.686190` with Omni+E2E risk-1 suffix, `0` C1/C2 evictions).
- **Treatment:**
  1. Exported bf16 serving checkpoints (`kaggle_bf16_export/*/best_bf16.pt`) tested in native BF16 and T4-emulated FP16 eager mode.
  2. Complete 100%-covered `549`-query active-v6 prefix rebuilt with `v4_24k + v5_24k/k128_plus_fh_slot3 + 2-tier CoreDecorator-v2` (`Equal-48` & `Top-64`, plus `K16` width ablation), scored by `Omni V4` + `E2E v7` + `v5_24k`, placed via 5-fold family-OOF `WidePlacement` (exact tie-boundary geometry, exact acquisition guard), composed with the disjoint active-v6 suffix.
