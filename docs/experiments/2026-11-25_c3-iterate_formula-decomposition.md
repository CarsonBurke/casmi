---
date: 2026-11-25
line: c3-iterate
arm: formula-decomposition
status: completed
result: "30 ppm decomposition includes 202/204 z_np and 518/534 z_other true formulas. At 10 ppm, guarded+open interleave top 5 reaches 152/204 and 303/534 vs guarded 135/204 and 278/534."
topics: formula-adduct, c3-absent-truth, retrieval-recall
code: scripts/editsearch/c3_formula_decomposition.py
scratch: data/tmp/c3_formula_20261125/decomposition
---

## 2026-11-25 · Recover neutral formulas without a catalogue

Freeze the [diagnosis](2026-11-25_c3-iterate_formula-failures.md) roster and measured recorded-adduct median. Decompose each 10 and 30 ppm interval over neutral organic formulas with C≤120, N≤16, O≤40, P≤2, S≤4 and up to one halogen species (F≤4, Cl≤2, Br≤2, I≤1). Solve hydrogen exactly after a residue join and apply a necessary closed-shell valence bound allowing common hypervalent P/S. Many returned formulas can be chemically implausible. Canonicalize the formula strings and rank by absolute neutral mass error. No feature uses a held structure, known formula, source popularity, or training evidence. Compare guarded catalogue, mass-only decomposition and deterministic rank interleave with the guarded top slot first. Read Recall@1/3/5/8/16/32, full window coverage and candidate load on both clean-z panels only after sealing.

Predict ≥80% full-window coverage after expansion in at least one clean-z panel, and less than 80% at five hypotheses in both. A large uncapped-to-5 gap would motivate a composition-consistent fragment and neutral-loss score. A low uncapped recall would prioritize precursor/ion hypotheses and formula support before scoring.

The irreducible work is about 737 median windows over a 2,040-row C/N table and 6,150-row residue index, feasible hydrogens and the required output projection. Estimate a floor of 4 CPU-s and .20 GiB resident memory. Forecast 10–90 CPU-s and .8 GiB peak anonymous memory including the ranked output and label join, via cpujob with two CPUs and 2 GiB. GPU busy and VRAM are zero.

### 2026-11-25 · Bounded replay

CPU 26119 completed the first read. The 1.74 GiB anonymous peak exceeded the .8 GiB prediction. Stream 24 whole query bags per Parquet block and aggregate the late labels by streaming projection. Also add a late cross-tab of physical mass support and composition eligibility. Predict identical per-query arm ranks and counts, with .65–.95 GiB peak anonymous memory and 11–20 CPU-s. The underlying exact window, hypotheses and order are unchanged. Reuse the same two CPUs and 2 GiB through cpujob.

### 2026-11-25 · Results

CPU 26119 and streaming replay 26123 agree on all reported rank and load metrics. All 720 truths whose formula is within the composition bounds and the measured 30 ppm interval are enumerated. Seventeen mass-compatible truths lie outside the declared composition bounds (one z_np and 16 z_other). One z_np query has no usable precursor. Expanding the window from 10 to 30 ppm adds 11 z_np and 28 z_other mass-compatible formulas. Absolute residual alone has low selectivity, especially z_other.

| Arm | z_np @1 | z_np @5 | z_np all | z_other @1 | z_other @5 | z_other all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guarded 10 ppm | 105 | 135 | 136 | 234 | 278 | 278 |
| Open 10 ppm | 27 | 57 | 191 | 51 | 119 | 490 |
| Interleave 10 ppm | 109 | 152 | 191 | 237 | 303 | 490 |
| Guarded 30 ppm | 106 | 137 | 145 | 234 | 279 | 283 |
| Open 30 ppm | 27 | 57 | 202 | 51 | 119 | 518 |
| Interleave 30 ppm | 109 | 152 | 202 | 235 | 300 | 518 |

Open 10 ppm median menus are 274 z_np and 174 z_other, with 95th percentiles 2,794 and 2,907. The 30 ppm medians rise to 826 and 527.5. A broader closed-shell formula search makes 99.0% and 97.0% recall physically attainable in these menus. The capped results show how much additional spectral discrimination the writer needs. No score here uses fragment peaks or ranks final structures. [Formula inference design](../c3-formula-inference.md)

The streaming build and late read use 9.39 scoped CPU-s, or 14.88 CPU-s and 15.1 wall s including startup and output receipts. Sampled anonymous peaks were .64 GiB at build and .60 GiB at read. Streaming reduced the prior anonymous peak by 63%. GPU and VRAM were zero. [First build profile](../../data/tmp/c3_formula_20261125/decomposition/stage/stage.json) · [First read](../../data/tmp/c3_formula_20261125/decomposition/read/read.json) · [Streaming formula menu](../../data/tmp/c3_formula_20261125/decomposition/stage-bounded/stage.json) · [Streaming formula read](../../data/tmp/c3_formula_20261125/decomposition/read-bounded/read.json)
