---
date: 2026-12-12
line: discovery
arm: novel-parent-depth
status: completed
result: "39549 measured 39218 prices contain all 95 curated-reachable masked NP answers via ≥1 parent and 92 via ≥2. Initial beam alone 95→30. 512+256 supports 88 (82 via ≥2). Actual 39492 +4 masked and +7 natural over 39020 and 39503."
topics: generation, writer, c3-absent-truth, np-chemistry, formula-adduct, dev-panels
code: scripts/discovery/novel_parent_depth.py
scratch: data/tmp/discovery_novel_parent_depth_20261212/
---

## 2026-12-12: novel-parent-depth (discovery)

A records search for novel-parent, multi-parent, 39503, parent beam, novel-density and multi-path found [39492](2026-12-12_discovery_novel-parent.md), [density controls](2026-12-12_discovery_novel-density.md), [39128](2026-12-12_discovery_novel-witness.md), [old crossover](2026-11-24_c3-evolve_fragment-complement-selection.md) and [conditional fragments](2026-11-25_omni-np_conditional-fragments.md). No record naming 39503 yet. A received signed development release supplies actual H-shift contacts on the same population.

Question: of the 95/97 masked NP with an available curated neighbour, how many actually had that parent, exact delta and target composition priced with the blind observed precursor? Separate route filtering from parent ranking and initial beam pruning. Count exact physical support by the first and second distinct source graphs, rank at several thresholds, and broader constrained NP beams. Contrast raw 39218 parent Structure scores with the same scores plus precursor evidence and report a known-target-branch oracle as an error analysis. This is a post-grade support bound. No new inference, no witness addresses persisted, no direct estimates of an emitted or public score. Keep the same 238 masked and 89 naturally unindexed prior exposures. Separately measure actual overlap of 39492 against 39020 and 39503. Verify signed owner alignment.

Forecast 73/97 NP have a permitted curated parent in the 39174 price tape, 55 reached by first 128 plus 64 NP paths, 32 with multiple such parents. Predict at least 7 new natural contacts and at most 8 new historical contacts beyond both existing writers. If rank is weak conditional on measured formula, pre-score shared products across broad families. If formula routing dominates, prioritize target-side isotope and carrier handling.

CPUjob 3 CPUs, 5 GiB 69s. .012 CPU-h, 3.2 GiB RSS and 1.75 GiB anonymous forecast vs .004 CPU-h and 1.1 GiB for authenticated mask/price reads, 162k reverse actions, aggregate comparisons of relevant parent positions and H-shift overlap. No GPU. The earlier 39128 aggregate protected all witness identities, so recompute its sparse reverse pass inside this isolated process. Use existing signed blind parent, product, metric and shift outputs for every other quantity. No transfer of any identity back to the generator.

### 2026-12-12 · 39549 aggregate

[Aggregate](../../data/tmp/discovery_novel_parent_depth_20261212/aggregate.json) 6b8fdc63b017cf0e24e6c925249accd69d52a70a3dadc6512ee99b80ee322137. 15.53 process CPU-s, 2.60 GiB RSS and .98 GiB anonymous. Signed 39503 H comparison grade 69575d266f7ded5c9df03d9f6d250b53935a39e3b3bf403cbae7347f9b3908ff as released. Every prior curated contact aggregate reproduced under exact parent certificate matches. No row-level output.

| Exposed owners | Curated target support | Present in 39218 tape | At least two different parent physical ids | At least five | Matched 39492 actual | Actual new vs 39020 plus 39503 distinct |
|---|---:|---:|---:|---:|---:|---:|
| Masked NP 97 | 95 | 95 | 92 | 76 | 30 | 3 |
| Masked E180 141 | 5 | 5 | 2 | 1 | 3 | 1 |
| Natural 89 | 16 | 11 | 10 | 7 | 7 | 7 |

The within-catalogue parent loss on masked NP was entirely a truncation effect on these 97 queries. Natural missed 5/16 before parent ranking, four in MassBank. Every measured exact witness at the original 16+8 depth matched actual generation and vice versa. Actual raw union reaches 148/238 and 26/89 across the three systems. Against H's larger pre-acquisition screen plus 39020 the increments shrink to 3/238 and 7/89. No ordering comparison implied.

| Masked NP depth | Structure alone | Measured + Structure | Oracle composition | Measured plus half as many additional NP | Same with ≥2 parent ids |
|---:|---:|---:|---:|---:|---:|
| 16 | 16 | 23 | 28 | 30 | 21 |
| 64 | 32 | 39 | 48 | 53 | 39 |
| 128 | 37 | 47 | 57 | 65 | 51 |
| 256 | 42 | 66 | 73 | 80 | 70 |
| 512 | 55 | 78 | 87 | 88 | 82 |
| 1,024 | 72 | 85 | 92 | 90 | 88 |

The 512+256 scope could contain 37 additional NP, one additional E180 and nine natural beyond both earlier writers. This is a retrospective exact drawing bound, not actual recovery. Distinct physical parent ids can still be correlated, aliased, or identical under the model. Restricting support counts to independent parents before applying the order is a separate experiment.
