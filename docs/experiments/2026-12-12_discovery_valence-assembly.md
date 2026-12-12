---
date: 2026-12-12
line: discovery
arm: valence-assembly
status: running
result: unknown
topics: generation, writer, c3-absent-truth, np-chemistry, training-recipe
code: scripts/discovery/valence_assembly*.py, tests/test_discovery_valence_assembly*.py
scratch: data/tmp/discovery_valence_assembly_20261212/
---

## 2026-12-12 · Can branches and a new connector replace a missing parent?

Search for blank graph, novel-fit-unlisted, crossover, two ports, rel-branch and open-molecular-support found [40052](2026-12-12_discovery_novel-fit-unlisted.md), [38271](2026-12-11_discovery_inverse-writer-absent.md), [38553](2026-12-12_discovery_rel-completion.md), the [legacy crossover](2026-11-20_writer_absent-truth-system-reach-ceiling-independent.md) and [rel-branch](2026-12-12_discovery_rel-branch.md). 40052 found legal parents in the catalogue for 672 of 1,790 genuinely unindexed FIT answers. The H route adds 156. Separate results for the 1,118 outside W and the 962 outside both. All FIT, supplied composition, no dev, held, external or submission evidence. The 446-owner experiment used a different population. Search for 39600 and 39613 found [donor-only Structure](2026-12-12_discovery_fit-structure-issue.md) and [corrected priors](2026-12-12_discovery_fit-prior-honest.md). Match Structure donor halves exactly. Every FIT owner can borrow only from folds 3,4 if in 1,2 and conversely. Check families disjoint.

First diagnose [the assembly hypothesis](../ideas/valence-assembly.md) by exact reverse witnesses. Split every single bridge. Canonicalize each directed terminal including its unique open atom. Also split all such bonds together. Preserve each residual block including labelled ports, independently cap all exposed valences with H to ask if the core could be reattached elsewhere, then forget atom types and bond orders for a bare shape control. Use exact graph comparisons. Count acyclic and ring gaps separately. A relaxed shape bound allows atom types, bond orders and junctions freely. An exact port bound permits arbitrary recombination of blocks, so it says nothing about the number of graphs searched. Count direct two-terminal witnesses at any split and balanced splits. Inspect residuals with multiple branches and direct physical fragment evidence as distinct from donor support. Keep these answers out of any forward search. Freeze a forward protocol separately before construction and grade against the complete roster with zero credit for misses.

I predict among 1,118 outside W, 170 ring-free, 300 with two balanced donor halves, 390 with some direct split, 735 exact block tilings and 850 with reusable H-closed cores after allowing free placements. I predict at least 120 cases with a compatible core and two or more donor terminals outside any direct split. Fewer than 80 will require a new unlabelled cyclic topology. The last quantity is a lower bound on work needed beyond ring reuse.

Before jobs. Fixtures by cpujob, 2 threads 3 GiB 52s, .004 CPU-h expected and .95 GiB process peak (.65 GiB anonymous) vs .002 CPU-h and .55 GiB imports with one compiler pass. Profile the actual projection on a systematic 1/64 of 70,902 including all columns, keep and reuse the slice. Same cap and estimate. Full projection once profile verifies cost, predicted .014 CPU-h, 2.1 GiB process and 1.5 GiB anonymous vs about .004 CPU-h and .8 GiB for one pass of bridge canonicalization, signed inputs, a compact vocabulary and CSR posting list. CPUjob 2 threads 4 GiB 96s. No GPU.

### 2026-12-12 · Real factorization profile

40626 passed four fixtures, including directed equality with the original terminal emitter, substituted ring placement, fused, spiro, disjoint and exocyclic systems. .56 GiB sampled anonymous. 40629 projected the systematic 1,108 at 7.86 process CPU-s, 1.10 GiB process RSS and .58 GiB anonymous. [Profile](../../data/tmp/discovery_valence_assembly_20261212/sample/receipt.json) 1153dbe5 retained 8,620 oriented pairs and 9,728 blocks for direct reuse. Setup 1.25s, projection 4.85s including cold specializations, 1.98MB output. Scope CPU was 1.4s below elapsed. Allow an additional 95s wall for cold graph page reads extrapolated from the sample. One CPU as there is a single global index. Same CPU and anonymous estimate.

Reverse audit will test actual ion evidence before any model. A directed open piece is supported if one of its neutral masses shifted by −2…+2 H matches a neutral loss or a singly charged product within 10 mDa. Compare at ±.25 Da placebo shifts to estimate chance alignment. Omit single heavy atoms and any side smaller than three. Predict 55% vs 9% owner incidence in 1,118 outside W and twenty percentage points more real than placebo hits among both-terminal witnesses. Report nonspecific evidence separately. Audit cpujob 2 threads 3 GiB 42s, .004 CPU-h and 1.45 GiB RSS (.95 GiB anonymous) vs .0015 CPU-h, .8 GiB to read signed incidence, charge tables and selected peak pages.
