---
date: 2026-12-12
line: discovery
arm: atom-intervene
status: planned
result: unknown
topics: inverse, neural-ranker, generation, training-recipe
code: scripts/discovery/atom_intervene.py
scratch: data/tmp/discovery_atom_intervene_20261212/
---

## 2026-12-12: atom-intervene (discovery)

[Donor-mask](../ideas/donor-mask.md) and [41675](2026-12-12_discovery_rival-mask.md) generated viable answers for 429 of 3,531 held leaders after withdrawing the correct entry. 140 won on native price before alias checks. [41565](2026-12-12_discovery_atom-events.md) K2 .86036 on listed-only internal but losses H1/NP500. Train this network against the joint set of 15 DB and up to 8 actual generated competitors. One intact observation for every owner with a payable answer, including naturally absent. Also include every successful target deletion, and thin random single-rank withdrawals independent of the target as controls for slate disruption. Use one in eight owners with a uniform slot selected by hash, excluding repeat slates and any without payable targets. This deliberately overweights recovered answers. No intervention, slot, graph address, rank, parent, group, origin or missing count given as a feature. Physical support and raw OOF native score on the same scale for all, centered by the best. Number of valid offers and nomination can indirectly identify selection. No originals with hash-held families in any training view.
Hold out the same families from all views. Select on full mean view-zero NLL. Predict intact .78, recovered .58 among payable, >.03 improvement on each vs native raw. Also test .25 updates to existing exposed leaders as 41565, +.003 history +.005 prospective +.002 W1 −.001 H1 −.003 NP500. Measure generated vs listed movements explicitly. A change in prior or competition set at serving can change results. Unit 3G 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports. Profile actual widths 96 updates plus widest, 6G host 20 GiB device 2 CPUs 65s .008 CPU-h 24 GPU-s ~3.4 GiB RSS vs 6s base 2.3 GiB anon plus .35 GiB incremental bank and real mixed gathering.

### 2026-12-12 · Exact label accounting

41700 after alias validation yields 456/3531, 147 both. Replaces pre-alias 429, 140. 41703 fixture passed, .48 GiB anonymous. All invalid zero placeholders become the graph store's −1 sentinel before gathering. 1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d released.

### 2026-12-12 · 41705 profile and release

54,441 intact, 6,942 recovered, 6,358 controls train. Held 3,537/456/418. 32.52s incl ~25s first calls across five widths, 32.84 CPU-s 2.86 GiB RSS 2.10 anon 13.44 device. L24/32 median 9.94/12.01ms ×678/358 per epoch. 24 × 1059 updates expect 344 GPU-s .096 CPU-h 3.1 GiB RSS vs 280s training, ~45s validation, 7s setup 2.1 anon. 5G host 17 GiB device 2 CPUs 512s with scheduling variance. Issuer 5G 8 GiB device 2 CPUs 54s 17 GPU-s .005 CPU-h 3 GiB RSS vs 12s CPU 2 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs ~10s 1 anon. Held assay 5G 10 GiB device 2 CPUs 59s 21 GPU-s .006 CPU-h 3.1 GiB RSS vs 7s setup plus 3 inference paths. Family-cluster paired SE. Compare native, graph, global, full, physical blank, rolled by 47, before list interaction. View zero. Full retained and withdrawn denominators also needed for search interpretation. Cannot identify efficacy on genuinely novel structures by deletion.
