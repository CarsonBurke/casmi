---
date: 2026-12-12
line: discovery
arm: atom-three-store
status: running
result: unknown
topics: architecture, forward-model, inverse
code: scripts/discovery/atom_three_plan.py, scripts/discovery/atom_three_build.py, scripts/discovery/atom_three_store.py
scratch: data/tmp/discovery_atom_three_20261212/
---

## 2026-12-12 · Complete three-boundary components for K15 competition

Search three-cut found [complete three-cut](2026-11-25_omni-np_heavy-complete-three-cut.md), [quarter reader](2026-11-28_specworld_specreader-frag-quarter.md) and [MolStore K3, overflow and heavy overlays](../data.md). [41538–40](2026-12-12_discovery_head-contest.md) found identical strong signatures on 41/86 W1 errors. Extend the [prefix contest](2026-12-12_discovery_atom-contest.md) beyond K2 with a graph-addressed sorted, complete set of connected fragments having exactly three boundary edges, keeping all paths including equal masses. Coverage fixed by first 15 donor positions across all 70,902 FIT menus, without any target or family fields. [41509/12](2026-12-12_discovery_atom-literal-two.md) define H1 and NP500. Use atom_contest_data.axes for W1 and both product panels. Deduplicate exact spellings across roles, verify native atom and bond order, count each drawing once. No interaction with judges or training.

For a connected precursor, each component with exactly three cut edges has respectively 3, 2 or 1 excluded connected components. Three bridges leave one central component unless one is on the path between the other two. Count these by subtracting the product of bridge counts on the two sides of every middle bridge from choose(B,3). Two bridges plus a nonbridge cannot form a cut. One bridge plus a series-class pair leaves one central component, so multiply the number of unordered ring pairs by B. Three nonbridges must be three different nonzero cycle labels whose XOR vanishes. They form a minimal cut and each side is a connected component. Using exact bitsets distinguishing every independent cycle, count class triples with zero XOR weighted by the product of class lengths, times two. Distinguish this cardinality pass from enumeration of atom masks or paths. Require exact counts against existing complete MolStore records. Status-1 base rows use overflow_k3_v1 when present. Formula-deduplicated heavy overlays cannot substitute for full multiplicity. Missing products only will require direct enumeration. Verify against brute-force physical edge deletion on fixtures and extremes before use.

Predict 600–950k unique FIT graphs, 300–750 million three-boundary components, 2.4–6 GB projected arrays. First cost and address census 4 CPU threads 6 GiB cap 78s guard, .012 CPU-h vs 3s imports, ~2 GB hashes, ~1M exact graph key lookups, linear edge/class counts and 325 MB source-off read. Predict 4.3 GiB RSS incl mappings with 1.8 GiB anonymous vs ~.6 GiB imported runtime + signed active addresses + ~300 MB spellings and join. No GPU. Record complete projection budget after census. CPU tests single file 2 GiB 1 CPU 31s, ~7 CPU-s vs import and JIT minimum, 1 GiB RSS. No reader score claimed by this adapter.

## 2026-12-12 · 41551 census and planned projection

The [answer-free plan](../../data/tmp/discovery_atom_three_20261212/plan.json) has 940,166 distinct names and 419,199,055 components across five axes. 819,908 base rows supply 332,303,327 products. 43 overflow rows add 399,123. For 120,215 residual drawings (86,496,605 products) check older projected repair maps and partial formula-deduplicated records before constructing any missing paths. FIT has 891,388 unique drawings and 354,286,445 products, median 362, p99 1,082, max 50,692, 270 over 8,192. 15.46 CPU-s, 4.22 GiB RSS, 1.20 anonymous.

Bounded profile on a physical slice of 8,192 base and 4,096 missing rows plus rare/extreme cases. Reuse the profiled projections. Four workers 6 GiB cap 85s guard, predict 38 CPU-s including Numba, imports, signed input hashes and compact native gather (~14s minimum before I/O), 4.6 GiB mapped RSS, 1.6 anonymous versus .6 runtime, .25 compact native graph words and masks, .35 address arrays and .15 sample. No GPU. Checks compare the exact orientation, mass and multiplicity against independent physical deletion on small graphs.
