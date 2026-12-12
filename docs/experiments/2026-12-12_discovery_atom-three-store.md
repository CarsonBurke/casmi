---
date: 2026-12-12
line: discovery
arm: atom-three-store
status: completed
result: 41580 projected 419,199,055 exact K3 components over 940,166 unique native drawings. 41584 checked 3,903,621 paths on 853 role-drawings by direct deletion, max FP32 mass error .00006104 Da.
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

## 2026-12-12 · 41568 and 41572

Direct deletion matched every oriented component and FP32 mass for synthetic graphs with small cycles, branching, 66 vertices and mixtures of complete, partial and absent banks. 41572 projected a physical sample correctly through count checks but failed while sealing because the named path column collided with the archive path argument. Renamed the column and repeat under the same guard and cap to obtain the authenticated payload. No artifacts issued by 41572. Peak RSS 4.22 GiB, 15.88 CPU-s to the final projection.

## 2026-12-12 · 41575 profile and full budget

[Sealed sample](../../data/tmp/discovery_atom_three_20261212/sample.json) 10.67 CPU-s, 4.39 GiB RSS, 1.23 GiB anonymous. 45 matching complete near-first and 16 complete quarter proposal repairs. The 186 residual kmine2 matches were incomplete. Heavy formula-deduped records supply any saved 3-cut masks, with those exact oriented paths excluded from the remaining mass projection. XOR over incident sets of saved atoms gives the boundary. XOR over the tree-coordinate masks of missing boundary edges gives the side opposite atom zero. Select its orientation by retaining the bridge endpoint towards the other cuts, or both orientations for no bridges. Tests and counts require no truncation. 2.92M warm masks took .084 wall seconds, 2.24M missing .157, inclusive of CPU sharing.

Full build 6 threads 7 GiB cap 133s guard, predict .026 CPU-h vs .015 minimum for 419M 3-boundary paths, sorting and projecting at sample rates, immutable hash and write plus ~4 GB announced cold sparse pages. 4.9 GiB RSS and 4.4 anonymous versus 3.12 GiB projected columns, .6 runtime, .26 graph words, .1 addresses and .06 saved sample, .17 GiB largest gathered role column. No GPU or labels.
The host wrapper enforces four workers. Run with four and 166s guard, otherwise unchanged.

## 2026-12-12 · 41580 complete, independently check historical masks

63.44 CPU-s, 4.93 GiB peak RSS and 4.28 GiB anonymous. Cold source 4.18 GB requested in the base pass. The build consumed all sample projections. Rare auxiliary mappings are less strongly authenticated than the output pins, and a count check would miss an ordered path with the wrong orientation or a duplicated valid mask. Check every path of every matching near-first and quarter row plus overflow suffixes, 1 in 32 heavy-cache candidates, every role's five largest rows and ~128 spread-out base IDs, with independent deletion, connected component count, sorted uniqueness, mass and orientation. Stage the authenticated release on CPU and regenerate signed addresses. Three CPUs 7 GiB 78s guard, ~30 CPU-s vs 3.5 GB hash/transfer, graph hash and few million direct physical disconnections plus JIT (~15s minimum). ~5.4 GiB RSS, ~4.7 anonymous versus 2.67 staged FIT, .65 imports, .5 active columns, .55 roster and ~.25 JIT. No GPU.

## 2026-12-12 · 41584 release verification

[Verification](../../scripts/discovery/atom_three_verify.py) passed. 14.62 CPU-s, 4.31 GiB RSS, 3.45 GiB anonymous. All five CPU releases loaded and checked against all signed prefixes including empty owner positions and the shared H1 and NP500 geometry. The verifier uses Torch views of read-only native graph mappings solely for address selection. PyTorch warned against writes. No mutation occurs. The [sample](../../data/tmp/discovery_atom_three_20261212/sample.json) and release signed the same projection code. Independent physical deletion validated path uniqueness, connectivity, every retained endpoint, every lost endpoint, distinct lost component counts, mass sort and atom-sum error on 3,903,621 paths on 853 role-drawings, including every matching supplementary historical repair and overflow projection and each axis maximum. Largest FP32 discrepancy against the FP64 sum .00006104 Da.

| Signed axis | Selected drawings | K3 rows | >8192 | Maximum | Direct check drawings |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FIT](../../data/tmp/discovery_atom_three_20261212/fit/receipt.json) | 891388 | 354286445 | 270 | 50692 | 172 |
| [History](../../data/tmp/discovery_atom_three_20261212/history/receipt.json) | 12599 | 20252329 | 658 | 79139 | 181 |
| [Prospective](../../data/tmp/discovery_atom_three_20261212/prospective/receipt.json) | 21127 | 12515580 | 103 | 80488 | 136 |
| [W1](../../data/tmp/discovery_atom_three_20261212/w1/receipt.json) | 12214 | 18802594 | 604 | 41862 | 210 |
| [H1 and NP500](../../data/tmp/discovery_atom_three_20261212/literal/receipt.json) | 9762 | 21790134 | 582 | 41580 | 154 |

Across distinct names, 337,051,453 products used cached masks including 3,707,704 from partial records. 82,147,602 missing products used cut-space coordinates. Role-local CSR duplication permits independent authenticated reads. The [loader](../../scripts/discovery/atom_three_store.py) returns an explicit active mask indexed by native drawing, including 0 for padding. For an exact slot subset call prefix before slicing, since a drawing elsewhere in the menu can share a selected drawing ID. Path bits 0–26 hold three native bonds sorted by local ordinal with the retained-v flag at bit 8 of each 9-bit field. Bits 27–28 count distinct lost connected components. Full FIT staging 2,862,888,704 bytes. No performance inference for a neural reader follows from release verification.
