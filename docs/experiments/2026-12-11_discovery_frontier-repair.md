---
date: 2026-12-11
line: discovery
arm: frontier-repair
status: completed
result: On 238 masked W1, one single-bond reconnection from the top 4 each covers 5/13 union misses. At K16, 7/13 admit a 75% core but the eight-core vote finds 0. Of 73 reachable both-wrong firsts, 45 admit a single reconnection.
topics: generation, writer, architecture, c3-absent-truth, retrieval-recall
---

## 2026-12-11: frontier-repair (discovery)

### Prediction before measurement

Does [proposal-conditioned repair](../ideas/proposal-conditioned-graph-repair.md) have access to enough of a missing graph to learn the rest? Searches for connected repair and payload found no direct test. [GC v5](2026-12-05_specworld_gc-v5-guided-search-verifier.md) searched local migrations and swaps around DB starts. The [partial graph test](2026-12-06_specworld_znp-frag-partial-test.md) measured conditional decoding with a supplied core. [Membership](2026-11-29_ideate-chem_c3-membership-counterfactual.md) showed why catalogue availability must be separated. [Frozen blind V5](2026-12-11_discovery_writer-complement.md) leaves 13 of 238 masked development keys absent from both releases. The starting point is §4.5 of [molecular inference](../molecular-inference-2026-12-11.md).

Use only those 238 masked queries and the archived v32 primary (drop alternate precursor) and raw V5 receipt `bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998`, preserving natural errors and the complete predicted V5 formula menu. Freeze unique native prefixes K1, 4 and 16 per arm. Break v32 score ties by canonical key and duplicate drawings by SMILES. Grade union misses at all K, and reachable queries with both first guesses wrong at K1. Include the native side's top-1 errors separately. No new model, spectra or chemical proposals see a reference answer, no confirmation data. This is a mechanism test on drawn graphs. Report the distinct metric-key events separately from the graph certificates.

Enumerate every split of each start into two connected pieces through one or two single or double bonds. Saturate the cuts with H. Compare canonical exact element, charge, aromaticity, H and bond certificates from the shared drawn graph store. Separate the ability to reconnect the two pieces of one start, supply both pieces somewhere across starts, and retain at least 75% or 50% of the target heavy atoms as one unchanged connected piece while freely growing the rest. The relaxed skeleton bound allows aromatic cuts and changes to bond order, H and charge. Score the necessary formula condition separately. Count candidate branching at single cuts before site pruning. Use distinct canonical keys and reciprocal native rank to vote on retained cores, breaking ties by larger size then certificate, and measure coverage in the first eight distinct cores. A correct retained piece can still require difficult growth and attachment. Also count whether a compatible removed and replacement piece pair with those boundary orders occurs in another family's natural first-choice errors, a retrospective supervision check only.

I predict at most 4 of the 13 permit exact same-start reconnection at K16 and at least 5 admit an exact half-core. At least a quarter of reachable both-wrong cases admit a three-quarter core at K1. I expect most of those witnesses to fall outside eight blind core slots. If common pieces fail, prioritize free growth and more general edits. If availability is strong but localization poor, train a spectral intervention model for site selection. Report raw per-cell counts and denominators, never infer score gains or deployment transfer.

Run `python -m scripts.discovery.frontier_repair` under cpujob with 2 CPUs, 4 GiB cap. Graph reads, splitting and exact canonicalization once per distinct start (at most 7,616) and target, no product enumeration. For ~300k cut pairs of ~30 atoms at a few microseconds per certificate plus projected input reads, minimum ~5 CPU-s, .3 GiB resident for the graph and numeric libraries. Expect 25–100 CPU-s (.007–.028 CPU-h) including JIT and sparse mmap lookups, peak RSS ~1.6 GiB including mapped pages, 0 GPU-s. Unit tests on arrays via cpujob, ~8 CPU-s and .5 GiB warm, same minimum for imports and JIT. Report aggregates here with no new persistent output.

### 2026-12-11 · Frozen graph witnesses

Job 36203 ran [the test](../../scripts/discovery/frontier_repair.py) over 7,616 frozen starts and 238 targets, 7,209 distinct drawings and 316,741 splits. v32 and V5 respectively had 193 and 204 of the 238 metric keys, union 225. Deterministic firsts got 106 and 125, either 152. The V5 menu matched 236 target elemental compositions including H. The five columns after N report availability through one single cut, reconnection with the same boundary bond orders, both pieces anywhere in the starts with free new links, then any matching larger connected piece of at least 75% or 50% of target size. The latter two allow unlimited new payloads. The voter keeps eight distinct majority pieces from the starts with one best reciprocal rank contribution per key. Shared means at least one exact old and new payload and boundary-order pair also witnessed among another family's erroneous first choices in either system, without requiring a match of the attachment sites.

| Starts and event | N | Single | Same pieces | Both | 75% | 50% | Top eight 75% / 50% | Relaxed 75% / 50% | Shared | Median unpruned single site pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Both K1, absent | 13 | 2 | 2 | 2 | 3 | 4 | 0 / 1 | 3 / 5 | 1 | 501 |
| Both K4, absent | 13 | 5 | 5 | 5 | 6 | 7 | 1 / 3 | 6 / 8 | 4 | 1,842 |
| Both K16, absent | 13 | 6 | 6 | 7 | 7 | 8 | 0 / 3 | 8 / 10 | 5 | 8,446 |
| Both K1, reachable and both wrong | 73 | 45 | 54 | 56 | 49 | 62 | 38 / 43 | 60 / 68 | 43 | 424 |
| v32 K1, absent | 45 | 5 | 9 | 9 | 11 | 19 | 8 / 9 | 16 / 22 | 7 | 240 |
| v32 K4, absent | 45 | 16 | 18 | 19 | 20 | 27 | 8 / 17 | 26 / 30 | 14 | 938 |
| v32 K16, absent | 45 | 20 | 22 | 29 | 26 | 33 | 8 / 18 | 32 / 36 | 20 | 4,148 |
| v32 K1, reachable and wrong | 87 | 47 | 52 | 58 | 53 | 68 | 42 / 46 | 68 / 75 | 46 | 210 |
| V5 K1, absent | 34 | 6 | 6 | 6 | 6 | 10 | 4 / 5 | 9 / 14 | 6 | 256 |
| V5 K4, absent | 34 | 10 | 11 | 11 | 11 | 16 | 6 / 10 | 14 / 20 | 11 | 1,055 |
| V5 K16, absent | 34 | 12 | 14 | 14 | 14 | 19 | 6 / 10 | 16 / 23 | 13 | 4,380 |
| V5 K1, reachable and wrong | 79 | 40 | 49 | 51 | 46 | 62 | 36 / 39 | 52 / 64 | 36 | 240 |

The union misses span 13 families and the 73 reachable errors span 64. Correct formula among starts covers 11, 12 and 13 union misses at K1, 4 and 16. Requiring a V5-menu formula and an exact half-core leaves 3, 6 and 7 respectively. The strict test keeps the stored drawing's elements, aromatic flags, formal charges, H after saturating each boundary and bond types. It ignores stereochemistry, radicals and isotopes. The relaxation keeps elements and adjacency and allows aromatic cuts. Neither measures canonical-key issue or chemical plausibility. The branch count includes unchanged and symmetry-equivalent site choices. The two core-size columns overlap the reconnections. A same-piece witness can have a smaller retained piece than 75%.

I underpredicted reconnection availability and overpredicted localization difficulty among reachable errors. Repeated motifs make many real error pairs a source of supervision for distinguishing positions. The failed core vote on all seven three-quarter witnesses at K16 warns that consensus and a supply of partial matches will not reliably identify the missing region. The modest gain of quadrupling the start budget after K4 and the high branch count favor an explicit model of local attachment edits before unrestricted Cartesian product search. Three misses lack even an element-graph half-core under this separator family, so an empty-start path remains necessary in this design. These are bounds on specific graph operations for a small reused panel.

Job 36200 passed four array fixtures. Job 36203 measured 12.15 CPU-s, 1.33 GiB process peak RSS, .36 GB cgroup anonymous and 3.80 GB with page cache. Keep graph reads mapped. The test emits summaries only.
