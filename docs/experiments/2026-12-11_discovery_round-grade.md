---
date: 2026-12-11
line: discovery
arm: round-grade
status: running
result: unknown
topics: inverse, architecture, retrieval-recall, eval-protocol, metric-key
code: scripts/discovery/round_grade.py
scratch: data/tmp/discovery_round_grade_20261211/grade/
---

## 2026-12-11 · Can an improved inverse distinguish similar structures without sacrificing full-list retrieval?

**Pre-grade protocol.** Search for scan-grade and isomer-exchange found [38138](2026-12-11_discovery_scan-grade.md) and [38122](2026-12-11_discovery_isomer-exchange.md). The former scored .525677 paired against [38066](2026-12-11_discovery_isomer-grade.md) .528454 catalogue, but only 46/169 independent double wins under matched acquisition bundles in either arm. [The paired intervention](2026-12-11_discovery_scan-weights.md) changed just 16 of 882 decisions on related but different support. A [boundary test](2026-12-11_discovery_stem-scale.md) exposed sensitivity of one assignment to neighbouring bins. Such a response could be genuine or artifactual.

Freeze all arms in the [round issue](2026-12-11_discovery_round-issue.md) together before linking answers. Replay the [38057](2026-12-11_discovery_isomer-fit.md) catalogue arm on the [recovered catalogue](2026-12-11_discovery_catalogue-replay.md), using 20,785,817 representatives and 88,171,434 comparisons across 8,352 supplied formulas. Reuse the signed [control](../../data/tmp/discovery_isomer_grade_20261211/control/receipt.json) with its physical addresses and sparse nearest-rival geometry. Require exact control top-25 physical orders, historical means, ties, nearest metrics, rotation nulls, reciprocal pair endpoints, assignment and both-correct before returning any new outcomes. Retain compact orders and counts. No scoring of any other population. This is repeated exposed TRAIN development with the correct formula supplied. No external or deployment claim.

**Primary comparison.** Report each new arm minus catalogue RR@25 on all 18,038 queries, including 446 misses worth zero and all 10,668 held-out TRAIN families. Use expected credit under the existing score tolerance, including the cutoff. Report first and recall@25. Use identical family bootstrap draws for all arms in each stratum (4,096 draws as in 38066), reporting percentile intervals and a simultaneous interval from the maximum absolute centered bootstrap deviation standardized per contrast. The simultaneous family is the vector of all tested arms against catalogue **for a given metric and stratum**. Primary family is overall RR@25. Other strata and metrics are diagnostics. No adjustment for historical search is implied.

Secondary diagnostics include ≥.65 and ≥.80 nearest-rival win and symmetric near and far loss decomposition, candidate-count strata, forced lexical rotation and uniform permutation among queried owners of the same formula including misses. For measured reciprocal isomers use 38122's 438 pairs and fixed 169 with identical known acquisition multisets. Score assignment with half credit for exact ties, both strict decisions correct, same strict winner and average strict direction. Resample connected family components separately within each group. These probes cannot isolate calibration or predict the score of a deployable ranker by themselves.

**Forecast before scoring.** I expect the best new score between .529 and .537, nearest-rival win on ≥.80 between .57 and .61 and no arm with a simultaneous gain on strict both-correct on the matched 169. The upper bound assumes only modest movement from changing input coordinates or loss under the same dot product. Sustained gains on near credit and full RR without matching forced-rotation improvement would be more informative than better fit loss.

**Compute.** No GPU. Unit tests under cpujob 2 CPUs, 4G and 32s, estimated 3–7 CPU-s (.002 CPU-h), 1.2 GiB peak RSS versus 2 CPU-s and .55 GiB floor for imports and rank-kernel specialization. Grade after authorization via cpujob 2 CPUs, 4G and 45s with single-threaded BLAS. Forecast 7–19 CPU-s (.0053 CPU-h), 2.1 GiB RSS, .95 GiB anonymous for six to ten arms versus ~4 CPU-s and .65 GiB anonymous for taped score authentication, signed control joins and cluster draws. Process one model at a time with no dense rank array. Reuse score-independent neighborhoods, release mapped pages after reduction and return paired intervals in a single draw matrix per stratum. Include peak scope and process RSS.
