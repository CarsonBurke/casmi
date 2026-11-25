---
date: 2026-11-25
line: c3-iterate
arm: neighbor-widen
status: completed
result: K16/K32 reach 165/166 of 470 masked W1 truths at matched nomination caps versus 159 at K8; raw top-25 139/144 versus 143.
topics: c3-absent-truth, generation, editsearch-guided, retrieval-recall, eval-protocol
code: scripts/editsearch/c3_neighbor_widen.py
scratch: data/tmp/c3_neighbor_widen_20261125/
---

## 2026-11-25 · K16 and K32 W1 bridge and two-edit parent depth

The [K8 fixed-proxy read](2026-11-25_c3-iterate_neighbor-beam.md) reaches 159/470 simulated masked W1 truths at
its cumulative budget. The first 25 raw nominations reach 143. In round one, 115/154 reached truths appear
on drawings tagged as rooted single-bridge joins. The [neighbor audit](2026-11-25_c3-iterate_neighbor-distance.md)
witnessed 299/470 truths with the K8 graph-oracle mechanism. These motivate expanding structural supply at
matched candidate cost. The graph oracle used truth formula and is scoped to its original slates.

Replay each W1 catalogue ranker over the same signed physical eligible DB slate. Compare 8, 16, and 32
ranks **per DB lane**, deduplicated afterward by metric key. Retain the same native spectral positions and
quarantine and exactly match the physical K8 parent prefixes. Do not use held keys as parents or to choose
formula. Use the frozen historical rank-one W1 formula and the same W1-470 denominator. W1's benchmark
mask and historical shortlist exposure remain properties of this diagnostic.

Independently fill each arm's 48 terminal plus eight open first slots. Share per-parent compiled edit menus
and exact-spelling key work across widths. Keep the same K8 spectral guide fingerprints across widths. Reuse
the original K8 guide conventions for the first and second expansion. Repeat the formula-complement bridge
join per width using its own parent universe and the same one-in-four issue budget. Rank once in each width
and carry each arm's own first-round prefix into the fixed-proxy second expansion. Eight closed parents
and four open parent states use the same move and candidate caps as before. The second pass adds at most
48 terminal keys under each width. Preserve the full initial founder and continuation key embargo within
each width, and every no-proposal query in the read. Reuse the sealed original K8 benchmark for the control.
Opening a larger parent prefix can displace narrow candidates at a fixed cap. Read exact issued first-round
and cumulative Reach@25/96, paired wins/losses vs K8, and W1 strata. This is a CPU nomination test. Ranked
lift uses the separately registered admitted verifier experiment.

Predict that wider DB lists can add novel rooted complements, but the fixed bridge/edit issue budget will
lose some narrow hits. Predict 165–190 all-slot truths at K16 and 165–201 at K32, with at least 10 two-sided
changes. The decisive target from the brief is 220/470 at approximately this nomination cost. Out-of-K8
proof cannot be inferred from the historical oracle alone.

CPU input stage floor is one projected scan of both DB scores and catalogue provenance, physical-key rank
and merge, plus one checksum pass. Estimate 3–18 CPU-s and 0.35–0.8 GiB peak anon (floor .25), cap 1.8 GiB,
two cores. Two added widths share at most 31,892 input slots and 75,040 provisional first-render rows.
The keying floor is one shared cache lookup or new exact certificate per unresolved spelling at the issue
prefix. Cached graph lookups and one compiled edit menu per unique eligible query/parent precede bounded
prefix-specific bridge heaps. Estimate .30–.85 CPU-h (floor .24), 1.1–2.6 GiB peak anon (floor .9), choose
four CPUs, 4 GiB cap and 21-minute job limit. The late read uses projected joins over at most 135,360
terminal memberships and sealed labels, 2–14 CPU-s (floor 1), under .65 GiB anon (floor .25). Zero GPU.

## 2026-11-25 · Measured replay

The input job 25764 verified physical K8 prefixes for both DB lanes and preserved the existing four
spectral slots. Jobs 25766 and 25772 staged proposals and opened the W1 labels after issuance.

| DB width per lane | First expansion | Raw first 25 | Cumulative reach | Gains / losses vs K8 | Mean unique issued |
|---|---:|---:|---:|---:|---:|
| 8 | 154/470 | 143/470 | 159/470 | 0 / 0 | 72.24 |
| 16 | 162/470 | 139/470 | 165/470 | 11 / 5 | 81.20 |
| 32 | 164/470 | 144/470 | 166/470 | 18 / 11 | 86.69 |

At K32, cumulative reach is 126/335 E180, 39/134 public and 1/1 NP. The comparison fixes caps.
Wider arms fill more available slots. Raw top-25 reach changes by +1 at K32 and the 220 target is
54 queries away. Displacement is substantial despite more total proposals. Job 25766 used 410.2 CPU-s
and 2.506 GiB peak anon, sharing work across 27,850 distinct founder drawings and 108,458 provisional
rows over both passes. Zero GPU. [Paired receipt](../../data/tmp/c3_neighbor_widen_20261125/read/read.json)
