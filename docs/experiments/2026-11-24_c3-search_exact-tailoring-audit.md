---
date: 2026-11-24
line: c3-search
arm: exact-tailoring-audit
status: completed
result: "guarded top-8 catalogue, analogue and writer edits plus top-40 direct writer reach 68/204 z_np and 166/534 z_other before pruning. np500 full pre-pruning union reaches 309/500; delta-first adds 2, 0 and 15 z_np, z_other and np500 cases beyond catalogue plus unrestricted"
topics: generation, editsearch-guided, c3-absent-truth, np-chemistry
---

## 2026-11-24 · Exact one- and two-edit reach on frozen seeds

Search results consulted before registration include the [biosynthetic arm](2026-11-21_gen_biosynthetic-edit-arm-on-clean-z-np.md)
and [D24](2026-11-20_legacy_d24-two-wave-edit-reach-on-exact-c3-510-misses.md). The former mixed the enumeration of many
net-zero two-step paths with an analogue seed set nearly always outside the tailoring window. The latter established a
real reach gain on a different cohort.

Use the [guarded pools](2026-11-24_c3-search_guarded-seed-pools.md) at eight seeds per lane. Query formulas are observed
from the benchmark labels solely for this formula-conditioned assay. Compute one-edit graph menus from the seed and
in reverse from the truth. The legal moves are graph 2-switch, fixed tailoring attach/detach, positional moves, same-site
exchanges of listed groups, and paired redox. Two nonzero steps are two elementary deltas. Evaluate with the exact
metric key at the endpoint. Require the same canonical drawing of an intermediate and confirm the second move from the
forward intermediate. Unsupported graphs, missing sources and unverified routes count as misses. The measured result is a
lower bound for larger vocabularies and equivalent intermediate tautomers.

### Predictions and compute before the run

On z_np, eight delta-selected library seeds will have exact reach through two edits for 14/204 queries [5, 26], versus
five [1, 12] for eight unrestricted library seeds. Writer and catalogue genomes plus both analogue lanes will reach
52/204 [32, 77] through two edits, excluding direct writer hits. Predict two-edit union .23 [.15, .34] on z_other and
.15 [.08, .24] on np500. Each lane is reported independently before unioning.

Estimate 0.23 CPU-h for the guarded audit, with analytic floor 0.15 CPU-h from enumerating one graph menu for every
eligible seed, the distinct reverse menus per query, and checking intersecting hashes. Two-step path products are
materialized only at witnessed intersections. Estimate 1.3 GiB anon with four workers, versus a 0.4 GiB minimum for
library/worker overhead and per-bag menu arrays. Zero GPU. Report CPU, anon peak, workers' RSS and actual coverage.

### Frozen analogue and catalogue read

Run the catalogue and two analogue lanes first, on the complete panels, while the writer draw cache is populated.
This read tests the delta-first claim separately from the writer. Expect 15–30/204 z_np hits in their union, with
at least 4 extra hits from the preferred analogue lane. Writer lanes are absent from this job. CPU estimate 0.16
CPU-h, floor 0.10, expected anon peak 1.3 GiB, minimum 0.4, zero GPU. The full writer-seeded union is a later read.

### Measured catalogue and analog reach

Job 24937 used 469 CPU-s, 0.794 GiB peak anon and a largest worker RSS of 0.315 GiB. The first number in
each cell is verified one-edit reach. The second includes both one- and two-edit witnesses. The denominator is
the whole held panel and there is no candidate ranking in this read.

| Panel | n | Catalogue | Any-formula analog | Delta-first analog | Union |
|---|---:|---:|---:|---:|---:|
| z_np | 204 | 26 / 35 | 3 / 8 | 0 / 8 | 27 / 43 |
| z_other | 534 | 28 / 51 | 0 / 6 | 0 / 5 | 28 / 54 |
| np500 | 500 | 145 / 199 | 18 / 44 | 20 / 63 | 156 / 229 |

Within two edits, delta-first contributes 2 z_np and 15 np500 queries missed by the catalogue and unrestricted
lanes. The unrestricted lane contributes 2 z_np and 2 np500 misses of the other two. Across both analog
lanes, 11 z_np and 70 np500 queries are reachable. The z_np gain in feasible donor coverage therefore gives a
small structural complement. Same-formula catalogue seeds account for most verified witnesses in this grammar.
[Audit receipt](../../data/tmp/c3_search_20261124/audit_db_analog/audit.json).

The clean-z unguided archive adds 8 z_np and 33 z_other direct hits outside the corresponding catalogue and analog
union at its K=40 cap. Its own top-25 conditional order reaches 11/204 z_np and 47/534 z_other. The combined
direct-plus-witness counts are 51/204 and 87/534, before applying any round nomination or rank cap.

### Separate clean-z writer reach

Audit the eight best eligible unguided writer seeds on both clean-z cells using the same graph grammar.
Predict 5–12 additional z_np edit witnesses beyond direct draws and the prior three-lane union. Estimate
0.04 CPU-h (floor .03), 0.85 GiB peak anon and .4 GiB minimum, no GPU. The np500 writer source will use
the same audit once its lane seals.

### Clean-z writer read

Job 24947 used 112.9 CPU-s and 0.574 GiB peak anon. Eight unguided writer seeds reach 25/204 z_np in one move
and 40/204 in at most two, and 80/534 z_other in one move and 144/534 in at most two. The writer's edit paths
add 17 z_np and 79 z_other truths outside the direct writer and three fixed seed lanes. The combined union
reaches 68/204 z_np (.333) and 166/534 z_other (.311), including direct writer draws. This measures witnessed
support before beam nomination. Reaching .30 in the issued z_np top 25 would require keeping at least 62 of
the 68 witnessed cases if these were the only available paths.
[Writer audit receipt](../../data/tmp/c3_search_20261124/audit_z_writer/audit.json).

Run the same top-eight writer witness audit on the newly sealed np500 unguided lane. Predict 40–95 hits within
two edits and 15–35 outside the fixed seed union. Estimate 0.045 CPU-h (minimum .03), .65 GiB peak anon
(minimum .4), no GPU.

### Complete np500 read

Job 24968 used 102.5 CPU-s and .665 GiB peak anon. Unguided writer seeds reach 107/500 in one move and
179/500 within two. Across the four seed lanes, the one-/two-edit union is 216/297 of 500. Including the 107
direct K=40 writer hits, the union reaches 309/500 (.618). Direct writer top-25 reach is 99/500.
The full query denominators and mechanical witness counts are independent of downstream ranking.
[Writer-only np500 receipt](../../data/tmp/c3_search_20261124/audit_np_writer/audit.json).
