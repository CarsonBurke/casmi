---
date: 2026-11-24
line: c3-search
arm: exact-tailoring-audit
status: running
result: unknown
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
