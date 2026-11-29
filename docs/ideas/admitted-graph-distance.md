---
idea: admitted-graph-distance
title: Certify the full admitted graph neighbourhood before selecting edit seeds
status: open
since: 2026-11-28
pitch: Measure the nearest admitted graph under the actual edit cost using a certifiable index independent of Morgan retrieval rank.
---

# Certify the full admitted graph neighbourhood before selecting edit seeds

## Claim

Index every admitted structure by invariant lower bounds on label and bond edits. Search every graph that can still improve the nearest certificate, giving a distance interval and a minimum-edit path when the bounds meet. Calibrate whether a generator should infer new subgraphs or change local graph structure from an admitted seed. Use the index in serving only with an inferred graph state, because the labelled nearest structure is an oracle diagnostic.

## Attempts

### 2026-11-28: Full-roster categorical lower-bound screen

The signed atom, bond order and label multisets certify 108/193 V5 z_np
misses and 165/416 W1 historical C3 parent misses beyond six edits from
every admitted drawing. The stronger check excludes 103/174 misses beyond
V5 plus MSG. This improves the earlier composition-only bound, and only
a verified alignment can establish a near donor.

Failure locus: inputs for the certified-far cases

[Whole-roster graph bounds](../experiments/2026-11-28_ideate-reach_whole-roster-graph-bounds.md)

### 2026-11-28: Align the two fixed shortlists surviving coarse bounds

Two new feasible alignments at ≤6 raise the combined support to
4/193 clean V5 K48 misses. Local bounds after 695 pair checks certify
154 beyond six across every admitted drawing. In the 174 misses of
both V5 and MSG, two are near, 143 far and 29 unresolved. This is a
conditional geometry result independent of blind parent retrieval.

Failure locus: inputs for known near supply

[Admitted near frontier](../experiments/2026-11-28_ideate-reach_admitted-near-frontier.md)

### 2026-11-28: Sweep every graph within the categorical threshold

Across all 193 z_np K48 misses, 5 have an admitted ≤6 witness, 161 are
certified farther and 27 are unresolved at the per-pair exact solver
cap. Beyond MSG this is 3/150/21. W1 historical C3 parent misses give
31/326/59. No query reached the shared loop cap. Even treating all 21
post-MSG unresolved z_np queries as near, at .30 net RR the strict
admitted one-seed route projects under +.01.

Failure locus: inputs for local admitted repair

[Complete admitted frontier](../experiments/2026-11-28_ideate-reach_admitted-complete-frontier.md)

### 2026-11-28: Join geometrically close W1 misses to clean all-query Writer

Clean V5 reaches 11/31 near and 262/326 certified-far historical C3
misses at K48. The near–far contrast is −44.88 pp [−61.82,−27.57].
Twenty near residuals remain and 19 come from the historical pub
source. This separates a local structural difficulty from genuine
hidden absent natural-product transfer.

Failure locus: inputs for transfer

[Clean W1 near overlap](../experiments/2026-11-28_ideate-reach_clean-w1-near-overlap.md)
