---
idea: residual-generator-budget
title: Allocate discovery slots by incremental coverage over issued molecular keys
status: open
since: 2026-12-11
pitch: Train search to explain the residual uncertainty after the current candidate set, then spend each additional scoring slot on a distinct plausible missing key.
---

# Allocate discovery slots by incremental coverage over issued molecular keys

## Claim

Make the generator aware of structures already explained by the measured ions and the proposed structures that remain plausible. Assign probability to the unrepresented part of chemical space conditional on this set, learn which formula, retained subgraph and generative route cover it, and sample under those constraints. Score and update the posterior after each allocation. A catalogue edit, a graph completion and a free writer can cover very different answers even at similar standalone recall. The quantity of interest is the probability mass a new key covers beyond the existing hypotheses at its full marginal cost.

## Attempts

### 2026-12-11: Backfill distinct writer proposals over v32

[Replay](../experiments/2026-12-11_discovery_writer-complement.md). Of 238 masked queries, v32 reaches 193. Writer V5 reaches another 24 even with only 143 supported physical queries, the alternating c2 and V5 route adds 29, and archived GC adds zero. Deduplicating before K24 has no measured advantage over native V5 K24 in this replay. Calling the writer only on low-margin bags loses seven gains at a similar proposal budget.

Failure locus: comparison

### 2026-12-11: Uniform raw formula-conditioned proposals

[Raw replay and v33 hook](../experiments/2026-12-11_discovery_writer-complement.md). At native K16, the raw writer raised masked coverage from 193/238 to 225/238 including all 17 historic writer-exclusive misses. It added zero member truths in 7,488 new member slots. Equal reciprocal-rank votes gained .10755 C3 MRR but lost .11900 member MRR. The eight historical acquisition matches all concerned three member queries. The masked improvement cannot by itself establish leaderboard transfer. The separate v33 activation retains ordinary candidates and gives generated keys no privileged rank or database prior.

Failure locus: comparison
