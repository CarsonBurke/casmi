---
idea: writer-arbitration
title: Condition the writer's contribution on spectral support among search rivals
status: open
since: 2026-12-11
pitch: Learn how much probability belongs to new writer proposals from the strength of competing search candidates and agreement between the lists.
---

# Condition the writer's contribution on spectral support among search rivals

## Claim

Make a single posterior over the structures proposed by both routes and the event that both missed. On well-resolved spectra keep a confident search leader. When many search proposals have similar support, recognize that a strong generative answer might outrank all of them. Agreement on a structure can corroborate a weak search lead, and disagreement can be informative about what the whole retrieval system failed to find. Learn these tradeoffs jointly from how the models distribute their evidence among structural rivals. Every answer competes on the same scale, with agreement counted once and no need to know the true molecule's catalogue or exposure history at inference.

## Attempts

### 2026-12-11: Search confidence and shared keys

[Registered gate](../experiments/2026-12-11_discovery_writer-arbitration.md) on 845 development owners. Gate vs v32 +.01105 [−.00286,+.02513] exact, +.06589 masked. Shared answers accounted for +.04883 of the masked gain and unique writer answers +.02458. Compared with global weights the confidence gate gained .00800 on masked C3 but lost .00420 on members. Aggregate agreement and rank gaps left a tradeoff. Learning spectral compatibility for the new structures themselves would give the gate additional information.

Failure locus: inputs

### 2026-12-11: Sensitivity to acquisition exposure

The [supplemental refit](../experiments/2026-12-11_discovery_writer-arbitration.md) removed three owners and their three family peers before fitting and evaluation. Gate vs v32 +.01234 [−.00204,+.02689] on 839. On the PUB slice gate lost .02083 and on e180 it gained .02427. These opposing shifts warrant independent source comparisons. Upstream models remain fixed and may be non-nested.

Failure locus: comparison

### 2026-12-11: Portable inference

[Both portable rankers](../experiments/2026-12-11_discovery_arbiter-issue.md) reproduced every reconstructed development key in order. The external judge found no per-query RR change under lexical tie breaking. This separates numerical issue fidelity from unresolved generalization of the historical search scores, writer and calibrated weights.

Failure locus: comparison

### 2026-12-12: Catalogue vs generated upper bound after 40125 and 40469

[40925 and 40927](../experiments/2026-12-12_discovery_writer-frontier.md) found perfect source choice recovers 67 firsts on 238 artificial omissions and three on 89 genuinely unindexed cases. Uniformly lifting generated odds by two nats helps historical and hurts prospective. Only 25 of 89 genuine cases reached the joint list, so transfer of the source rule depends strongly on proposal support.

Failure locus: inputs
