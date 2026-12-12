---
idea: generated-order
title: Preserve catalogue ranks when a writer can better order generated candidates
status: open
since: 2026-12-11
pitch: Give a structure writer control of generated identities wherever the existing ranker has allocated discovery positions, with no ability to displace its catalogue competitors.
topics: writer, decision-layer-2q, eval-protocol
---

# Preserve catalogue ranks when a writer can better order generated candidates

## Claim

A learned model can distinguish two novel structures far better than it can estimate the relative chances of known and novel chemistry. Express these as separate decisions. Preserve the complete ordering of slots allocated to each source, including the tail beyond the paid budget. Route the best independent measurement of conditional structure identity into each source's slots. This lets a supported candidate recovered far down the slate replace a weak proposed isomer while leaving all catalogue choices and their positions intact. Ultimately learn the shape of each source's posterior independently of its ordering, allowing stronger evidence to change source allocation only when it has earned trust on that decision.

## Attempts

### 2026-12-11: Place generated identities using frozen V5 likelihood

[37810](../experiments/2026-12-11_discovery_generated-order.md) kept all catalogue positions and every source probability while reordering the generated keys on the frozen 37789 scores. On 839 held by library, members were unchanged and masked RR rose .00956, with six additional paid hits. Exact +.00143 [−.00018,+.00313]. Of 31 writer-only answers, 17 had a generated first slot and one reached it. The strongest apparent gain is in ordering generated Enveda alternatives. Even perfect order under this allocation caps 69 shared NP questions at .62502.

Failure locus: comparison. The intervention met its catalogue-rank guarantee. The historical development comparison is adaptive, uncertain on aggregate, and conditional on the input writer's spelling and already exposed candidates.
