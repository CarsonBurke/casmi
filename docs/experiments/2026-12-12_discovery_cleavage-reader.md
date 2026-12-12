---
date: 2026-12-12
line: discovery
arm: cleavage-reader
status: running
result: unknown
topics: inverse, architecture, training-recipe, dev-panels
code: scripts/discovery/cleavage_fit.py
scratch: data/tmp/discovery_cleavage_reader_20261212/
---

## 2026-12-12 · Assignment before aggregation

Records search for peak-pair-triangles, attachment-rank, ion-bridge and transfer-residual found [36669](2026-12-11_discovery_attachment-rank.md) +.05672 on attachment menus, [38684](2026-12-12_discovery_transfer-residual.md) +.06451 on actual supplied-inventory menus including catalogue counts, and [38647](2026-12-12_discovery_ion-bridge.md) sharing support among isomers. [Peak pairs](../ideas/peak-pair-triangles.md) considered triangle updates without tying them to candidate sites. The raw development natural-product weakness [38739](2026-12-12_discovery_observed-issue.md) motivates physically conditional evidence that can exceed a graph or survey prior.

Fit conditional order of all 70,902 FIT owners, using reached owners' cross-entropy in the actual ranked menu at fixed transfer offset. Keep outside probability fixed for separation. Preserve every measured bridge explanation and its direction and charge. Every observed peak has an extra clutter explanation. For each bond estimate directed rates including no observation, and score signed mass, loss, scan conditions and charge transfer on actual events. Learn an update for other occurrences of the same or complementary fragment, excluding self. Read independent and paired heads as alternative models. As a negative control break binding by shifting each event to a different cut of the same molecule, preserving peak support and residuals. Add the same learned correction at fixed joint offset to assess effect with public features. No legacy scores, reserve or training on historical labels.

Before seeing results forecast TRAIN 18,038 supplied formula RR@25 .606 independent and .610 paired vs .591109 transfer. Joint .654 vs .641480. Forecast >.006 drop on rebinding, >.002 gain of paired over independent among owners with equal-support rivals, historical .205 paired vs .188 and .468 joint vs .459, masked loss from public attributes remains >.04. Exposed development only. Failure hypotheses include sparsity of non-bridge fragmentation in the record, false confidence in simple water losses, and the search projection already owning this signal. Freeze all outcomes before judging. Primary falsifier is paired transfer RR with uncertainty vs transfer, disclose indexed and C3 reversals.

Compute budget ex ante. CPU planning, publishing and focused tests .015 CPU-h, minimum .003 for signed input checks and Python/Torch, .8 GiB anonymous vs .45 required imports. Real GPU profile 16 GPU-s including input and graph startup, minimum 5s hashing and uploading. Two 4-pass arms over 118M events and all cuts per pass. Forecast 110 GPU-s training and 14 issuing, analytic lower bound 1.4s streaming at ~2TB/s for ~3TB traffic and .45s BF16, plus ~6s checks, upload and launch. Use the profile to revise the plan and remove excess movement before full training. Peak 3.2 GiB anonymous host (floor .9 for inputs, code and pins), 10 GiB card (min ~5GiB packed graph, events and static buffers), inference 2.4 and 5.0 GiB. One pass over owner-balanced batches per epoch, device-only segmented arithmetic. No model selection on the receiver.
