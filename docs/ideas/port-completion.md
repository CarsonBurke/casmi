---
idea: port-completion
title: Learn the correct complement to a supported terminal fragment before enumerating pairs
status: open
since: 2026-12-12
pitch: Start from any part the measurements support, infer the residual graph and its attachment, and optimize the probability of covering the right complete graph across all valid cuts.
---

# Learn the correct complement to a supported terminal fragment before enumerating pairs

## Claim

Train the writer inside the scoring network to explain a spectrum after assigning a chemically complete terminal fragment to a specified attachment. Keep each ion available to both the terminal and the residual structure, including alternative adducts and cut-spanning products. Use the two constituent hypotheses jointly to resolve each ion. Let a conditional decoder retrieve or construct the unassigned part, including its own rings. Credit recovery of the complete identity by any valid path, retaining a direct generation path when a terminal cannot be isolated. Optimize the probability of finishing ahead of the actual competitors the model selects.

## Attempts

### 2026-12-12: Measure how much of the right molecule the current proposals already contain

[Writer closure](../experiments/2026-12-12_discovery_writer-closure.md) tests the necessary condition for repairing an incorrect generated proposal by retaining a single rooted component.

Failure locus: pending

### 2026-12-12: Blindly select supported ends from the actual 38424 menus

[38454](../experiments/2026-12-12_discovery_writer-closure.md) found that 150 of 186 absent targets missing from every proposed drawing have at least one intact balanced side in those proposals. [38476](../experiments/2026-12-12_discovery_terminal-start.md) selected 16 exact rooted ends from the top 25 generated drawings. The coverage rule includes a correct end for 314/446, among them 72 whole-graph misses, 35 outside the two-donor grammar. A source of new exact structures must infer the residual under its own constraints. This is the open task in the [writer audit](../reports/opt-writer-2026-12-12.md).

Failure locus: inputs

### 2026-12-12: Allocate complete-graph scoring calls between direct proposals and residual rewriting

[Conditional completion](../experiments/2026-12-12_discovery_rel-completion.md) retains 16 predicted terminal sides, retrieves and rewrites compatible residuals and prices the resulting complete drawings under the original single checkpoint.

Failure locus: pending

### 2026-12-12: Conditional completion reaches additional targets and demotes more

[38553](../experiments/2026-12-12_discovery_rel-completion.md) on reused TRAIN with supplied composition and identical whole-graph calls moved exact coverage from 260 to 279 of 446. Six additional structures lie outside the original two-donor grammar. Methyl boundary recovered the same six. The conditioned arm's extra correct offers added 1.08 summed RR but its changed competitors cost 13.84 on answers both arms reached. The main failure in this implementation was the unchanged single network's ordering under its own rewrites. Retaining an endpoint made more exact keys available. The comparison leaves the value of the actual endpoint context uncertain.

Failure locus: objective

### 2026-12-12: From raw measurements to actual emitted molecules

[Raw completion](../experiments/2026-12-12_discovery_rel-raw-completion.md) gives the inverse only measured acquisitions and a single FIT fragment vocabulary. Compare direct bridge completion and edits of ordered raw seeds against the existing catalogue-only order on both historical global exclusions and the prospective corpus.

Failure locus: pending

### 2026-12-12: Raw formula and mixed source closure

[39020](../experiments/2026-12-12_discovery_rel-raw-completion.md) recovered 84 historical masked structures from joins and another 19 by real seed edits. At .15 the direct policy paid 45 and added .00483 on the historical mixture. For prospective unindexed owners the correct measured formula reached the writer in 43/89 cases, with 18 recoveries. All 22 Enveda cases saw their formula, with 14 recoveries. The same setting lost .00167 prospective. At TRAIN odds direct gained .00029 within uncertainty. Improving which new offers survive competition is distinct from making more offers available.

Failure locus: objective

### 2026-12-12: Separate graph opportunity from scoring on raw menus

The [post-grade grammar audit](../experiments/2026-12-12_discovery_rel-raw-ceiling.md) compares which target substructures are represented in FIT against the archived no-writes route. The [physical competition](../experiments/2026-12-12_discovery_rel-raw-hazard.md) prices the generated top 128 and indexed top 128 under the identical conditional ion evidence.

Failure locus: pending
