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
