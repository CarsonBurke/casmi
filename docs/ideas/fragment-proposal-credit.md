---
idea: fragment-proposal-credit
title: Train fragment selection on the value of distinguishing rival structures
status: open
since: 2026-12-11
pitch: Reward a proposed connected fragment for the change it causes in the correct molecule's probability on a separate acquisition with the same rivals and compute budget.
topics: forward-model, architecture, training-recipe
---

# Train fragment selection on the value of distinguishing rival structures

## Claim

A rare ion that separates two plausible structures can be worth more than ten intense ions common to both. Learn which connected subgraphs to examine by measuring the effect of spending a fragment slot on them. A detector proposes graph regions using the candidate, its alternatives and the available measurements. Keep independent exploration over chemically valid alternatives, including regions missed by the initial fragment grammar.

During training, exchange one proposed region or a jointly necessary set for an alternative at equal cost. Recompute the competition among complete structures on a separate acquisition of the same molecule. The signed difference in log probability of the true identity, including probability outside the list, gives selection credit. A fragment that helps a rival more than the answer can earn negative credit. Estimate value across acquisition conditions, correcting for proposal sampling and withholding each receiving family from the scorer that issues its training targets. Preserve the broad competition when adding close comparisons.

Keep the relation between the graph region, physical ion, charge state, collision energy and measured peak. Several paths can lead to one ion. Combine mutually exclusive alternatives before spending observation slots, while keeping their separate structural origins available to the model. Repeated encodings of the same event confer no extra evidence. Use the learned value to allocate computation at inference, where the answer and the held acquisition are unavailable. Reuse the same comparisons to locate regions for graph repair.

[GLACIER mechanics](../reports/glacier-mechanics-2026-12-11.md) motivates this extension of [learned fragment slots](grammar-free-forward.md), [evidence across acquisitions](acquisition-replicated-rival-veto.md) and [proposal-conditioned graph repair](proposal-conditioned-graph-repair.md).

## Attempts
