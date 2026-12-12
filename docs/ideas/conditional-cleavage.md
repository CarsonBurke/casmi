---
idea: conditional-cleavage
title: Infer which bonds were active before pricing charged fragments
status: open
since: 2026-12-12
pitch: A repeated neutral loss changes which charged fragments and missing partners a molecule predicts. Infer those bond activations from all scans and propagate them through the fragmentation graph.
---

# Infer which bonds were active before pricing charged fragments

## Claim

Every ion pair provides weak evidence of a directed neutral loss. If several distinct fragments shed the same substituent, the posterior probability of a bond breaking can change substantially. That posterior changes both the mass and intensity distribution of the other charged products and the cost of missing expected ions. A compatible fragmentation tree should concentrate those responses on chemically connected endpoints, respect hydrogen and charge transfers, and retain the competing explanations when multiple trees account for the evidence. An uninformative observation has exactly zero effect on the conditional rates. Use each ion once in the joint probability and train on the competition between every answer explainable by the same acquisition.

## Attempts

### 2026-12-12: Directed conditional response

[Conditional cleavage](../experiments/2026-12-12_discovery_conditional-cleavage.md) uses the posterior change of each latent directed activity to change the states supporting every first- and second-order product. Measure the credit due to the transition itself, the response to it, and direct-precursor reuse separately.

Failure locus: pending

### 2026-12-12: Separating the transition evidence and the conditional response

[40136/37](../experiments/2026-12-12_discovery_conditional-cleavage.md) posterior .73128/.51200, marginal only .73053/.51193, control .72286/.50624. Reversing the posterior updates costs −.00015/.00006. Even on supplied multi-scan cases with the same carrier the cost is only .00046. A single oriented activation change did not tell the model which other measured ion resulted from that cleavage. Preserve the exact parent-child pair and condition the path likelihood on that edge.

Failure locus: inputs
