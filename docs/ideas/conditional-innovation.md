---
idea: conditional-innovation
title: Reuse only the spectrum evidence that the path likelihood cannot explain
status: open
since: 2026-12-12
pitch: Make the retrieval energy a conditional measurement given the ion likelihood, preserving its information between physically indistinguishable graphs.
---

# Reuse only the spectrum evidence that the path likelihood cannot explain

## Claim

A good retrieval model will learn both ion evidence and correlations the path likelihood has yet to represent. Repeating the evidence once a molecule is retrieved makes a confident retrieval error harder to dislodge. Yet deleting its contribution discards genuine information when two isomers generate identical modeled fragments. Infer a distribution over the retrieval responses possible at fixed physical evidence, inventory and acquisition. Divide the original spectral likelihood ratio by the ratio already predicted by these conditions. Seek the complete conditional experiment, down to competing peak assignments in a single scan. Optimize these assignments through conditional structure and formula likelihoods. A library observation or a newly generated structure belongs in the same inference, with the evidence already implied by its mode of selection cancelled.

## Attempts

### 2026-12-12: Learn the marginal native contribution in a neighborhood of potential competitors

[Conditional innovation](../experiments/2026-12-12_discovery_conditional-innovation.md) conditions on a smooth window of path likelihood and exact formula. Parameterize the redundant fraction within and between formulas independently. Compare to half strength, the best measured fixed treatment on an earlier reader, and no change.

Failure locus: pending

### 2026-12-12: Conditional pricing on production re-gates

[Production re-gate](../experiments/2026-12-12_discovery_regate-innovation.md) tests whether fitting reaction evidence and the within and between formula inverse attenuation together can improve on a fixed discount at the same chemical input, including a changed retrieval family.

Failure locus: pending

### 2026-12-12: Learned global calibration and a pathological local derivative

[40469](../experiments/2026-12-12_discovery_conditional-innovation.md) carried .444 of native contrasts within the formula and .612 of native between-formula evidence, gaining .01293 and .01877 on the two products roles. Conditioning on the physical logit itself made one in three pair margins decrease as its preferred physical score increased. The local gate changed the meaning of a unit of spectral evidence while the model was learning it. An externally defined resolution variable, or an explicit conditional observation law independent of its own likelihood ratio, could avoid this.

Failure locus: objective
