---
idea: product-site-attention
title: Read a whole fragment through learned atom populations at its boundaries
status: open
since: 2026-12-12
pitch: Let every proposed cleavage attend to the atom environments on each side of its actual graph partition with cost linear in sites and marked cuts.
topics: inverse, architecture, forward-model
---

# Read a whole fragment through learned atom populations at its boundaries

## Claim

A product formula locates elements. Isomers differ in the environment each of those atoms carries into the ion, in which active groups they leave outside, and in how those groups interact with the cut site. Learn an overcomplete bank of normalized probability distributions across precursor sites, addressed by local valence, charge and distant directed graph context. For every marked cut a query from its endpoints and acquisition selects the relevant populations. Read the retained and departing sums under that query. Their enrichment relative to a uniform atom sample measures whether the actual subgraph retains the chemistry favored by the observation.

Address the complete atom graph from each event without materializing incidence over every atom-event pair. Express centered site probabilities as a conserved flow on any spanning tree. Summing all oriented boundaries of a fragment returns its exact population excess, even for two distant cuts or an opening on a cycle. Both query and site representations can be trained through this identity. Repeat after changing local chemical states as bonds break, and let subsequent observations weight the available site populations. The resulting evidence can also guide attachment in an unfinished graph.

## Attempts

### 2026-12-12: Acquisition and endpoint conditioning on sixteen atom populations

[Products](../experiments/2026-12-12_discovery_product-site-attention.md) compares marginal and site-dependent readout.

Failure locus: pending

### 2026-12-12: Whole-fragment retention and cut-conditioned recognition

[40919, 40937/38](../experiments/2026-12-12_discovery_product-site-attention.md). On original products 845/1,438, routed RR .55277/.76173 vs marginal .55361/.76160 and flux .55152/.76166. Erasing the retained and lost product fields costs .05113 [.01913,.08312] nats prospective conditional isomer likelihood. On exact-coverage peers the cost is .00006.

Failure locus: unexplained. The measured dependence on whole-product chemistry is concentrated among hypotheses with different explanations. These fits leave uncertainty over how to recover meaningful extra evidence from distinct graph partitions at identical observed coverage.
