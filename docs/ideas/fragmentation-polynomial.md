---
idea: fragmentation-polynomial
title: Sum over connected product ions by propagating mass distributions
status: open
since: 2026-12-12
pitch: Infer the complete distribution of charged connected fragments, including arbitrarily many bond losses, by sum-product messages on the molecular graph.
topics: architecture, forward-model, neural-ranker
---

# Sum over connected product ions by propagating mass distributions

## Claim

Select a charge-bearing site, transmit it through retained bonds and compute the full distribution of mass in its connected component. An edge that closes can transfer hydrogen or release additional neutral material. Directed retention, hydrogen exchange, local atom weights and the starting charge all depend on learned graph and acquisition states. A product with three, six or twenty boundaries receives exactly its own probability mass without an explicit product list. This gives a normalized spectrum for a complete graph, shares supervision among equivalent explanations, and supports differentiating the same evidence back into changes in the proposed graph.

For a tree rooted only to schedule messages, propagate two generating functions per vertex. The first represents the spectrum of the rooted component. The second weights it by the probability that the charged site lies inside. Merge child messages by multiplying these polynomials with a first-order marking variable for charge. When a boundary closes, the discarded child's marked component contributes to the final spectrum. Count each component just once. Extend to cyclic graphs by carrying joint connectivity across separators, or marginalizing spanning-tree approximations. Fourier evaluation turns polynomial convolution into pointwise operations. Multiple lattices preserve fine mass without requiring dense instrument-resolution vectors at every atom.

## Attempts
