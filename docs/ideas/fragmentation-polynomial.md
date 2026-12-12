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

### 2026-12-12: Fit complete connected-component messages into five live subtree registers

[42022 and 42026](../experiments/2026-12-12_discovery_poly-tree.md) project and independently verify every retained FIT positive and five 15-slot menus. Two passes over each selected tree optimize root and subtree order for peak stack size. Replaying 487,516 position-variant combinations needed at most five live subtree messages, even though tree depth reached 63. The union of four variants covers every native edge.

Failure locus: inputs. Spanning trees do not preserve simultaneous cyclic connections. Deterministic sampling depends on the original local atom order, and four equal draws repeat one of the three possible trees on 55 triangle-only cyclic graphs. This check establishes a schedule for the component law without measuring its ability to distinguish candidates.

### 2026-12-12: [Atom poly](../experiments/2026-12-12_discovery_fragment-polynomial.md)

42035/37/38 held 4008 detector NLL 5.80086. RR@25 history +.00447 [.00151,.00808], prospective +.00249, W1 −.00118 H1 −.00345 NP500 −.00240.

Failure locus: comparison. Ion likelihood clears prediction, ranking against v13 fails to improve on three exposed panels.

### 2026-12-12: [Atom isotope](../experiments/2026-12-12_discovery_fragment-transfer.md)

42041/44/47 held 4008 nominal 4.82586 fine 6.69372 mean 5.75979 (−.04107). Prospective RR +.00369 [.00163,.00600], W1 −.00097 NP500 −.00599.

Failure locus: objective. Exchange direction improves actual ion likelihood. Its relative molecular score does not consistently beat leaving it out. Next ask which local reaction features predict correct assignment.

### 2026-12-12: Competing structures with complete local reaction schedules

[42050/55](../experiments/2026-12-12_discovery_poly-rivals.md) verify all 989,400 positions of a retained 15-way FIT competition. Every variant supports the same maximum RPN stack of five. The learned detector gradients can now be compared across structural rivals at the exact original native atom indices.

Failure locus: comparison. The positive is forced into the final position on 8,110 retained owners. The intervention preserves a useful learning event on missing positives and changes both rank and prior distributions. A held forced menu alone cannot determine natural transfer.
