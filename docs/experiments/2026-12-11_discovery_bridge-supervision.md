---
date: 2026-12-11
line: discovery
arm: bridge-supervision
status: running
result: unknown
topics: architecture, generation, writer, training-recipe
code: src/casmi/v35/bridge.py, tests/test_v35_bridge.py
---

## 2026-12-11 · Same partial graph, different missing bonds

The [Protenix review](../protenix-review-2026-12-11.md) found a molecular similarity target copied to many peaks. A candidate-level answer can satisfy it without identifying a relation. Test one supervised component of [spectral graph contrast](../ideas/spectral-graph-contrast.md). Given the very same two unmarked neutral pieces, predict the missing cross-component single bond from a query vector. Require the label to recognize any atom mapping that produces the exact same drawing.

[Attachment ranking](2026-12-11_discovery_attachment-rank.md) already collapsed rooted-site symmetries and improved RR .05672 given a rooted partner and a known site class. Its gain was −.00013 where one-cut elemental supports tied. [Frontier attachment](2026-12-11_discovery_frontier-attach.md) found both pieces in five of 13 common misses but retained only one at 24 slots under its local ranking. [Writer grammar](2026-12-11_discovery_writer-grammar.md) admits paths for 236/236 composition-compatible targets. [Graph completion v4](2026-12-05_specworld_graph-completion-v4-wrong-core.md) reported donor-only recoveries, so successful attachment under known pieces cannot establish de novo search. This test hides both endpoints, even their element classes, and isolates the objective conditional on the pieces.

### Prediction before tests

In synthetic neutral C/N/O graphs remove one single bridge and canonicalize only the remaining unmarked graph. Recompute hydrogen capacity from retained bonds. Consider all cross-component endpoint pairs with spare valence. Group by exact complete graph certificates. Keep answer membership in the loss only. Compare one arbitrary representative, marginal likelihood over all equivalent actions, and a marginal with inverse class-size base measure. Predict the first incorrectly pushes down alternative correct atoms, the second favors products with more equally scored paths, and the third yields equal probability per product at zero logits. Predict permutation-invariant values and gradients and fail-closed malformed or unsupported inputs. No graph store, spectra, owners, held roles, model checkpoints or external data.

Use two constructed intensity vectors with opposite bin preferences as a controllable signal. Given the same capped propane and oxygen, fit one exact gradient update from a tied endpoint head toward opposite products. Compare swapping and erasing evidence. Transfer the same parameters to capped butane and oxygen. Predict a reversal of terminal versus internal product odds under exchange and a tie under erased evidence in both sizes. This is an algebraic test of supervision and information flow. Neither the conditional signal nor access to the right pieces is established for real spectra.

Run CPUjob under 3G, two CPUs, 48s per targeted pass. Zero GPU. Minimum ~2 CPU-s, .45 GiB for imports and cached canonicalization. Expect 4–14 CPU-s (.004 CPU-h), ~.9 GiB resident including PyTorch and possible cold Numba. Unit fixtures consume only tiny arrays. No persistent data.

