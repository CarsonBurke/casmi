---
date: 2026-12-11
line: discovery
arm: refit-shortcut
status: planned
result: unknown
topics: eval-protocol, shortcut-leakage, inverse, retrieval-recall
code: inline TRAIN census below
---

## 2026-12-11 · Before the count

Search for refit-model, refit-catalogue, acquisition-only, metadata-only, formula exposure and fit-key found the [known-answer score](2026-12-11_discovery_refit-model.md), [catalogue construction](2026-12-11_discovery_refit-catalogue.md), [signed measurement projection](2026-12-11_board_refit-spectra.md) and [structural vocabulary](2026-12-11_discovery_refit-structure.md). No acquisition-only ceiling on these 12,750 owners surfaced. The same-formula comparison had .95938 RR@25. This retrospective count uses approved TRAIN only. No score, weight, catalogue answer, selection or reserve reads and no refit.

Measure how often the 18,038 family-excluded owners share a formula with fitting positives. Count exact Morgan radius-two neighbors at .65 against same-formula fitting owners. A match of formulas creates an opportunity to face a previously fitted positive in the catalogue. Actual membership remains unknown. Expect more than half the owners to have such a formula. Compare this with the 823 owners facing close isomers inside the receiver. Predict fewer than one quarter of the 12,750 primary owners face a family mate in the receiver.

For the 12,750 primary owners, partition by formula and identical input signature. A fixed ranking can earn at most H(min(25,m)) total reciprocal-rank credit across m distinct targets sharing that signature, even granting an oracle the mapping from each signature to its target set. Compare support of precursor bins alone, acquisition tokens, both sets together and their actual BF16 weights. The latter includes the fragment-dependent global normalization. Predict a ceiling below .90 for the combined supports alone. This is an information bound for one deterministic order per signature, with random permutation over exact ties. It cannot establish which evidence a trained model uses.

Quantify how the forced change of answer in the registered cyclic control mechanically differs from random permutation. For a perfect matched predictor and uniformly chosen wrong target the expected RR@25 is (H(min(25,m)) − 1)/(m − 1) at width m. For any deterministic common order its expected wrong-target score rises by (1 − matched RR)/(m − 1). Report the minimum and the bound using the prior aggregate grade. The realized lexical cycle is one control and need not equal that expectation.

One CPU through cpujob with 2 GiB cap and 27s limit. Predicted 2–8 CPU-s (.0023 CPU-h), .8–1.35 GiB RSS, floor ~1 CPU-s and .65 GiB for the runtime, signed sparse and structure payloads and authentication. Use compact receiver-only signatures, indexed same-formula pairs and bounded bit operations. No GPU-s.
