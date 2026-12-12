---
idea: retrieval-outside-choice
title: Separate retrieval failure from uncertainty among recovered molecules
status: open
since: 2026-12-11
pitch: Measure whether a search recovered the answer from the shape of physical evidence, then distribute its mass over the distinct proposed molecules.
---

# Separate retrieval failure from uncertainty among recovered molecules

## Claim

Each failed discovery carries a supervised measurement of the search process. A spectrum whose proposed structures explain it poorly should send probability to additional search. A spectrum with several excellent explanations should train the reader to resolve the differences between those structures. Learn the event that every proposal is wrong and the exact conditional distribution over recovered molecules together. The event sees a permutation-invariant summary of competition. Each source can supply many related alternatives, so test whether assigning probability to particular molecules within each source contributes beyond its total probability. Preserve the full probability of each source in that intervention. An accurate reader would decide whether to refine the present molecular assignment or spend the next measurement and generation budget on missing possibilities.

## Attempts

### 2026-12-11: Fit event and conditional logits on censored historical search

[37530](../experiments/2026-12-11_v35_retrieved-reader.md) scored 1,505 training owners in five internal family folds. Conditional ordering lifted RR@25 from .08094 with keys tied within each source to .40963, preserving source mass. The entire positive difference came from catalogue answers. Missing-answer Brier improved .00112 over width plus source, with the interval spanning zero. Only 2.63% of generated candidates survived certification and every list was partial. A test of search failure on complete lists requires evidence for all rivals with a common admission rule, including answers genuinely absent from that search.

Failure locus: inputs
