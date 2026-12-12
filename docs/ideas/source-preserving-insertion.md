---
idea: source-preserving-insertion
title: Learn only the probability and order of discoveries missing from search
status: open
since: 2026-12-11
pitch: Hold calibrated search logits fixed and learn the total probability of a new writer answer separately from its identity.
---

# Learn only the probability and order of discoveries missing from search

## Claim

Agreement between retrieval and a generator already carries useful information. Preserve it exactly while allowing an independent discovery to win. Estimate the probability that a new writer proposal contains the answer from its spectral competitiveness and the confidence of the incumbent search. Distribute that probability across the new keys using their conditional rank and measured spectrum compatibility. Ten interchangeable weak alternatives should not overrule a strong search merely by appearing ten times. Keep the relative odds of all existing alternatives and the missed-answer event unchanged. New hypotheses can earn their own probability without disrupting any existing comparison.

## Attempts

### 2026-12-11: Conditional writer-only likelihood

[Anchored writer insertion](../experiments/2026-12-11_discovery_anchored-writer.md) preserved every existing score. After exposure-family removal, ordinary folds gained .00168 vs global while leave-library transfer lost .00138. The latter discovery probabilities had .85353 AUROC within libraries but .37190 between. They predicted .94 new answers for Enveda-180 despite 28 observed and 26.98 for other libraries despite three observed. The source fit still depends on positive prevalence in the remaining training libraries. Adjusting the distribution within writer alone preserved the incumbent mass and gained .00033 on transfer, with an interval crossing zero.

Failure locus: training-signal
