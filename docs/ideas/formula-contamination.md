---
idea: formula-contamination
title: Bound likelihood ratios between formulas when reliability is uncertain
status: open
since: 2026-12-12
pitch: Learn uncertainty in the relative likelihoods of active chemical formulas so no one miscalibrated measurement or catalogue exposure proxy can overrule the other evidence without limit.
topics: inverse, architecture, formula-adduct
---

# Bound likelihood ratios between formulas when reliability is uncertain

## Claim

A calibrated conditional model can identify the best structure within each formula while reporting absolute scores on incompatible scales. An incorrect assumption about catalogue availability or a misplaced chemical likelihood can erase the whole correct formula before the structure evidence matters. Model the formation of relative odds as a measurement process with nonzero risk of an uninformative or swapped comparison. Let upstream structure evidence adjust a distribution over physically admitted formulas, then let a fragmentation likelihood update each formula in proportion to the consistency of its structures. For each comparison estimate the probability the proposed log-odds update is unreliable given measured signal, background, alternative fits and coverage. Bound these odds when the comparison could be contaminated. Preserve a physically grounded answer when the structure prior alone or the chemical likelihood alone is uninformative, including the possibility of a formula without a retained drawing. Keep all the relative evidence among isomers in either case. Train the complete process on the actually searched menus.

One limiting case takes a symmetric flip probability e in a binary comparison with clean likelihood ratio r. The observed ratio becomes ((1−e)r + e)/(e r + (1−e)). This is a coherent posterior update on a comparison with swapped observation labels. It converges to one as e approaches .5. Map this to multiple formulas by comparing each with a common background, or estimate pairwise probabilities and project the contaminated log odds into a consistent distribution. The latter avoids trusting a normalizer computed under one enormously overconfident hypothesis. Both techniques become unrestricted Bayes updates at zero contamination. Their log-odds sensitivity is bounded even if the evidence used to form the original comparison was arbitrarily wrong.

## Attempts

### 2026-12-12: Fixed contamination and active support

[Path contamination](../experiments/2026-12-12_discovery_path-contamination.md) compares two projections and several posterior limits on the independent two-boundary model, with uniform information and KL trust controls.

Failure locus: pending

### 2026-12-12: Limits under reliability failure

[39551/52](../experiments/2026-12-12_discovery_path-contamination.md) verified all activation constraints and independent conditional probabilities. Ten percent contamination of pairwise reader ratios lowered formula NLL .655→.316 and .144→.125, while preserving only 11/22 and 21/35 corrections to first place. Common-background contamination kept 16/22 and 33/35. Contaminating availability alone was harmful. Restricting activity marginalization to formula mass kept 21/22 and 34/35.

Failure locus: implementation. A universal error rate ignores the quality of a particular disagreement. Even conditioning on the slope of divergence from the prior erased 22 prospective firsts. Estimate reliability from a measurement model that distinguishes an unreliable reader from a correctly overturned availability prior.
