---
idea: rival-ion-field
title: Compare the ion assignments of every plausible molecule at once
status: open
since: 2026-12-12
pitch: Recover discriminating reactions by letting all candidate molecules compete for every ion and iteratively repricing the shared explanations.
---

# Compare the ion assignments of every plausible molecule at once

## Claim

A molecule explains many peaks simply because its formula or scaffold makes them inevitable. The informative observation can be a faint peak at which two otherwise convincing molecules differ. For each observed ion infer the distribution of plausible assignments in each structure. Let the competitive molecules define the expected chemical explanation at every peak. Update the identity distribution by conditioning on the distinguishing observations, and repeat as the relevant rivals change. Use disagreement to request additional molecules and to supervise hypotheses about the unresolved region of an incomplete graph.

## Attempts

### 2026-12-12: Complete ion competition

[atom-council](../experiments/2026-12-12_discovery_atom-council.md) trains a dense comparison over the joint assignments of every real slot, peak and chemical head with a normalization over both leaders and all live alternatives.

Failure locus: pending.

### 2026-12-12: How much of the competition matters

[41562](../experiments/2026-12-12_discovery_atom-council.md) relative evidence vs isolated +.11166 prospective alone, posterior vs uniform +.00159. At .25 vs incumbent +.01124 on prospective but −.00443 W1.

Failure locus: comparison. Relative chemical expectations from the whole alternative set helped this model. The specific posterior over rivals contributed little to the final decisions. Alternate slates and priors sharply change the observed utility.

### 2026-12-12: Recycle rivals separately for each peak

[Atom cavity](../experiments/2026-12-12_discovery_atom-cavity.md) recomputes each ion's rival expectations from all other first-pass bids. The per-ion updates can now use distinct distributions over molecular alternatives.

Failure locus: pending.

### 2026-12-12: [Atom cavity](../experiments/2026-12-12_discovery_atom-cavity.md)

41691/41708/10 K3 with ion-specific posteriors .85902 internal vs .86780. W1 −.00079, NP500 −.00595, prospective +.00492.

Failure locus: implementation. This one extra pass over aggregate explanations moved few decisions. Competition itself and spectral specificity remain distinct questions.
