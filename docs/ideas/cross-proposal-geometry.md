---
idea: cross-proposal-geometry
title: Compare generated and retrieved keys through the structures their strongest rivals support
status: open
since: 2026-12-11
pitch: Use the distribution of structural neighbors across spectral search and generative proposals to decide which individual structures to trust.
---

# Compare generated and retrieved keys through the structures their strongest rivals support

## Claim

When a writer proposes a previously unseen structure, its support among the strongest spectrum-compatible neighbors can distinguish a plausible edit from an arbitrary guess. When two systems agree on one exact answer, close structural competitors on either side reveal whether agreement reflects a genuinely discriminating fragment or a family of equally plausible isomers. Compare each key to its rivals in both lists. Learn both the probability of the structure and the conditions under which one source corroborates another. A new structure should be able to lead even when search has no entry for it, while a correct search leader survives misleading agreement on a nearby alternative.

## Attempts

### 2026-12-11: Spectrum evidence on the actual writer union

[Choice comparison](../experiments/2026-12-11_discovery_choice.md) recovered Spec2FP evidence for 10,385 new keys. The competitor arm gained .01428 on masked C3 and .00053 exact over global. Direct inverse and physical scores alone gained .00347 exact. Neither gain held when withholding whole acquisition libraries. Rank accounting localizes almost all member transfer loss to correctly shared answers, despite positive contributions on masked answers. The cross-candidate adjustment can undo valuable agreement even while ranking novel predictions better.

Failure locus: objective
