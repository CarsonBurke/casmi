---
idea: signal-conditioned-fragmentation
title: Keep fragmentation state independent of unmatched background
status: open
since: 2026-12-12
pitch: Learn chemical co-activation only among observations that the graph could have emitted, retaining its ordinary absence penalty and all one-peak likelihoods.
topics: inverse, architecture, training-recipe
---

# Keep fragmentation state independent of unmatched background

## Claim

Separate a candidate's activity state from its probability of producing each observation. Let M_pk be nonnegative explained mass for peak p under state k, m_p the mean across K states, A_k the total opportunity including unit background, A its mean, π_k=A_k/(K A). The [concerted reader](concerted-fragmentation.md) gives even an unsupported peak the relative state factor A/A_k. Many unrelated ions therefore favor a low-opportunity state together, potentially rewarding an implausible candidate. Remove this source of apparent covariance while preserving the original independent log score. Draw the peak's foreground indicator first, with probability m_p/(1+m_p). Conditional on background its state distribution equals π. Conditional on foreground its distribution is proportional to M_pk. The resulting ratio r_pk=(1+M_pk A/A_k)/(1+m_p) is positive and has unit prior mean. Use the same reliability attenuation 1−ρ_p+ρ_p r_pk and integrate jointly once. The log correction is exactly zero if fewer than two measured peaks have nonzero route mass. The original opportunity integral remains active even when all peaks are unmatched.

The raw-dose score is still vulnerable to overconfidence if the shared state echoes existing evidence. Learn temperature on the dependent component using held training families, separately from the native price and independently for ordering and composition. Measure its margin against a model with all one-ion marginals fixed, the original concerted reader and a loss-matched independent fit. Compare within equal nonempty measured support, disjoint assignments and mixtures of strong emissions with many unassigned peaks.

## Attempts

### 2026-12-12: Algebraic control prompted by matched fixed-support comparisons

Searches for concerted background, unmatched activation and no-hit background found [40756/57](../experiments/2026-12-12_discovery_observed-concerted-fragmentation.md) and no implementation of this factor. For unsupported peaks, factors in the original reader are affine in A/A_k with nonnegative slope. Their covariance is nonnegative and the joint expectation of two such factors is 1 + ρ_p ρ_q Var_π(A/A_k). It can increase an unsupported structure's score on a richer acquisition. At the original fit, the isolated bond-state log correction gives preference .22060 history and .28592 prospective among all isomers. Whether the unmatched background accounts for this orientation remains undecided.

Failure locus: review. No measurement of the new factor yet.
