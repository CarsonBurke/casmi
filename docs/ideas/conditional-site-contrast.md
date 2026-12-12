---
idea: conditional-site-contrast
title: Resolve competing chemistry while preserving all evidence shared by equivalent candidates
status: open
since: 2026-12-12
pitch: Learn conditional chemical odds where candidates explain the same observations, with exact conservation of their combined probability.
---

# Resolve competing chemistry while preserving all evidence shared by equivalent candidates

## Claim

A spectrum supports both gross statements such as the presence of a core and fine distinctions such as whether a specific acidic site supplied a neutral loss. Gross evidence can be extremely strong among many alternatives while carrying no information about which of two neighboring sites actually fragmented. The remaining information is the covariance of intensity, role, hydrogen transfer and energy with site environment under identical measured constraints. Give those distinctions their own conditional response inside the same model.

Within each measured question and offered molecular formula, define nested groups of candidates which share specified peak assignments. A group can start from either direction of the strongest measured transition and refine through weaker and less certain observations to the exact set of direct and paired claims. Learn how ion-specific recognition redistributes probability among group members, conserving the total probability assigned earlier. At each level a common response cancels in log odds, singleton updates vanish and learning receives an explicit conditional contrast between close rivals. The objective remains a proper likelihood under observed grouping, with auxiliary proper conditional scores focusing gradients on failures that the gross support cannot resolve.

Candidate probabilities remain comparable across formulas. Distinguishing evidence from rarer positional chemistry can gain capacity without relearning generic support, compensating the upstream gate, or competing with the many easy alternatives on every update. Evaluate transfer among unseen native drawings with identical support, the full joint decision and its within-group loss. Intervene separately on the chemical response and its assignment, preserving the same slate and base evidence.

## Attempts

### 2026-12-12: Mark likelihood ratios under exact K1 and K1+K2 mass conservation

[40755–40802](../experiments/2026-12-12_discovery_trajectory-contrast.md) on original products. Shared K1 assignment improves over erasure +.00344 historical and +.00265 prospective RR, but vs independently fitted six −.00433/−.00157. Exact K1+K2 assignment improves by .00020/.00023 over erasure. Reversal of assignment context within a scan changes exact RR by +.00093/+.00073. All simultaneous bands include zero.

Failure locus: unexplained. Assignment can partly compensate changes to a jointly trained base. These comparisons do not show that the learned ion-specific context transfers among equivalent rivals. At width 96 the local normalization itself changes one direct winner per panel.
