---
idea: proxy-panel-power
title: Design paired development tests for the smallest effect the full search can resolve
status: open
since: 2026-12-11
pitch: Size a prospective panel in independent chemical families, across the entire search and across uncertainty in how much score comes from novel chemistry.
topics: eval-protocol, dev-panels
---

# Design paired development tests for the smallest effect the full search can resolve

## Claim

Use the covariance of prior paired changes to design a panel that can discriminate improvements to a whole molecule identification system at deployment scale. Simultaneously bound the gains over every competitor in the search, retain dependence within chemical families and devote independent families to member and absent chemistry in proportion to their weighted uncertainty. Require the power calculation to survive changes in the mixture and in the availability of catalogue priors. This separates decisions that need more independent evidence from those that need better domain match, and lets a large search retain its losing trials without spending the same evaluation budget on redundant acquisitions.

## Attempts

### 2026-12-11: Prospective sample sizes from 118 paired development contrasts

[Panel power](../experiments/2026-12-11_board_panel-power.md) found a .03056 median 80% detectable exact improvement over the registered menu. Only 10/118 comparisons had estimated power of 80% for .010. At fixed maximum historical stratum variance, a .030 gain across both mixtures and prior conditions would require about 2,374 independent families for one prespecified pair. Even the best allocation saved only 1.6% against an 85/15 design under that variance model. Acquisition composition, natural absence and shared training errors remain unresolved.

Failure locus: comparison

### 2026-12-11: Source-constrained panel assignment on the training-only projection

[Capacity simulation](../experiments/2026-12-11_board_panel-capacity.md) assigned 2,600 NP-like owners in disjoint families for the .030 design across instruments with synthetic joint power .8803. Using all 572 eligible NP-like timsTOF families gave .0761 joint detection for that effect. The current source and chemistry intersection lacks the required family support. Prospective simulation cannot establish actual training performance.

Failure locus: data

### 2026-12-11: All-acquisition ancestry and prospective V34 capacity

[Locked plan](../experiments/2026-12-11_board_panel-feasibility.md) finds all 55,945 training families already admitted by FoldA, native V5 and the v13 measured input pool. With refits and historical support plus response chemistry and formula cuts, 12,915 member and 296 natural-absence families permit a 2,086 + 288 broad assay. Applying NP-like status leaves 1,064 + 3. The 2,600-owner primary has only 43/262 absences with a historically supported acquisition. A fresh comparison needs independent ancestors and a check that both arms operate on the receiving measurement domain.

Failure locus: data

### 2026-12-11: Positive training projection for the prospective comparison

[Training allowlist](../experiments/2026-12-11_board_panel-allowlist.md) reproduced the locked roles and verified the 530,024 allowed acquisition–owner pairs after publication. Downstream producers still need to verify every input and derived training ancestor. The physical pairing alone cannot demonstrate an independently fitted comparison.

Failure locus: comparison

### 2026-12-11: Approved physical input for a prospective refit

[Training sampler](../experiments/2026-12-11_board_panel-spectra.md) verified 87,000,214 raw peaks and 530,024 approved acquisitions in both stores. Every approved spec_id differs from its physical row. Pinning the positive physical projection before forming owner bags prevents expansion through non-approved recordings in this adapter. Fresh fitted producers and their downstream identity handling remain untested.

Failure locus: data
