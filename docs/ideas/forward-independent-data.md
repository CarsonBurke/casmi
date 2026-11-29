---
idea: forward-independent-data
title: Independent acquisitions can improve Forward's same-formula ranking
status: open
since: 2026-11-28
pitch: Add independent measured structures and acquisition conditions until Forward can distinguish same-formula rivals across diverse chemistry.
topics: forward-model, data-sources, training-recipe
---

# Independent acquisitions can improve Forward's same-formula ranking

## Claim

A conditional spectrum likelihood can learn structural differences that recur across independent specimens and real acquisition conditions. Add examples where same-formula rivals give different peak support under controlled collision energy and adducts, with distinct structures making up most of the extra coverage. Match the conditions under which the verifier must choose and preserve physically diagnostic minor peaks. With enough examples in the relevant regimes, the score can distinguish rivals up to the information limit of the measured acquisitions. A 2× or 4× expansion of matched independent measurements should move W1 same-formula MRR by at least .05 if those examples constrain parts of the likelihood the current corpus leaves weakly determined.

## Attempts

### 2026-11-28: Archive and copy-closure audit

The exact 1,181-bag stock anchor is .45740 [.43358,.48167]. Four exact-recipe 75%-data fits exist without that held score. Older comparisons change model or visits, and all eligible V4 positives already enter the stock fit. The known MassSpecGym inputs lack complete acquisition provenance and support at most +7.18% scans and +1.34% new owners before copy closure, while the older V2 residual adds at most +1.79% scans before repacking and further guards. Use stock 75%-versus-full held scoring to decide whether to seek materially larger, matched data.

Failure locus: comparison. Replication across stock corpus doses on the same W1 outcome is missing. The existing inventories independently rule out the named sources as a route to a 2× supply on their own. [Experiment](../experiments/2026-11-28_ideate-prior_forward-data-scaling.md)

### 2026-11-28: Matched stock 75% corpus read

At 12 complete passes, the four signed complements averaged .44149 on the 1,181 locked W1 bags, against full stock .45740. The paired gain was +.01590 [+.00317,+.02785]. Diminishing-return extrapolation gives +.03011 at 2× and +.05140 at 4×. Larger corpus here also means more optimizer updates, and no admissible 2× corpus has been demonstrated.

Failure locus: comparison. The fixed-pass result establishes local sensitivity to joint data and update dose. It cannot separate the effects of independent samples, source mix and additional updates. [Completed paired experiment](../experiments/2026-11-28_ideate-prior_forward-stock-75.md)
