---
date: 2026-11-21
line: ranker
arm: is-the-c3-route-value-leakage-sibling-split-on-c3
status: legacy
result: C3 route value is not sibling leakage: no-sibling np C3 +.04 to +.10, pub +.01 to +.04 (intervals exclude 0); no-sibling rows supply 56% (np) and 60% (pub) of fam-m1's C3 gain; routes kept
topics: ranker-gbdt, shortcut-leakage, c3-absent-truth, generation
moved_from: ABLATIONS.md line 29302 at b2b89c7b
---
### 2026-11-21 · ranker: is the C3 route value leakage? · sibling split on C3 (lead, 2c5822af)

np/pub C3 queries, split by whether the family has a trained np/pub member in another seeding fold. That member is
seen by the seeding stage 1 when it scores this query: the leak path. A second split is by the same fold, the lead's
phrasing. For each group: the truth − rival route gap, and the RR the route drop costs, with − without, +2q best-of,
95% family interval. Script: `diag/c3_sibling.py`.

| C3 group | n | route gap | inc@600 | fam@600 | fam-m1@1500 |
|---|---|---|---|---|---|
| np, no sibling in another fold | 60 | 3.74 | +.044 [+.004, +.089] | +.080 [+.033, +.134] | +.102 [+.044, +.164] |
| np, sibling in another fold | 37 | 5.26 | +.013 [−.042, +.071] | +.062 [.000, +.128] | +.130 [+.051, +.211] |
| pub, no sibling | 430 | 2.22 | +.025 [+.012, +.038] | +.013 [+.001, +.024] | +.043 [+.026, +.060] |
| pub, sibling | 155 | 3.42 | +.042 [+.004, +.072] | +.033 [−.001, +.059] | +.078 [+.028, +.114] |

The same-fold split gives the same picture: pub same-fold sibling rows +.045/+.055/+.100 against +.026/+.011/+.043.

- **The C3 route value is not concentrated in sibling rows.** It is clearly positive without any sibling path: np
  +.04 to +.10, pub +.01 to +.04, every interval excluding 0.
  - Rows without a sibling supply 56% (np) and 60% (pub) of `fam-m1`'s C3 gain.
  - On np the no-sibling value is as large as the sibling value.
  - On pub, sibling rows gain about 1.7-2.5× more per query. The intervals overlap, and those rows' route gap is
    larger too: denser families sit in denser catalogue.
- Even if all of pub's sibling excess were leakage, it would bound the leak at about 40% of pub C3's gain.
- Under the lead's rule: the routes are honest and stay. The family-OOF regeneration is not priced.

