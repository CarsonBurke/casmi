---
date: 2026-11-28
line: ideate-order
arm: shared-loss-specificity
status: completed
result: "W1 175 exact same-formula pairs with two positive carriers: mean loss-aligned observed weight .06235 vs .00080 offset and .16594 raw m/z. Loss-aligned support swaps 0. Unmasked control −.00025 [−.00057,0]. Covered rank-two oracle +.00516."
topics: forward-model, formula-adduct, instrument-shift, eval-protocol
---

## 2026-11-28: shared-loss-specificity (ideate-order)

### Cycle 3 · Predictions before the read

Cycle 2 found a 12.36% W1 class-mix cohort with two positive carriers.
Test the proposed mechanism rather than acquiring more metadata. Use
the first two scans with different admitted positive carriers in
archived order. Require both exact native top-two drawings, the same
formula, and a separate precursor m/z for the two scans. Match archived
observed peak loss coordinates, over 5 Da below the precursor, at
15 mDa. Exclude overt isotope flags. Placebo shifts one loss axis by
±.37 Da. An m/z match is an additional control for shared raw peaks.
All candidates, scan positions and rule thresholds are fixed before
looking at labels. Use a single same-formula top-two swap if the
runner-up has >.03 more exclusive support on matched peaks in both
scans, measured as total sqrt intensity weight. Compare the same
threshold using all peaks in the same scans. Ordinary solvent losses
can survive the physical alignment and still tell us little about
structure.

Predict with 70% probability that mean shared observed weight is
at least 1.5× the offset control. Predict separately with 70%
probability that the class-weighted swap gain on native W1 is
nonpositive. Kill the archived loss-aligned support rule as a board
lever if its net delta is nonpositive or its carrier coverage oracle
gives <+.010 even before harms. If the upper limit is coverage,
record any actual discrimination separately. CPU 2–15 s, .5 GiB
anon, floor roughly 1 CPU-s to check the archived peak digests and
gather two scans per eligible owner. Zero fits and GPU.

### Result

Both 70% predictions hit. The 5 Da precursor difference retains 190
of the 195 strict carrier-diverse owners. The same-formula top-two
peak test binds 175 pairs. Mean shared observed weight is .06235
in exact loss coordinates versus .00080 under the shifted control
and .16594 in ordinary m/z coordinates. Equal neutral losses exist
well above the local random-match control. Raw m/z overlap is still
larger and can come from the same product ion. Both readouts can
contain recurring solvent and generic cleavage peaks.

The .03 two-scan alignment rule abstains everywhere. The same
scans using all peaks fire four times, with zero rescues and one
demotion (−.00025 [−.00057,0] on the W1 class mix). An oracle on
the 13 covered rank-two truths gives +.00516 at perfection, or
+.00462–.00476 with zero hidden-absence transfer. The
interval [0,0] for the abstention describes only this frozen rule.
It does not bound a policy with other intensity or emission features.

Failure locus: inputs

A shared loss is visible. The archived grammar seldom assigns it
exclusively to the runner-up on both scans, and the narrow coverage
cannot meet +.01. W1 domains and CE were left as observed and
may differ across carriers. A stronger causal study would require
candidate emission trajectories and common matched backgrounds.
MLQ 29841 used .56 CPU-s and .24 GiB peak scoped anon.
[Reproducer](../../data/tmp/ideate_order_20261128/shared-loss.py) ·
[Digest-bound result](../../data/tmp/ideate_order_20261128/shared-loss.json)
