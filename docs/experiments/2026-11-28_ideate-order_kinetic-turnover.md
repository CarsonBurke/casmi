---
date: 2026-11-28
line: ideate-order
arm: kinetic-turnover
status: completed
result: "W1 matched kinetic turnover direction AUROC .615 vs .483 rotation on 405 covered same-formula native top-two pairs. Fixed swaps −.00174 [−.00256,−.00056], 0 rescues/7 harms; rank-two oracle +.00430. All three forecasts hit."
topics: forward-model, instrument-shift, eval-protocol
---

## 2026-11-28: kinetic-turnover (ideate-order)

### Cycle 12 · Predictions before the read

Measured ordinal activation transferred from W1 to NP500 on matched
CE endpoints. Test if the old reader predicts which shared fragment
grows and which shrinks as CE rises. On the same native W1 top-two
same-formula pairs, use the prespecified lowest and highest observed
CE scans from cycle 11. Keep mutual nearest distinct centroid pairs
within 15 mDa, at least 1% of each scan's base peak and 5 Da below
its precursor, with finite density for both drawings on both scans.
Require four shared products. Compute each product's observed
log-intensity change high minus low, and candidate's gate-free log
density change. Compare rank correlation of changes. Unknown absolute
intensity scale adds one constant and therefore cancels. The fixed
right-minus-left margin is the difference in these correlations.
Compare the same quantity under a one-position rotation of observed
changes by matched mass order. This preserves the peak set and
changes the assignment of observed turnover to a product.

Use a top-two swap when the measured correlation margin exceeds +.20.
No score-gap tuning. Print count and perfect rank-two oracle.
Predict P=.60 that measured turnover margin gives AUROC ≥.55 on
pairs containing truth. Predict P=.70 that the gross W1 reversal
effect is below +.01, and P=.65 that the fixed net W1 effect is
nonpositive. Kill the archived overlay on nonpositive net or gross
support below +.01. Zero false-change cost cannot save a too-small
oracle. Expected 2–20 CPU-s, <1 GiB anon. Analytic floor one archive
signature pass and two partner scan projections. No fits or GPU.
[Ordinal endpoint tape](2026-11-28_ideate-order_ordinal-activation.md)

### Result

All three forecasts hit. 660 same-formula native top-two owners
have the prespecified CE pair. 405 support both predicted
trajectories and ≥4 matched products, median eight. The measured
turnover margin gives .615 AUROC for first-versus-second truth,
compared with .483 under rotated observed turnover. This contrast
recovers candidate-specific information from the correct assignment
of observed abundance changes to product masses. It is distinct
from the near-chance exclusive occupancy result.

The largest positive measured directions do not identify correct
runner-up keys. The fixed .20 veto swaps 14 queries, rescues zero
and demotes seven, Δ −.00174 [−.00256,−.00056]. The rotated
policy swaps 24, rescues zero and demotes 11, Δ −.00276
[−.00498,−.00070]. The shift is a weaker control than an acquired
wrong spectrum. The cohort includes just 17 rank-two truths.
Perfect ordering here adds +.00430.

Failure locus: inputs

Measured CE trajectory carries archive signal, but the native
top-two correction has too little recoverable exposure. The frozen
density model does not correctly prioritize its confident contradictions.
The physical hypothesis survives only as a broader candidate-conditioned
response or wider shelf assay. MLQ 29886 used the signed Forward-v2
arrays with no inference or training.
[Reproducer](../../data/tmp/ideate_order_20261128/kinetic-turnover.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/kinetic-turnover.json)
