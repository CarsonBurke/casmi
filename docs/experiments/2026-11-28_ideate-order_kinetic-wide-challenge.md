---
date: 2026-11-28
line: ideate-order
arm: kinetic-wide-challenge
status: completed
result: "W1 top-ten kinetic comparison covers 3,576 challengers on 411 owners and 33 truths. Perfect rescue +.01348; fixed policy −.00862 [−.01160,−.00564], one rescue/36 harms, gross .00040 [0,.00095]. Top-two margins reproduce exactly."
topics: forward-model, decision-layer-2q, eval-protocol
---

## 2026-11-28: kinetic-wide-challenge (ideate-order)

### Cycle 13 · Predictions before the read

Expand candidate comparison from the top two to the exact top ten
native metric keys. Keep the same measured endpoints, winner,
shared-peak matches, turnover margin and +.20 threshold. Allow
only alternatives in the native winner's formula. Promote the
challenger with the greatest qualifying margin and preserve the
other keys' order. Break ties by native rank. Compare the
support-preserving rotation control at the same width. Report
paired RR including truths demoted below the cap. Count a
perfectly selected promotion only when the truth is actually
covered in the top ten. It is a zero-harm oracle.

Predict P=.70 that the broadened kinetic oracle exceeds +.01 W1
class-mix, P=.75 that realized gross rescue stays below +.01,
and P=.70 that the fixed rule loses. Extending the horizon may
reach more truths and increase the number of false positive
hypotheses. Kill the widest frozen challenger if the W1 net
effect is negative or its gross cannot clear +.01. This is a
new query-level decision, not an acquired wrong-spectrum
control. 4–30 CPU-s, <1.5 GiB anon, floor 2 CPU-s for fixed
rank extraction and masked endpoint gathers. No fit or GPU.

### Result

All three forecasts hit. Widening to ten covers 3,576 accurately
bound challenger comparisons on 411 W1 owners. The 405 shared
top-two margins match the earlier result bit for bit. Thirty-three
truths are covered as a challenger, up from 17. Promoting them all
without errors would give +.01348 W1 class mix.

The measured arm makes 57 promotions, one rescue and 36 harms,
Δ −.00862 [−.01160,−.00564]. Gross +.00040 [0,.00095]. Rotation
makes 104 promotions with one rescue and 62 harms, Δ −.01454
[−.01852,−.00587]. The real response rejects more wrong moves than
the rotation. It does not identify good promotions at a useful rate.
The widening increases harm by more than it increases rescue.

Failure locus: inputs

This defeats both the top-two and top-ten forms of the fixed
relative turnover overlay. At the observed support, even an
oracle needs to convert 74% of available rank-one regret to
net +.01 before charges. Joint physical evidence would have to
change candidate specificity or availability, and already
observed activation order alone does neither. CPU 29892 used
the archived density gathers and scoped less than 1 GiB anon.
[Reproducer](../../data/tmp/ideate_order_20261128/kinetic-wide.py) ·
[Digest receipt](../../data/tmp/ideate_order_20261128/kinetic-wide.json)
