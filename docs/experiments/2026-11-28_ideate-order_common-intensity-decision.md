---
date: 2026-11-28
line: ideate-order
arm: common-intensity-decision
status: completed
result: "Shared-support intensity shape AUROC W1 .596 measured vs .563 uniform/.554 rotated, H1 .524 vs .576/.622. Fixed native swaps W1 −.03576 [−.04616,−.02695], H1 −.03571 [−.06536,−.00649]. Both proxy predictions hit; no transfer."
topics: eval-protocol, forward-model, neural-ranker
---

## 2026-11-28: common-intensity-decision (ideate-order)

### Cycle 5 · Predictions before the read

On the exact v7-fix top two, separate emission shape at shared
observed peaks from peak occupancy and total mass assigned to
them. For each scan retain the same finite-support observed peaks
for both drawings. Normalize each candidate's gate-free log density
over those positions. Score the runner-up-minus-winner difference
with the recorded peak weights, normalize weights on the shared
peaks, then average scan differences in proportion to shared weight.
Require at least three common peaks and .25 shared weight on a scan.
Swap same-formula top two if the bag margin exceeds .05 nats.
Compare on the same pairs with uniform weights and a one-position
rotation of shared observed weights. These controls preserve support.
The archive lacks a physical wrong-acquisition counterpart for most
pairs. Keep all rank-one harms and unsupported owners.

This addresses an actual prior result. The equal-support record used
positive and negative physical assays on a different nominated pair,
and readout ablation identified relative density and weights as the
old head's strong inputs. Here test what the shape can add to native
ordering, including contenders where the old head already helped.

Predict 65% probability that the probability-of-superiority AUROC of
the measured-weight margin exceeds .55 on W1 rank-one/rank-two truths.
Predict 80% probability that the fixed native swap yields less than
+.01 on the W1 class mix, as the incumbent already reads peak weights.
Kill the frozen shape overlay if it loses or its measured shape cannot
beat both controls. CPU 3–20 s and under 1 GiB anon, floor one verified
archive scan and two exact candidate density gathers per owner.
[Equal-support precursor](2026-11-26_frag-physics_equal-support.md) ·
[Readout ablation](2026-11-26_frag-physics_w1-readout-ablation.md)

### Result

Both registered forecasts hit. The assay has shape on 1,564/1,713
W1 and 145/154 H1 native pairs. On W1 pairs containing truth
(858 truth-first and 114 truth-second), measured shared-weight
shape AUROC is .596 versus .563 uniform and .554 rotated. On the
analogous H1 pairs (62/18), shape is .524 against .576/.622.
A scalar discrimination benefit of measured intensity appears in
W1, where the incumbent already reads relative density.

At the frozen .05 trigger the W1 intervention swaps 323 pairs,
rescues 25 rank-two truths and demotes 142 correct winners.
Δ −.03576 [−.04616,−.02695] in the W1 class mix. H1 swaps 44,
rescues seven and demotes 18, Δ −.03571 [−.06536,−.00649].
Uniform and rotated W1 interventions are worse (−.05716 and
−.06683). Neither reproduces an actual wrong acquisition. H1's
controls do at least as well as the actual intensity weights.

Failure locus: inputs

Removing occupancy and absolute density isolates W1 shape signal
but cannot displace the incumbent on these finalists. The lack of H1
specificity argues against transferring a threshold from W1. A
more complete emission score could retain absolute and absent
evidence and still use shape where independently informative.
CPU 29849 measured 1.01 CPU-s and .31 GiB peak anon.
[Reproducer](../../data/tmp/ideate_order_20261128/common-intensity.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/common-intensity.json)
