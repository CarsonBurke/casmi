---
date: 2026-11-28
line: ideate-order
arm: shelf-neighbour-multiplicity
status: completed
result: 'Local isomer-density suppression: W1 −.01152 [−.01656,−.00595], gross +.00206 on 89 actions; H1 −.02597 [−.04452,−.00974]. Reverse control W1 −.00200 and H1 +.00649.'
topics: np-chemistry, catalogue-prior, board-probes
---

## 2026-11-28: shelf-neighbour-multiplicity (ideate-order)

### Cycle 21 · Predictions before the read

Test whether enumerated, near-identical isomer neighbourhoods
give the native first slot more effective chances to win.
This concerns how same-formula scored draws are allocated
across structures. Global isomer count missed a prior NP
failure mechanism. Cycle 8 counted alternative physical
drawings of one metric key, which misses related identities.
Use signed W1 native OOF and exact H1 native rankings.

Among distinct top-two metric keys in the same formula at a
strictly positive score gap, take the first 25 unique ranked
keys. Count other same-formula keys with Morgan radius-2
Tanimoto ≥ .70 for each finalist. Both finalist keys are
excluded from the peer set. Use identical Morgan bit-bank
reads for the two finalists. Restrict to complete cached
features with a finite rank gap no larger than the median
eligible positive gap of the panel, computed without labels.
Swap if winner has at least two more neighbours than the
runner-up. Report the signed reverse rule as a biological
coherence control, where a dense runner-up is promoted.
Rank exactly as the base except for the first two positions.
Abstain if native second and third keys tie within metric tolerance.

Predict P=.65 that the W1 density-suppression oracle on
selected owners (truth known to occupy second) is below
+.01 class-weighted; P=.70 that its W1 net is ≤0; and
P=.60 that H1 does not give ≥+.005 net from the same frozen
rule. Kill if W1 upper 95% net is below +.01 or H1 net is
nonpositive. Report the synthetic class mix and both hidden
absence sensitivity endpoints separately. Read cache hit
rates so lack of archival coverage can be distinguished
from a negative score. Estimated 12–50 CPU-s and <1.5 GiB
anon, floor ~5 CPU-s for sorted key/score projections and
packed pair comparisons. CPUjob at priority 2; no fit or GPU.
[Global isomer count](2026-11-21_omni-full_anatomy-of-present-truth-failures-np-vs-enveda-2.md) ·
[Alternate drawing count](2026-11-28_ideate-order_metric-key-order-statistic.md)

### Result

The shared cache contained all 39,790 requested W1 and
3,631 H1 drawings. Exact strict same-formula pair support
was 1,657/1,713 W1 and 150/154 H1, including 829 and 75
within the low-gap subset. All three forecasts hit.

| Frozen top-two rule | Panel | Actions | Rescues / harms | Paired Δ [95%] | Gross positive |
| --- | --- | ---: | ---: | --- | ---: |
| Suppress denser winner | W1 class mix | 89 | 8 / 39 | −.01152 [−.01656,−.00595] | .00206 |
| Suppress denser winner | H1 | 21 | 0 / 8 | −.02597 [−.04452,−.00974] | .00000 |
| Promote denser runner-up | W1 class mix | 73 | 12 / 20 | −.00200 [−.00594,−.00038] | .00402 |
| Promote denser runner-up | H1 | 11 | 4 / 2 | +.00649 [−.00962,+.02215] | .01299 |

If genuinely PubChem-absent truth receives no transferable
gain, the W1 suppression gross is .00115–.00139 at hidden
weight .27–.20. Its net is −.01097 to −.01112. The reverse
control's corresponding gross is .00292–.00321.

Failure locus: objective and inputs

Near neighbours inside the score-selected top 25 reflect
the scorer's own chemistry preferences and the shortlist
policy. The proposed density count cannot separate genuine
family coherence from redundant candidate enumeration.
Pocket multiplicity does not provide evidence of wrongness
strong enough to suppress individual winners: most acted-on
truthful top-two cases would be harmed. The weaker reverse
harm in W1 and uncertain positive H1 point estimate give
no basis for a static density bonus. The test leaves open
a family-mass objective with independent evidence across
representatives. CPU 29938 used 21 wall seconds and .73 GB
anonymous memory. No fingerprint cache entries were built.
[Reproducer](../../data/tmp/ideate_order_20261128/shelf-neighbour.py) ·
[Outcome receipt](../../data/tmp/ideate_order_20261128/shelf-neighbour.json)
