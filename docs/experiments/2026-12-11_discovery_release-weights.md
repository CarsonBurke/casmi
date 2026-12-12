---
date: 2026-12-11
line: discovery
arm: release-weights
status: running
result: unknown
topics: decision-layer-2q, forward-model, eval-protocol
code: scripts/discovery/release_weights.py
---

## 2026-12-11: release-weights (discovery)

The [recovered fit](2026-12-11_kaggle_v13-ko-refit.md) showed a member physics weight
of .51762 → .50742 with unchanged Arm2 and physics reducer. [Rank constraints and
archive repairs](2026-12-11_discovery_v13-ko-rank.md) measured the diagonal of the
comparison. [Arm2](2026-12-11_discovery_v13-weights.md) has its own audit. Here
the question is whether **relearning Arm1** after removing Forward-v5 changes
the action of the deployed reader, separately from changing its observations.

Read the two frozen Arm1 payloads pinned in the verified replay. Inspect the
actual fitted gate and response. Cross the two sets of weights with the two
engine menus, including 59734098's two-Forward specialization. Keep scoring,
offers, slot fill and tie policy exact. On corrected D1 H1 and NP500 separately
use owner-local coverage alignment. Compare canonical head and RR25 changes
and attribute within-formula utility movements to inputs versus learned
weights on a common pair per eligible owner. Select the parent member leader
and its strongest member challenger of the same formula, without truth.
Measure the direction and size of refit responses at fixed dual inputs, their
cancellation against changed inputs and, where relevant, across terms.
No fit, additional panel, hidden labels, H2, reserve, deployment or submission.

I expect the refit to change fewer leaders than the input change and on
each panel the median absolute refit margin change to be under one quarter
of the median absolute input effect. I expect partial compensation
(negative dot product) but less than 25% reduction of input-effect RMS.
The release selected on these archives has no independent transfer test here.

CPU only. JSON comparison and fixtures under 5 CPU-s / 1 GiB peak, minimum
.05 CPU-s / .02 GiB for JSON alone. Replay via cpujob, 2 CPUs, 5 GiB cap,
time limit 64s, expected 15–37 CPU-s / 2.6 GiB peak RSS given 38010 and 38030.
Minimum roughly 8 CPU-s / .7 GiB anonymous for compulsory joins, cached
key lookup and both score paths with crossed coefficients. Process panels
serially, no archived-row output. Total budget .07 CPU-h including a corrective read.

### 2026-12-11 · Follow-up specified from the two JSON payloads before panel reads

The inverse score q has the whole C2 term. A gate shared by the query reads
only S2, q and PMI. At all 16 corners of its clipped input box, the dual q
coefficient spans .79076–2.33650, while physics gets .50742. The extrema
apply throughout since the gate is monotone. How often does this preference
matter? For each eligible owner compare the strict q and physics leaders
on jointly observed members of the correct formula, requiring a true offer
and at least one rival. Keep the original utility normalization on the full
list. Report both truth wins and losses when the leaders disagree, where
the actual learned utility sides, and whether the S2–q agreement feature
changes that outcome when neutralized at fixed evidence. Expect the
decision to favor q more than half the time and neutralization to move
fewer than 10% of disputed choices. This conditional diagnostic isolates
the preference, with no extrapolation to missing offers or rows.
