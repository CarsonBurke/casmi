---
date: 2026-12-11
line: discovery
arm: release-weights
status: completed
result: "The 59734098 Arm1 refit changed zero correct heads on repaired H1 and NP500. Even oracle mixtures of S2, q and physics cannot fix 40/63 and 35/71 true-formula member misses."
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

### 2026-12-11 · 38149 and the next diagnostic

38149 reproduced the repaired owner-local endpoints (below). In 92 H1
and 223 NP500 disagreements, the joint decision selected the q leader
only 15 and 105 times, respectively. A coefficient per standardized unit
was a poor predictor of which side the full ranker takes. Check how much
the S2 anchor already gets right on these disputes. Also examine **all**
owners offering a true member with a same-formula member rival. Earlier work
tested scaling physics. No matching record for the three-way test turned
up in the search for q gate, S2 and convex hull. With hindsight can the
truth win (i) anywhere in the gate's full range, or (ii) with any nonnegative
mixture of the anchored S2 score, inverse and physics, separately per owner?
The second test is more generous than this gate. Keep neutral scores for
unobserved evidence exactly as used by the reader. Count dominant rivals
separately. A q-only, physics-only or anchored-S2-only win must always be
attainable in (ii). I expect less than 20% of misses attainable in (i)
and over one third of misses still impossible in (ii) for each panel.
Use just the dual archive design on this follow-up, same CPU admission
with expected 6–16 CPU-s and 2.3 GiB peak RSS, minimum 4 CPU-s and .6 GiB
anonymous for loading, cached key resolution and one design. The original
read used 19.55 CPU-s, 2.82 GiB RSS and 1.40 GiB sampled peak anonymous.

### 2026-12-11 · Released weights and their response

**The refit mostly turned down one existing signal.** The deployed
[reader](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py#L2098)
scores listed members within formula. The terms with nonzero response on
these archives were standardized S2, a bonus on its leader, the gated
conditional sequence score q from the C2 writer and standardized physics.
The last is itself a blend of E2E, E2E-v2, two TreeCross variants and a
Forward family. Removing v5 changes the family's observed value. It
leaves weights .325 and .35 on v6b and v4.5 before normalization over
available predictions. S2 already summarizes other spectrum and catalogue
evidence. None of these comparisons assumes independent measurements.

| Fitted response | Parent d1679ad5 | Dual c3a46ab5 |
| --- | ---: | ---: |
| S2 anchor | 1 | 1 |
| S2 lead bonus per standardized gap | .472381 | .471987 |
| q gate endpoints before input restrictions | .725837 to 2.380098 | .725656 to 2.380010 |
| q gate bias | .031433 | .031339 |
| Gate on median PMI, max PMI | .268654, .346447 | .268399, .346983 |
| Gate on S2–q agreement, max q | .348288, .170861 | .348146, .170686 |
| Member physics | .517623 | .507417 |
| Listed hypothesis physics | .032551 | .031478 |
| Hypothesis F0 gap and rank extras | .030917, −.168424 | .030886, −.168580 |

Both give q all the direct C2 term. PMI enters the gate only. The
[gate inputs](../../data/kaggle/casmi-v13-v8contract/src/casmi/v8_unify/decision.py#L503)
describe the S2 top 20 and contain no physics term. The largest gate
logit change over their full clipped box is .003409. The sigmoid's
derivative is at most .25. Accounting also for endpoint movement bounds
the q multiplier change by .001592 for any shared input. The archived
W5 feature has zero response. The gate's median multiplier on the
below paired owners is 1.655 H1 and 1.968 NP500, versus .507 for physics.
These slopes alone predict the decisions poorly.

#### Cross the evidence and parameters

Job 38149 loaded each JSON into each menu's own deployed reader. It matched
all four repaired, owner-aligned endpoints of the previous record to six
places. These are canonical, issued MRR@25 on separate exposed archives.

| Reader menu | Arm1 fit | H1, 154 | NP500, 500 |
| --- | --- | ---: | ---: |
| v5, v6b, v4.5 | Original | .554422 | .834846 |
| v5, v6b, v4.5 | Refit | .554434 | .835696 |
| v6b, v4.5 | Original | .554720 | .835294 |
| v6b, v4.5 | Refit, 59734098 | .554566 | .835312 |

Removing v5 at the original weights changed 1 and 6 heads. Refitting
at dual inputs changed 0 and 1, with no rescue or loss of a correct head.
It worsened one H1 reciprocal rank (−.000155 panel mean) and improved
one NP500 rank (+.000018). The order of the two interventions matters.
With refitted weights, removing v5 *decreased* NP500 by .000384.
The small positive diagonal difference is weak evidence for transfer.

For the original leading member and strongest same-formula rival, compare
the change in their utility difference. Input means remove v5 with the
original fit. Refit means change coefficients on those dual inputs.

| Paired owners | Median absolute input / refit | RMS input / refit / net | Refit RMS from physics / S2 lead / q |
| --- | ---: | ---: | ---: |
| H1, 147 | .02395 / .00942 | .06150 / .01605 / .05968 | .01576 / .00051 / .00015 |
| NP500, 474 | .02398 / .00770 | .07502 / .01371 / .07697 | .01347 / .00065 / .00020 |

The median ratios .393 and .321 exceeded the predicted .25. The signed
mean product of input and refit movements was −.000240 on H1 and +.000054
on NP500. Compensation reduced RMS by 3.0% on H1 and increased it by 2.6%
on NP500. No consistent cancellation appeared.

#### Disagreement and the anchor

Restrict the choice after full-list normalization to true-formula members
with both q and physics observed. The answer and a rival must qualify.
Among 127 H1 and 437 NP500 such queries there were 2 and 0 ties. The
two signals agreed on 33 and 214 strict winners, correct on 25 and 192.
Among the rest, the decision usually matched the S2 leader.

| Disagreements | q correct | Physics correct | S2 correct | Arm1 correct | Same winner as S2 | S2 errors fixed / introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1, 92 | 8 | 49 | 48 | 43 | 80 | 0 / 5 |
| NP500, 223 | 98 | 47 | 155 | 166 | 201 | 13 / 2 |

On H1 the ranker selected the q leader 15 times, the physics leader
52 times and a third candidate 25 times. NP500 gave 105, 57 and 61.
The predicted q majority failed on both. Neutralizing only S2–q
agreement in the gate changed 3 and 2 choices (45 and 165 correct).
This comparison concerns a chosen subset, and does not price removing
S2 or q in a live pipeline.

#### What remains impossible even with hindsight

Job 38153 kept **every member rival of the true formula**, including
neutral imputed evidence. Count all queries with such a rival and a
correct member. This removes source and formula selection from the
question and differs from the earlier 60/69 final-error partition.

| True-formula comparisons | Current losses | Recoverable by q gate | Recoverable by any one term alone | More by mixing | One rival stronger in all three | Blocked by several rivals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1, 139 | 63 | 5 | 19 | 4 | 38 | 2 |
| NP500, 461 | 71 | 2 | 23 | 13 | 24 | 11 |

The q-gate column is a separate test. The last four columns partition
the losses. First allow each query an independent q coefficient anywhere
in the full clipped-context envelope. Then allow any nonnegative mix
of S2 with its fitted lead bonus, q and physics. For each query maximize
the smallest truth-minus-rival margin over weights summing to one. The
two gate endpoints span the first test. For the second, every nonzero
nonnegative vector has an equivalent normalized vector. Each win was
checked directly. For each impossibility a rival or a convex average
of rivals beats the truth in **every** component by more than 1e−8.
No boundary cases remained.

Thus 40/63 and 35/71 misses survive even oracle mixing. This isolates
a limit of three fixed scalar summaries. A direction worth testing is
whether the individual engines or candidate-specific fragments distinguish
the truth before pooling. These counts say nothing about the hidden
set ceiling, or about rescoring missing candidates.

#### Reproduction

The [single-pass audit](../../scripts/discovery/release_weights.py) reuses the
dual design for both analyses. [Frozen bindings](../../scripts/discovery/v13_ko_rank_inputs.py)
include the two readers, slot fill and cached canonical keys. Corrected
input hashes begin e84dc6f0 and 92f3430d. Both decompositions checked all
listed rows against the package at absolute tolerance 2e−12. 38153 used
10.80 CPU-s, 2.71 GiB peak RSS and 1.35 GiB sampled anonymous. 38152 and
38155 passed the [fixtures](../../tests/test_discovery_release_weights.py),
four in the final set, peak anonymous .47 GiB. No per-owner output retained.

```sh
scripts/host/cpujob --threads 2 --mem 5G --time-limit 64s --name release-weights -- env CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.release_weights
scripts/host/cpujob --threads 1 --mem 2G --time-limit 18s --name release-weight-geometry-test -- env CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_discovery_release_weights.py
```

### 2026-12-11 · Integrated reproduction

38157 verified the single-pass script against the two separate reads.
All four endpoints and both sets of feasibility counts reproduced,
including the shared-coefficient check on every eligible formula.
It used 19.76 CPU-s, 2.78 GiB peak RSS and 1.44 GiB sampled anonymous.
