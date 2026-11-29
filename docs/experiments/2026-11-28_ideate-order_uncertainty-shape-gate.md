---
date: 2026-11-28
line: ideate-order
arm: uncertainty-shape-gate
status: completed
result: "Lowest-quartile native gap + measured/control shape gate W1 +.00028 [−.00075,+.00061], gross +.00078 [.00019,.00112], H1 +.00325 [0,.00993]. Measured-only low-gap W1 +.00120 [−.00191,.00459], H1 +.00649 [−.00962,.02258]. Frozen W1 +.01 gate fails."
topics: eval-protocol, decision-layer-2q, forward-model
---

## 2026-11-28: uncertainty-shape-gate (ideate-order)

### Cycle 6 · Predictions before the read

The measured intensity shape has directional signal on W1 and loses
as a global native substitute. Test whether it is incremental at the
decision boundary. Restrict the native top-two score gap to its lowest
quartile among shape-eligible same-formula pairs. The quartile is
computed from candidate scores only, separately in each panel.
Require the runner-up's measured shape margin >.05 nats and its
excess over both the rotated and uniform controls >.05. Use all
owners as denominator, and also report the same low-gap gate with
the measured margin alone. The shape controls audit the magnitude of
the measured evidence. They are not fresh acquisitions. W1 folds can
give different margin scales, so challenge gates based on raw logits
remain historical policy tests.

Predict 70% probability of a nonpositive W1 joint-gate delta, and
80% probability of <+.01 W1 gross gain before harms. If the point
gross plus its family interval cannot sustain +.01, no amount of
tuning this subset's deployment precision can make the frozen rule
a +.01 lever. H1 must not materially regress for transfer. Compute
under 5 CPU-s and .5 GiB RSS, floor ~.25 CPU-s for two score joins
and the paired family reduction. No fit or GPU work.

### Result

The nonpositive W1 point prediction misses, though the interval
includes zero. The gross prediction hits. Both observed controls show
why abstention matters. Low-gap W1 has 64 truth seconds among 391
shape-eligible owners for a +.01810 all-owner oracle. Measured-only
gating rescues 14 and demotes 17 on 104 moves, giving +.00120
[−.00191,+.00459]. W1 gains in high-weight classes can coexist with
more raw demotions. Gross is +.00548 [.00296,.00928]. The joint evidence
gate makes 22 moves, three rescues and two harms. Its W1 gain is
+.00028 [−.00075,+.00061] and gross +.00078 [.00019,.00112].
All intervals are paired family bootstrap.

H1 low-gap coverage is 37 pairs with seven rank-two truths, +.02273
local-panel oracle. Measured-only gains +.00649 [−.00962,+.02258]
(14 moves, five rescues, three harms). The joint trigger does one
correct swap, +.00325 [0,+.00993] at panel scale. This neither
confirms nor rules out transfer of small effects. The gross W1
limit still fails the registered +.01 resource gate.

Failure locus: inputs

Combining low incumbent confidence with normalized shape makes
a broad harmful rule selective enough to avoid much of the harm.
The added controls also remove most of the measurable benefit.
The +.01 target requires extra evidence or wider intervention
coverage. The oracle is limited to existing rank-two candidates.
[Reproducer](../../data/tmp/ideate_order_20261128/shape-gate.py) ·
[Receipt](../../data/tmp/ideate_order_20261128/shape-gate.json)
