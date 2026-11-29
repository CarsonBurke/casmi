---
date: 2026-11-28
line: ideate-system
arm: consensus-challenger
status: completed
result: 'Fixed two-reader top-five promotion loses W1 C1/C2 weighted −.01596 [−.02343,−.00807] and H1 −.03139 [−.05269,−.01183], despite NP500 K64 right +.01000 [.00168,.01874] and perm −.00200 [−.00502,.00000]. W1 gross .00574, harm .02170. Kill this policy on incumbent-like archives.'
topics: decision-layer-2q, ranker-gbdt, eval-protocol
---

## 2026-11-28 · Prediction before reading

Freeze the legacy top-five set on signed archived W1 and H1. Compare an adjacent-place control and one conservative challenger rule. Among the top five distinct metric keys for each query, require the two archived secondary readers to have a strict winner and to choose the same key. If it differs from a unique legacy winner, move it to first and preserve all other rows' order. Leave the list unchanged at boundary ties or incomplete score support. Use W1 archived e-m1 2q, Kin2 and E2E v10.2. Use H1 archived Stage-2, Omni and E2E v10.2. W1 uses the donor-disjoint owner roster; both archives are ranking proxies for v7-fix with no final writer. On H1 the two-reader rule prices whether a strong E2E standalone read adds information on top of the archived incumbent. The x-axis is the same fixed base top-five geometry, never a truth-formula filter.

Check exact key matching and score ties. A local truth promotion helps while every previously earlier truth loses one rank. Print the changes as gross rescue and gross harm. Compare with the strict rank-two reader agreement rule, holding the unique base winner and contender policy fixed. NP500 right and matched permutation give a secondary sanity check on a different combiner (M1 as base, Kin2 and E2E as readers) and must remain a separate estimand. Do not claim branch independence: Kin2 and Omni overlap with base training/stack evidence, while E2E uses parts of the same archives. Test a fixed rule without tuning geometry or margins.

Predict the full-top-five rule passes +.01 on W1 C1/C2 and nonnegative H1 with probability .25. Expect total promotion incidence ≤.35 in W1 with probability .75, and a positive W1 gross term larger than .003 with probability .80. Predict a NP500 permuted score increase under .005 with probability .70. Kill this additive comparison for +.01 if the family-bootstrap upper endpoint is below +.01 in W1 C1/C2. Kill its transfer claim on a negative independent-panel result or clear promotion-driven perm increase. When the W1 interval and H1 disagree, record the policy as population dependent. No gate here authorizes release.

Estimate 3–25 CPU-s, floor 1 CPU-s for joins, grouping and bootstrap, peak RSS .4–.8 GiB. One worker. No fits/GPU. H2 stays sealed.

## 2026-11-28 · Issued-list simulation

| Frozen proxy and contender set | Baseline | Delta [95% family interval] | Gross rescue | Gross harm | Moves |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 disjoint C1/C2 class contribution, top five | .46922 | −.01596 [−.02343,−.00807] | .00574 | .02170 | .08621 |
| W1 disjoint C1/C2 class contribution, top two | .46922 | −.02126 [−.03109,−.01198] | .00611 | .02737 | .11604 |
| W1 disjoint all 1,713, top five | .58520 | −.01975 [−.02610,−.01362] | .00823 | .02798 | .15412 |
| H1 154 K128, top five | .50158 | −.03139 [−.05269,−.01183] | .00649 | .03788 | .16883 |
| NP500 right K64/M1, top five | .59870 | +.01000 [.00168,.01874] | .01433 | .00433 | .06800 |
| NP500 perm K64/M1, top five | .09466 | −.00200 [−.00502,.00000] | .00000 | .00200 | .13800 |

Expected-ties metric-key MRR@25, using 5,000 family draws per panel. W1 weighted rows contribute only .61 of board mass and count all C1/C2 owners in each denominator. Candidate geometry is fixed to the archival read, with no writer or test outcomes used to promote. The first attempt omitted the H1 roster's different schema and did not yield a receipt. The corrected projection retained the same rule and used 1.16 CPU-s and .568 GiB RSS. [Reproducer](../../data/tmp/ideate_system_20261128/consensus.py) · [Signed input hashes and outcomes](../../data/tmp/ideate_system_20261128/consensus.json)

Only the joint positive-W1/H1 prediction failed. W1 agreement promotes often enough to cause damage, though less than .35 of the time. Gross rescue exceeds .003, but even the point gross term with zero losses is below .01. NP500 permutation falls slightly. The three indicator predictions and the joint gate score mean Brier .064 on these four correlated events. This is the first calibrated cycle and does not establish calibration. Forecasting the hard gate separately from the harm and activity was appropriate. The clear W1 and H1 harm supports <.05 probability of +.01 for this exact recipe after the read. The NP500 M1 win demonstrates a weaker parent can gain from the intervention and would have been misleading as a selection panel.

Failure locus: inputs. Agreement between whole-list readers that share evidence with the incumbent does not supply decisive new evidence among its finalists. The result leaves candidate-specific physical exclusions or a separately sourced observation open.
