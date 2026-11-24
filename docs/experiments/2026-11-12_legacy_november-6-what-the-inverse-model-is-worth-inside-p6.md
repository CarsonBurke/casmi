---
date: 2026-11-12
line: legacy
arm: november-6-what-the-inverse-model-is-worth-inside-p6
status: legacy
result: dropping cross-head xe/joint costs P6 -.0086 [-.0155,-.0021] headline; dropping all inverse features -.0207 [-.0321,-.0100] (mostly np/C2 -.052); retiring the cross head ~ -.009
topics: inverse, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7006 at b2b89c7b
---
### November 6: what the inverse model is worth inside P6 (feature-group drops, completed)

P6 at smooth .03 on A3's shortlist. Paired against P6 base (`poe_v2`), using `/tmp/pair.py` on the saved OOF RR.
The shortlist itself is still the inverse-built stage 1, so these are stage-2 contributions only.

| drop | Δ headline [90% CI] | Δ LB mix [90% CI] | largest cells |
|---|---|---|---|
| `xe_*`, `joint_*` (cross head) | −.0086 [−.0155, −.0021] | −.0082 [−.0156, −.0014] | np/C1 −.015, np/C3 −.013, np/C2 −.012 |
| `inv_*`, `xe_*`, `joint_*` | −.0207 [−.0321, −.0100] | −.0221 [−.0360, −.0095] | np/C2 −.052, pub/C2 −.031 |

- Retiring the cross head (the 15.5 min Kaggle inverse stage) costs about .009 at stage 2 under either mix.
  That is not free, but it is the size of a compute-for-accuracy trade worth pricing against the time budget.
- The embedding score carries the other .012, mostly on C2.

