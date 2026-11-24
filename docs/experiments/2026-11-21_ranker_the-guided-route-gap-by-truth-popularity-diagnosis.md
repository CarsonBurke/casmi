---
date: 2026-11-21
line: ranker
arm: the-guided-route-gap-by-truth-popularity-diagnosis
status: legacy
result: routes in C2 act as a popularity feature (gap ×4 least to most popular; ranking value ~0 in pub C2 bin 0); in C3 they are the signal (drop np C3 -.115, pub C3 -.070 at m1 1500); addroutes arm registered
topics: ranker-gbdt, popularity, generation, shortcut-leakage
moved_from: ABLATIONS.md line 29342 at b2b89c7b
---
### 2026-11-21 · ranker: the guided-route gap by truth popularity · diagnosis (lead, db919ca2)

Question: does dev's truth-minus-rival route gap hold among the least popular truths, which the board
over-represents? Or does it live only in popular truths, making the routes a dev-population feature?
- Script: `diag/route_popularity.py`. Data: np and pub only, no e180 look.
- Bins: `popularity_bin` of the truth's prior_score, edges 0 / 1.5 / 4.5 / 8, as in the training weights' C2 cells.
- Value read: per-query RR (+2q, best-of) with the routes dropped (`*-noguide`: guided_routes, n_routes,
  guided_sim) minus with them, at three fits:
  - `inc-noguide`@600 against the 8-seed `inc` mean;
  - `fam-noguide` against `fam`, both @600;
  - `m1-noguide` against `fam-m1`, both @1500.
- SD is the 600-round single-seed delta SD per bin, from the 8 inc seeds. The 1,500-round SD is unmeasured and
  plainly larger: C1 moves ±.03–.05 there.

Popularity is confounded with class:
- C3 truths are all in bin 0 (prior_score 0, absent from PubChem).
- np C2 is 108 of 113 in bin 3.
- So pub C2 is the only clean contrast.

| pub C2 bin | n | board weight share | routes gap | n_routes gap | drop @600 inc | drop @600 fam | drop @1500 m1 | SD |
|---|---|---|---|---|---|---|---|---|
| 0 | 140 | .62 | .73 | 1.1 | +.003 | +.004 | +.001 | .003 |
| 1 | 201 | .30 | 1.28 | 2.9 | +.002 | +.002 | −.017 | .003 |
| 2 | 114 | .06 | 2.23 | 4.0 | +.016 | +.016 | +.008 | .007 |
| 3 | 314 | .02 | 3.04 | 4.1 | +.001 | +.002 | −.006 | .001 |

C3, all in bin 0:

| population | routes gap | drop @600 inc | drop @600 fam | drop @1500 m1 | SD |
|---|---|---|---|---|---|
| np C3 | 4.3 | −.040 | −.075 | −.115 | .008 |
| pub C3 | 2.6 | −.041 | −.024 | −.070 | .003 |

Reading:
- In C2 the routes behave like a popularity feature:
  - The gap grows about 4× from the least to the most popular truths. It persists in bin 0 at a quarter of the
    size.
  - The ranking value is zero within SD in bin 0 in all three fits. Bin 0 is 62% of pub C2's board weight.
  - At 600 rounds no pub C2 bin gains from the routes. The one strong-fit loss (bin 1, −.017) is a single pair at an
    unmeasured SD.
- In C3 the routes are the signal, and popularity cannot be what they proxy: the truth's prior_score is 0. There
  the gap counts how many generator paths reach a structure absent from the catalogue.
- Whether the board's C3 truths have dev's generator neighbourhoods is an e180 C3 question this read cannot answer.
  The held-out e180 C2 read at strong fit (ABLATIONS, `m1-noguide`) found that dropping the routes costs −.010 to
  −.013, so they are not worthless off-dev.

Consequence, arm `e-m1-addroutes`:
- e180-in-training setup; `e-m1-addprior` plus a third interaction set holding guided_routes and n_routes alone,
  monotone non-decreasing. guided_sim stays with the evidence.
- Queued after `e-m1-addprior`. It shares that arm's binned Datasets, since constraints are train-only.
- Registered predictions against `e-m1-addprior`:
  1. np·non, np·member, pub·non and pub·member within one seed SD.
  2. C3 keeps more than half of the routes' value, i.e. loses less than half of the C3 drop of `e-m1-noguide` vs
     `e-m1`.
  3. The held-out-style e180 C2 OOF is within .005. Monotone routes could cost e180 a little, because there the truth
     has fewer routes than its rivals.
- If prediction 2 fails, the route value in C3 is an interaction with the evidence, and the additive form is wrong
  for it.

