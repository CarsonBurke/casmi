---
date: 2026-10-04
line: legacy
arm: where-v3frag-s2-loses-the-headline
status: completed
result: v3frag_s2 headline 0.516 loses: absent .187 (C3 .185), cut .015, ranked 2-5 .103, 6-25 .093, >25 .086; perfect ordering on the shortlist would give 0.798, so ordering not recall is the main headroom; recovering absent C3 worth <=~0.054
topics: c3-absent-truth, shortlist, eval-protocol
moved_from: ABLATIONS.md line 2114 at b2b89c7b
---
### Where v3frag_s2 loses the headline (2026-10-04, analysis)

`casmi.studies.loss_budget` splits the headline gap 1 - 0.5164 = 0.484 exactly over queries (it
reproduces 0.5164), and charges each query's loss to one cause. The stage-1 table is
`ranked_v3_frag_hn_nosid`, the shortlist is its top 500, and both truth worlds (NP member, and
PubChem-only at `NON_NP_SHARE`) are mixed as in the headline. All numbers are headline points.

| cause | all | C1 (w 0.16) | C2 (w 0.45) | C3 (w 0.39) |
|---|---|---|---|---|
| absent (truth not generated or retrieved) | 0.187 | 0 | 0.003 | 0.185 |
| cut (in pool, outside stage-1 top 500) | 0.015 | 0.000 | 0.004 | 0.011 |
| ranked 2-5 | 0.103 | 0.013 | 0.054 | 0.036 |
| ranked 6-25 | 0.093 | 0.010 | 0.032 | 0.051 |
| ranked beyond 25 | 0.086 | 0.003 | 0.036 | 0.048 |
| headline | 0.516 | 0.135 | 0.322 | 0.060 |

- Stage 1 alone scores 0.4705 on the same queries; stage 2 adds 0.046. A perfect stage 2 on the same
  shortlist would score 0.798: ordering, not recall, holds most of the headroom (0.281 of 0.484).
- The shortlist is not a lever. Its cut costs 0.015 in total, and 99 % of found truths in the NP
  world sit in the stage-1 top 500 (median rank 1, 90th percentile 18).
- C3 is 0.39 of the weight but scores 0.060. Of its weight, 47 % is unreachable (pub C3: 57 % absent,
  np C3: 30 %), and its truths that are in the pool get an RR of only about 0.29 (C2: about 0.72).
  Recovering every absent C3 truth at that rate would add about 0.054. It is a ceiling, since the
  missed truths are likely harder edits.
- Ordering loss is split almost evenly between C3 (0.135) and C2 (0.121). C1 is nearly solved (0.025).
  In C2 the loss is mostly near misses (ranks 2-5: 0.054). In C3 it is mostly deep misses (ranks 6+:
  0.099).
- Implication for the order of work. The biggest reachable term is ordering in C3 and C2: a model that
  discriminates close structural neighbours (the joint model's purpose; better forward or inverse
  fidelity). C3 generation recall comes second, worth at most about 0.05.

