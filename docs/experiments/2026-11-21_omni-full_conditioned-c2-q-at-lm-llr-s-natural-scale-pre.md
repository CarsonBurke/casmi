---
date: 2026-11-21
line: omni-full
arm: conditioned-c2-q-at-lm-llr-s-natural-scale-pre
status: legacy
result: pre-registration only: cq-row-llr conditioned c2_q fusion at lm_llr natural-scale taus on guarded S2o-nbL; predicts board mix +.000 to +.006, pub C2 +.002 to +.010; read in conditioned-c2-q-at-lm-llr results
topics: decision-layer-2q, library-matching
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26859 at b2b89c7b
---
### 2026-11-21 · omni-full: conditioned c2_q at lm_llr's natural scale · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, out of fold, on the **guarded** S2o-nbL. The baseline is guarded S2o-nbL + 2q.

**Arm cq-row-llr.** cq-row as registered in 09f48b3, with tau in {-1, 0, +1}. lm_llr is a log likelihood ratio, so 0 is even odds that the query matches that row's references. The grid is fixed on that scale, not on label-derived percentiles. The cq_diag quantiles above suggest about 0 but did not choose these values. w_nr {1, 2, 3}, w_lo {-1, 0, 1, 2}, w_hi {1, 2, 3, 4}: 144 points. The served (2, 2, 2) is in the grid. Same 5-fold cross-fit and objective.

**Predictions** (cq-row-llr minus guarded S2o-nbL + 2q):
- w_lo < w_hi in at least 4 of 5 folds, with tau 0 or -1 chosen most often.
- pub C2 +.002 to +.010. C1 pooled -.005 to +.005. C3 pub +.000 to +.015, np -.005 to +.015.
- Board mix +.000 to +.006, point +.002.
- Scope is small: library rivals above the truth exist in about 10% of pub C2 queries, and fewer elsewhere.

**Decision rule.** The 09f48b3 rule unchanged: board ≥ +.003 with lower bound > -.002, C1 pooled ≥ -.010, direction in ≥ 4/5 folds. If the direction holds but board stays below +.003, the conditioner is right but too weak alone, and it passes to librival's LR.

**Price.** About 144 × 3 s ≈ 7 min of one core, under 2 GB, agents.slice, niceness 0.

