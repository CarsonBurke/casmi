---
date: 2026-11-11
line: legacy
arm: rank-by-rival-source-under-w1-and-seed-formula-differences
status: legacy
result: under W1 truths lose mostly to database rows, not generated (e.g. pub C3 RR .414 -> .664 counting generated only); real post-2017 NP seeds share the formula only .084; eval C3 overstates hidden reach
topics: c3-absent-truth, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10381 at b2b89c7b
---
### Rank by rival source under W1, and seed formula differences (2026-11-11, agent e2s-reach, CPU)

`data/tmp/reach_20261111/scripts/above_by_source.py`, `delta_cover.py`; predictions in `predictions.md`.
"Generated" = in none of PubChem, COCONUT, LOTUS, library. W1 ranking of eval_v2g, in-list truths.

RR@25 under W1 / counting only database rows above the truth / only generated rows above:

| cell | W1 | database only | generated only |
| --- | --- | --- | --- |
| np C2 | .820 | .855 | .938 |
| pub C2 | .752 | .771 | .909 |
| e180 C2 | .864 | .892 | .928 |
| np C3 | .454 | .482 | .742 |
| pub C3 | .414 | .479 | .664 |
| e180 C3 | .690 | .754 | .846 |

Under the fused ranker both C2 and C3 truths lose mostly to database rows; the "most above-truth rivals are
generated" result of the red-team entry is for `fwd_readout` alone. Truths beyond rank 25 (np C3 15, pub C3
77) have about as many generated as database rows above (medians 55 / 57 np, 33 / 34 pub).

Seed formula difference, 1,391 temporal targets reached by one exchange (.46 of 3,000 post-2017 natural
products). Prediction: same-formula seed .25-.35, 13 neighbour slices cover .85 or more. Outcome: same
formula .084; -O .216, -CH2 .152, +CH2 .113, +O .087; 13 slices .64, 30 .74, 60 .83. Wrong: novel natural
products are mostly a known one plus a group from a long tail, usually with a lighter seed. Eval C3 (deleted
known compounds with database isomers) overstates hidden reach by about .76 / .46.

