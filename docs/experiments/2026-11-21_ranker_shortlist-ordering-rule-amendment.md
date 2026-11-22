---
date: 2026-11-21
line: ranker
arm: shortlist-ordering-rule-amendment
status: legacy
result: amendment: shortlist ordered in code (lab.order): guard passers vs e-inc, then seed-SD dominance on four np/pub populations, boardw only breaks ties and is never reported as a board estimate
topics: eval-protocol, ranker-gbdt, dev-panels
moved_from: ABLATIONS.md line 29327 at b2b89c7b
---
### 2026-11-21 · ranker: shortlist ordering rule · amendment (lead, 97482475; committed before any gate read)

d119b47 stands: no mixed number is quoted as a board estimate. The shortlist is ordered by this rule, which is code
(`lab.order`, tested in `tests/test_ranker_folds.py`):
1. Only arms (at a rung) that pass every per-population guard against `e-inc`@600 qualify. `e-inc` itself
   qualifies, since a candidate has to beat it.
2. Arm A dominates arm B if, on every np/pub population (np·member, np·non, pub·member, pub·non, +2q best-of), A
   ≥ B − one seed SD, and on at least one A > B + one seed SD. The SDs are the e180-in-training setup's (`e-inc`,
   `-s1`, `-s2`), or the eight-seed incumbent SDs where those are rougher.
3. Among the qualifying arms that no other qualifying arm dominates, boardw breaks the tie. It is an ordering
   device and is never reported as an expected board score.

The shortlist (at most three) is the top of this order. e180 is logged mechanically, and the winner's number comes
from re-drawn folds (`e-m1-f7` against `e-inc-f7`).

