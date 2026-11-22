---
date: 2026-11-21
line: ranker
arm: selection-among-guard-passers-on-boardw-amendment
status: legacy
result: amendment: among e-inc guard passers boardw (np/pub, obscurity-weighted, +2q) picks; board14w reported never decides; e-m1 recipe is lead candidate with winner's-curse read from fold seed 7
topics: eval-protocol, ranker-gbdt, dev-panels
moved_from: ABLATIONS.md line 29153 at b2b89c7b
---
### 2026-11-21 · ranker: selection among guard passers on boardw · amendment (lead, 10abf0c0)

- d119b47 stands: every read is per population, and the guards are as committed.
- Among arms (at a rung) that pass the guard against `e-inc`@600, boardw picks. It is np/pub, family-fold OOF, +2q,
  each pool × class under the obscurity weights, in the board's class mix.
- board14w (.86 boardw + .14 on e180 C2/C3) is reported and never decides.
- `read` and `curve` print both again, with the family-bootstrap interval for boardw's delta. The restored boardw
  reproduces phase A: `fam-m1`@1000 − `fam`@600 = +.0191, against the recorded +.019.
- The lead candidate is the m1-e180 recipe. The plan:
  1. Fit `e-m1` (balanced e180 folds).
  2. Find the rungs that pass the guard against `e-inc`@600, with seed SD beside every delta.
  3. Pick the rung by boardw.
  4. Quote the winner's-curse read from `e-m1-f7` against `e-inc-f7` (fold seed 7) at that rung.
  5. Hand the recipe to omni-full.
- Selection count: the e-setup adds `e-m1`'s 10 rungs and `e-m1-noguide`'s 10 to the about 190 cells so far.

