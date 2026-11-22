---
date: 2026-11-20
line: omni2
arm: out-of-sample-omni-c2-fusion-cross-fitted-over-formula
status: legacy
result: bench v3 dev cross-fitted omni + w*q (w 3.23-3.35) RR all .539 (e180/C2 .817) vs omni .347, q .466, stage2 .553; one weight captures the complementarity; beats incumbents on C3 rows, trails on C1/C2
topics: omni, decision-layer-2q, dev-panels
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21227 at b2b89c7b
---
### 2026-11-20 · omni2: out-of-sample omni + c2 fusion, cross-fitted over formula folds · CPU

**Setup.** Bench v3 dev queries, which c2 never trained on. Predicted
roster, restricted to the rows omni-full2 scored, with the incumbents
masked to the same rows. Each model is a per-query conditional logit
over per-query z-scores. It is fit on four folds of the truth formula
(crc32 mod 5) and applied to the fifth. Script:
`data/tmp/omni2_20261120/fusion_cf.py`.

| model | e180/C2 | e180/C3 | np/C2 | np/C3 | pub/C2 | pub/C3 | all |
|---|---|---|---|---|---|---|---|
| omni | .741 | .183 | .261 | .281 | .288 | .245 | .347 |
| q | .732 | .173 | .672 | .589 | .489 | .337 | .466 |
| omni + 2q (post hoc) | .817 | .201 | .693 | .629 | .572 | .425 | .534 |
| cf: omni + w q (w 3.23–3.35) | .817 | .200 | .731 | .653 | .580 | .424 | .539 |
| cf: + omni*q | .816 | .202 | .692 | .619 | .572 | .426 | .534 |
| cf: q weight gated by both sds | .818 | .201 | .741 | .662 | .573 | .424 | .538 |
| stage1 | .743 | .128 | .798 | .364 | .668 | .223 | .497 |
| stage2 | .838 | .165 | .812 | .438 | .703 | .304 | .553 |
| stage2_q | .861 | .180 | .865 | .539 | .721 | .366 | .586 |

**Reading.** One weight fit where c2 is out of sample captures the whole
omni + c2 complementarity. Interaction and spread-gated weights add
nothing, and the weight is stable across folds. So late fusion needs no
cross-fitted c2.

On C3 rows, omni + q beats every incumbent: e180 .200 against .180,
np .653 against .539, pub .424 against .366. It loses on C1/C2 np and
pub, where stage 1 and stage 2 have catalogue and NP cues that neither
channel has. On e180/C2 it still trails stage 2 by .02.

Cross-fitting c2 would matter only if omni trained against c2 inside
its objective, learning the residual of c2. That needs out-of-sample c2
scores on omni's units.

