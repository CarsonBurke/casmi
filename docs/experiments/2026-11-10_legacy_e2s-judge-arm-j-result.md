---
date: 2026-11-10
line: legacy
arm: e2s-judge-arm-j-result
status: legacy
result: E2S judge arm J (18k steps, ~1,330 GPU-s) np/pub C2/C3 macro .174 (swap .029) vs fwd_ll .257, gf_ll_80 .286; e180 .415; fused with gf_ll_80 np/pub .375, but adds only .009 once the inverse score is in
topics: architecture, forward-model, neural-ranker
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10143 at b2b89c7b
---
### E2S judge arm J: result (2026-11-10; job 19550 + 19551; `data/tmp/e2s_20261109/j1/score/`)

Judge-only, 18,001 steps from `t1_best_246k.pt`, 1,159 s of training alone on the card (21.5-22 steps/s) plus
168 s of scoring: about 1,330 GPU-s. A3 same-formula RR@25, scored queries, `best_judge.pt` (EMA, step 18k):

| cell | judge | judge, swapped spectra | fwd_ll | gf_ll_80 | joint_mean |
| --- | --- | --- | --- | --- | --- |
| np/pub C2/C3 macro | .174 | .029 | .257 | .286 | .242 |
| e180 C2/C3 macro | .415 | .013 | .688 | .741 | .566 |
| all scored | .272 | .027 | .407 | .441 | .385 |

Inside the lead's .10-.20, above e2s-build's .05-.15, clear of the .08 falsifier; 6x its swap control and 8x
t1's chain-rule score after a fifteenth of the GPU time. Still below every reference (judge - fwd_ll -.134,
90% interval -.150 to -.120). Validation judge_rr among 8 was still rising (.59 at 3k, .70 at 18k).

Fusion check (`data/tmp/diag_20261110/judge_fuse.py`; per-query z-scores summed with fixed weights, not fitted,
weights read after the fact; all queries the judge scored, unscored rows last): np/pub C2/C3 macro gf_ll_80
.286; + .25 judge .375; + .5 inverse .397; + .5 inverse + .5 judge .406; fwd_readout .329, + .5 judge .389.
e180 macro: gf .741, + .25 judge .744, + inverse .729, + inverse + judge .718. So the judge adds .09 to the
forward score alone but only .009 once the inverse score is in: at this stage it carries about what the
inverse model (whose trunk it reads through) already does. The bar for the next arm is therefore the fused
number against .397 and standalone against .242, not the forward score alone.

