---
date: 2026-10-06
line: legacy
arm: a-validation-that-predicts-the-headline
status: completed
result: trainer validation did not predict stage 2; score-alone MRR@25 in real shortlists tracks headline (fwd_ll .240 -> .5089, readout .271 -> .5205, omni v2 .279 -> .5250; four points); v3_frag np_mrr .087
topics: dev-panels, eval-protocol
moved_from: ABLATIONS.md line 1713 at b2b89c7b
---
### A validation that predicts the headline (2026-10-06)

The validation sets of the trainers (truth among same-formula, hard, mined or grouped decoys) did not predict
stage 2: the edge scorer v2 led v1 by 0.02 on its held-out groups and by 0.0005 on the headline; the fold models
moved held-out np ranking by +0.27 and `val_mrr` by 0.004. What did track the headline is the score's own MRR@25
inside the real stage-2 shortlists (`ranked_v3_frag_hn_nosid` top 500, headline weights):

| score alone | weighted | np | pub | stage-2 headline with it |
|---|---|---|---|---|
| `fwd_ll` (fwd-v2) | 0.240 | 0.229 | 0.304 | 0.5089 |
| `fwd_readout` (readout2) | 0.271 | 0.297 | 0.347 | 0.5205 |
| `omni_score` v1 (`runs/omni/a2`) | 0.264 | 0.284 | 0.328 | 0.5246 |
| `omni_score` v2 (`runs/omni/v2`, stopped at 2.5 epochs) | 0.279 | 0.303 | 0.344 | 0.5250 |
| inverse `joint_mean` (`v3_frag`) | 0.161 | 0.139 | 0.291 | – |

(Stage 2 single fits, `omni_*` beside `fwd_ll`; against the readout chain +0.004 and +0.005, 90 % −0.013..+0.021
and −0.010..+0.019: ties.) It separates the likelihood from the three readout-like scores and calls those three
level, as the headline does; four points, so a guide, not a calibration.
- In training (`casmi.inverse.train` `np_val`, `pub_val` -> `mrr_np/*`, `mrr_pub/*`): the top 100 of the stage-1
  shortlist plus the truth, for the 102 np queries of folds 0-1 (`data/eval_v2/val_np_f01.parquet`; runs on
  `data/splits_npv`, which releases folds 2-4) and for 400 pub queries sampled by headline weight
  (`data/eval_v2/val_pub400.parquet`): 50k candidates, a few seconds an evaluation. `v3_frag` (no np structure
  trained) scores `np_mrr` 0.087 on the 500-candidate lists of those np queries, against `val_mrr` 0.760.
- The eval queries are now also seen at every evaluation: fine for watching a run, a selection leak if `select`
  is pointed at them. Forward and scorer trainers do not have it yet.

