---
date: 2026-10-04
line: legacy
arm: stage-2-combiner-lightgbm-against-a-conditional-logit
status: completed
result: stage-2 combiner: LightGBM all 0.5164; conditional logit on 25 raw features 0.5017 (-0.015, p .04); LightGBM on raw features only 0.4352 (-0.081); fwd_ll carries largest logit weight (11.5 per SD)
topics: ranker-gbdt, decision-layer-2q
moved_from: ABLATIONS.md line 2145 at b2b89c7b
---
### Stage-2 combiner: LightGBM against a conditional logit (2026-10-04, analysis)

`casmi.studies.combiner` refits stage 2 on `ranked_v3_frag_s2`'s shortlist: learner (LightGBM lambdarank,
as `casmi.rank`, or a conditional logit, i.e. a linear score under a per-query softmax fitted by L-BFGS)
x features (`min`: the 25 raw scores and priors, nulls as 0 plus a missing flag; `all`: the ranker's 130,
query-relative ones included). It uses the same folds, query weights, non-NP copies and dropped SID
features. The question was whether the GBM is a local optimum that a learned listwise score inside the
model could replace.

| combiner | headline | paired vs LightGBM/all | p_better |
|---|---|---|---|
| LightGBM, all (`rank_score`, current) | **0.5164** | – | – |
| logit, all | 0.5003 | −0.016 (−0.032 to 0.000) | 0.05 |
| logit, min | 0.5017 | −0.015 (−0.030 to −0.001) | 0.04 |
| LightGBM, min | 0.4352 | −0.081 | 0.00 |

- A linear listwise score on the 25 raw features recovers all but 0.015 of the GBM's headline. The
  GBM's trees need the hand-built query-relative features: on raw features alone it loses 0.081, because
  scores like `fwd_ll` mean something only relative to the query's other candidates, and a per-query
  softmax gives a linear score that for free.
- In the logit on raw features, `fwd_ll` carries by far the largest weight: 11.5 per SD, against 6.6
  for the mass error and 5.5 for the inverse score (`joint_max`). The forward likelihood is stage 2's
  main signal.
- Implication: one listwise score learned inside the model costs little against the GBM, and it can be
  trained end to end, which the GBM cannot. This motivates the combined loss of the stage 3 ranking
  task. The GBM stays as the combiner until a model score beats it on the headline.

