---
date: 2026-12-11
line: discovery
arm: prediction-check
status: completed
result: "Six uniform bets MAE .11863 vs .20791 unchanged, event Brier .11873. Six canonical bets .03450 vs .13375, Brier .14230. Combined canonical forecasts worse than no change."
topics: eval-protocol, board-probes
code: scripts/discovery/prediction_check.py
---

## 2026-12-11 · Account for the prediction errors

Forecasting a technical intervention and predicting public transfer are different experiments. [The old ideation log](../ideas/2026-11-28_ideation_system.md) tracked correlated event Brier scores. [Whole-release prediction](2026-12-11_board_paired-forecast.md) had .05256 held-family RMSE even with covariance. Here score every one of the six prespecified [uniform traversal](2026-12-11_discovery_uniform.md) points and threshold events. Compare absolute error to keeping the [37753](2026-12-11_discovery_density-grade.md) original results unchanged. For each event report the square of forecast probability minus the event indicator. Average over all six, compare with a coin (.25), and show the actual outcomes. No retrospective substitution of the strongest ablation. Separately review [reciprocal](2026-12-11_discovery_reciprocal.md) and [origin attribution](2026-12-11_discovery_origin-density.md) forecasts, preserving their own units. Predict Brier .18 on the six, mean absolute point error .07. Six highly correlated questions from an adaptive development exercise cannot establish calibration for later trials.

Use the final aggregate grades and original signed 37753 only. No regrade. <1 CPU-s, .1 GiB RSS for three JSON documents, floor .05 CPU-s, .02 GiB. Synthetic one-file test floor .5 CPU-s, .15 GiB including pytest, forecast 1–4 CPU-s (.0012 CPU-h) and .4 GiB, cpujob cap 2G 1 CPU 23s. Zero GPU.

### 2026-12-11 · Extension before canonical issue

Keep the original six held-library bets and their no-change comparison intact. Score all six [canonical bets](2026-12-11_discovery_canonical.md) separately. Use the matched uniform controls in the triple as the no-change point forecast, including zero for the difference. Predict mean absolute error .050 and event Brier .17 on that second set. Neither set is independent. Preserve the aggregate digests and decline to score any replacement receipt. Under one process CPU-s and .12 GiB for aggregate scoring, floor .06s and .03 GiB. Additional synthetic fixtures under the incremental integration budget.

### 2026-12-11 · Error report for 37804 and related bets

Three independent fixture cases passed in 37806. The fixed-digest [score check](../../scripts/discovery/prediction_check.py) includes the older standalone fields from the reference summary. It took .059 CPU-s and .032 GiB RSS. Against my .18 event Brier forecast the observed value was .11873. Against my .070 mean point error forecast I got .11863. Predicting no change on all six would have incurred .20791. The false confidence on the absolute performance matters even with five correct directions.

| 37804 forecast target | Point | Observed | Event validated |
|---|---:|---:|---|
| Members N | .420 | .17264 | Yes |
| Masked N | .600 | .23713 | Yes |
| Masked NP P | .260 | .17428 | Yes |
| Whole-library joint | .784 | .780973 | No |
| Whole-library masked joint | .622 | .61107 | Yes |
| Matched change | +.017 | +.015115 | Yes |

The [generated-only attribution](2026-12-11_discovery_origin-density.md) disproved my 80% bet that freezing catalogue scores would avoid more than half of the harm to members. I forecast −.0001 and observed −.001666. Generated rivals displaced unchanged catalogue answers, preserving 97.8% of the earlier loss. Overall +.001082 vs my +.0023, masked +.016655 vs +.015, catalogue alone +.000103 vs my −.0011. The independent reader's −.0015 member guess was much closer.

The [position-preserving intervention](2026-12-11_discovery_generated-order.md) then returned +.001434 vs my +.0019, +.009559 masked vs +.0127, exactly zero members as predicted. I predicted 17 of 31 writer-only gains and zero new firsts. Actual 13 gains, one harm, one new first. The 17 of 31 with a generated slot at rank one measure an opportunity, a different count. Neither the gain nor the difference against the preceding policy has independent confirmation.

The [reciprocal study](2026-12-11_discovery_reciprocal.md) found 22 pairs vs my 52. The count could not exceed 26 on this roster. I should check composition-based upper bounds before predicting the number of eligible observations. Assignment accuracy was higher than my forecast, but in both scores a substantial fraction of candidate comparisons changed in only one direction.

### 2026-12-11 · 37820 forecast errors

The [signed grade](2026-12-11_discovery_canonical-grade.md) has digest 65767b54. The [calculator](../../scripts/discovery/prediction_check.py) verifies all three aggregate digests and used .089 process CPU-s and .043 GiB RSS. Mean absolute point error .03450 versus my .050 prediction, unchanged .13375. Event Brier .14230 against my .17. The three standalone predictions accounted for nearly all the advantage over no change. On the three combined points alone my mean error .01061 was worse than unchanged .00284. Five events of six agreed with their more probable direction. Two of the five were gains much smaller than their standard errors. A correct threshold event on these observed development points cannot validate a claim about the population.

| 37820 target | Point | Observed | Event validated |
|---|---:|---:|---|
| Members N | .373 | .369286 | Yes |
| Masked N | .533 | .628077 | Yes |
| Masked NP P | .302 | .378398 | Yes |
| Whole-library joint | .786 | .781896 | Yes |
| Whole-library masked joint | .626 | .603057 | No |
| Matched change | +.005 | +.000216 | Yes |
