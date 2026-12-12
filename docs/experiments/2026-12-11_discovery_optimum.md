---
date: 2026-12-11
line: discovery
arm: optimum
status: completed
result: "On the retained Direct roster .151665 is lost to order and .061126 to absent keys. At hypothetical .79 public support, .65 and .70 need 38.9% and 58.1% rank repair given the registered recovery assumptions."
topics: eval-protocol, shortlist, architecture
code: scripts/discovery/optimum.py
---

## 2026-12-11 · Necessary gains under separately identifiable rank and search budgets

[Direct losses](2026-12-11_board_loss-atlas.md) and [historical public transfer](2026-12-11_board_blind-replay.md) do not identify the distribution of hidden failures. [Member and absence bounds](../reports/public-frontier-2026-12-11.md) do not distinguish a poor ordering from missing the right key. Use the exact complementary budgets for (i) fixing ranks on retained answers, (ii) admitting keys missing from the retained candidates and assigning them useful rank, (iii) costing any loss to existing credit. Compare to the alternative partition using the fixed top 25. An unlimited generator with a weak selector can have high reach and tiny marginal value.

Hold public baseline .529 as an arithmetic example. Vary retained-answer probability .68/.79/.90, cost .005 of current credit, missing recoveries .30 at conditional RR .35 and calculate the required fraction of rank error to clear .65 or .70. Also report the same accounting under three explicit design hypotheses, fractions of rank error removed .04/.15/.35, fraction of missing answers added .10/.30/.50, mean RR on those added .15/.35/.50, all with that damage. These deliberately separate a narrow correction, a working selection-aware model and a much stronger model, with no implied fitted frequency. Predict central case below .61 at every tested support, and .70 fails even at high support under the strongest case. For Direct, use only the signed aggregate and do not infer the same coefficients transfer. Test identity, invalid partitions, unreachable goals, ties, conserved credit and joint changes. No new data, training or model selection.

Run aggregate script and synthetic fixtures under cpujob 2G one CPU 33s, minimum one read of 445 kB, Python and test imports ~.4 CPU-s and .15 GiB. Expect 1–6 CPU-s (.0017 CPU-h), .45 GiB RSS, 0 GPU. No new data output.

### 2026-12-11 · Calculation

37491 ran python -m scripts.discovery.optimum using 7e93f646 as the loss ledger and passed seven fixtures. .034 process CPU-s, .021 GiB RSS, no GPU. The fixed 25 support is .931522 and all retained support .938874. Conflating them charges .007352 to proposal generation that is available by ranking alone. With a perfect selector the 34,615 retained positions have .151665 rank headroom, of which .135624 is same formula. Recoveries .04/.15/.35 of that headroom plus the stipulated additions and damage give .79026/.81244/.85164 as scenarios on the development population.

| Assumed hidden support | Narrow | Selection | Stretch | Rank repair for .65 | For .70 |
|---|---:|---:|---:|---:|---:|
| .68 | .53720 | .58261 | .65921 | 59.6% | 92.7% |
| .79 | .53995 | .58756 | .67021 | 38.9% | 58.1% |
| .90 | .54270 | .59251 | .68121 | 30.5% | 44.0% |

The final two columns use the middle admission and damage assumptions. None of the current development changes has earned those assumptions. [The 845-query experiment](2026-12-11_discovery_system-grade.md) in fact found no new hit. The [interactive member frontier](../reports/frontier-2026-12-11.html) uses a different partition, by catalogue membership. Do not equate absence from the catalogue with omission by the predictor.

### 2026-12-11 · Point forecast before the new reader and graph refit

The preceding table was a sensitivity analysis anchored to v13. Commit separately to a public forecast for the **first complete version** of Direct and one for the first joint model defined in the [scorecard](../reports/forecast-scorecard-2026-12-11.md). Direct .508, probability of exceeding v13 .34. Redesign .812 on the 845 development mix and .568 public, probabilities .72 above v13, .05 at or above .65 and .01 at or above .70. The public scores remain unobserved. No submission is justified by a forecast.

I assign .79 support to the hidden Direct set. For the measured ranking costs, I predict .16 recovered within source at the same formula, .20 across source at the same formula, .12 on other formulas. Recover .45 of shortlist losses at .20 RR, .50 of filter losses at .30, .20 of never-offered losses at .28. Charge .007 of existing credit to regressions. The rates are judgmental. Grade the first conforming model, preserve all contradictions and report the result even if it is worse. The script reads the same small pinned aggregate as 37491, no further data. Estimate lower bound .03 CPU-s, .02 GiB and <1 CPU-s/.1 GiB. Tests use the incremental integration budget, zero GPU.

The [calculator](../../scripts/discovery/model_forecast.py) gave .811953 on the known mix and .507800 and .567979 on the two hypothetical submissions. Gross ordering +.025530, new admissions +.004724 and existing damage −.005510 on the known mix. Public thresholds require 45.90% and 63.62% gross rank repair with the new baseline and lookup assumptions. Process .033 CPU-s and .021 GiB RSS.

### 2026-12-11 · Public revision after 37835

I originally assumed the redesign would convert a similar fraction of the much larger hidden error. [37835](2026-12-11_board_forecast-challenge.md) found 26/40 historical within-lineage improvements fell below the implied minimum despite varying both coverage fractions. The fixed multiplier of 2.432 missed by .06178 MAE, a quarter by .02637, zero by .02750. Keep the original .508 Direct anchor fixed to isolate a change of slope. My revised redesign point is .50780 + .25 × .024744 = .51399, public probabilities .395 above .529, .031 at least .650 and .012 at least .700 under the reviewer's subjective t4 scale .05286. Independent estimate .506 at an alternative anchor. Score both versions eventually. [The scorecard](../reports/forecast-scorecard-2026-12-11.md) distinguishes tested ranking interventions from the future model. The original [calculator](../../scripts/discovery/model_forecast.py) deliberately preserves the earlier arithmetic.

### 2026-12-11 · Forecast reproduction after the challenge

The [calculator](../../scripts/discovery/model_forecast.py) now prints both forecasts under `before_challenge` and `after_challenge`. The original function and registered gain arithmetic remain unchanged. The revised projection reuses the pinned 845-owner ledger and Direct public point. It gives .51398586 and subjective probabilities .395240, .030888 and .012236 of exceeding .529, .650 and .700. Process .146 CPU-s and .060 GiB RSS including the t distribution. No new grade or fitting. [37875](2026-12-11_v33_joint-forward-pairformer-factorial.md) checked zero-gain behavior, point and tail calculations and preservation of the original estimate. The [scorecard](../reports/forecast-scorecard-2026-12-11.md#tests-against-competing-answers) compares four additional forecasts with their frozen readouts. The 839-owner outcomes in that table do not enter the 845-owner forecast.
