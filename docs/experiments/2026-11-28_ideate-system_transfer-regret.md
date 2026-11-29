---
date: 2026-11-28
line: ideate-system
arm: transfer-regret
status: completed
result: 'Dropping W1/c2/.510 leaves eight near arms, 28 pairs (20 material). Fixed chemistry direct vs .25 uniform: MAE .08851/.02744, sign .20/.35, mean decision regret .02635/.01965, top-arm regret .066/.019. Both are worse than sign ties on this retrospective subset.'
topics: prior-shift, board-probes, dev-panels, eval-protocol
---

## 2026-11-28 · Prediction before reading

Use the existing archive's near-incumbent arm identifiers from lb_power.NEAR. The signed table is the previously published per-arm calibration delta against rel510. Reconstruct every unordered arm difference from that reference, including its zero row. Define a broader retrospective diagnostic over all of NEAR and a primary sensitivity dropping W1, c2 and rel510, the directly calibration-related chain. The remaining arms may also have informed prior beliefs. Call neither split prospective. Compare four frozen predictions: zero, .25 times uniform W1, fixed source mix .75 NP/.11 pub/.14 e180, and .25 times the source mix as a sensitivity. The source mix is pulled verbatim from the board member-advantage record. Fractions are a model of the relative contributions in this tape, with the same conditional class distribution inside each W1 source. No refits or derived weight choice.

Primary metrics are MAE, sign accuracy on pairs with absolute observed contrast ≥.01 and equal-weight decision regret versus knowing that pair's observed winner. Use half regret when the forecast ties. Report whether any advantage in aggregate scores reflects the same public outcomes reused across comparisons. Pairs are not independent, and no per-pair CIs or p-values are warranted. Report ranking of the best observed arm on each fixed shortlist as a sensitivity. Its evidence is retrospective because the public score selected the historical family.

Predict the chemistry mix direct transfer improves primary MAE versus .25 uniform with probability .40, and both have primary sign accuracy under .75 with probability .70. Define material rescue as lower decision regret by at least .01 averaged over all ≥.01 observed-contrast pairs (probability .15). If the source mix fails this materiality bar, retain it for diagnosis instead of trusting it as a selector. This is a fixed-mix proxy, distinct from the unsupported exact serving protocol comparison. Floor one CSV projection and a few dozen differences, forecast <2 CPU-s and <.2 GiB RSS. 0 fits/GPU. H2 sealed.

## 2026-11-28 · Historical choice results

| Mapping | All eleven arms, MAE / sign / pairwise regret | Eight arms excluding W1/c2/.510, MAE / sign / pairwise regret | Excluding chain, top-arm regret |
| --- | ---: | ---: | ---: |
| Zero forecast | .03444 / .500 / .01974 | .02425 / .500 / .01603 | .02513 |
| .25 × W1 uniform | .02610 / .702 / .00898 | .02744 / .350 / .01965 | .01900 |
| Fixed source mix, direct | .07244 / .574 / .01600 | .08851 / .200 / .02635 | .06600 |
| .25 × fixed source mix | .03607 / .574 / .01600 | .03842 / .200 / .02635 | .06600 |

The zero forecast picks uniformly among ties. All arms supply 55 pairs (47 with observed absolute difference ≥.01). The restricted set supplies 28 pairs (20 material). Pairwise regret is descriptive against the winner observed on this particular public slice, which is noisy. Uniform selected A3 and fixed chemistry selected P6 in the restricted set. The full near family gives each nonzero model the best historical arm, rel510. This dependence on the release chain is why the restricted subset was chosen before reading. The data are not prospective, and the predictors reuse some public-information assumptions and historic candidate geometries. Neither can establish the private ordering of close new arms.

The MAE improvement forecast at P=.40 missed. Both sign accuracies below .75 held. The .01 regret improvement at P=.15 missed. The cycle's mean Brier score is .091 on three correlated events. Direct or shrunk fixed chemistry fails the selector gate. A prior source-weight sensitivity should accompany exact released contrasts until enough independent contrasts exist. The chemistry correction on .498→.510 remains an accurate fit to that observed contrast. The broader transfer mechanism remains open when full protocol and chemistry covariates are available. No fits or external reads ran. The CSV reduction used .027 CPU-s and .020 GiB peak RSS. [Reproducer](../../data/tmp/ideate_system_20261128/transfer.py) · [Results and input hash](../../data/tmp/ideate_system_20261128/transfer.json)

Failure locus: comparison. Applying the same fixed source mixture to all historical arms produces misleading rankings and leaves within-source and serving differences untouched. The shared near-family comparison and its public outcomes cannot qualify a future calibration method.
