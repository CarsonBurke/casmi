# Forecasts, observations and decisions · 2026-12-11

**Current forecast after the historical challenge: .508 public for Direct, .514 for the first complete redesign.** The archived public result to beat is .529. I predict about a 40% chance of beating .529, 3% of .650 and 1% of .700 for the redesign. These are judgments about an unbuilt system. Neither has been submitted.

The [independent challenge](../experiments/2026-12-11_board_forecast-challenge.md) tested the assumption behind my earlier .568. Across 40 overlapping within-family changes, development improved .02545 on average and public improved .00275. Even allowing independent shortlist coverage and ±.003 variation per public endpoint, 26 gains missed the lower bound implied by my recovery model. Its fixed 2.432 multiplier missed by .06178 in mean absolute error, versus .02637 for a quarter of the development gain and .02750 for no gain. The quarter multiplier also had the smallest error for the latest eight. It has little advantage over no gain. These systems share data and lineage and the comparison is retrospective.

**Revision on 2026-12-11.** I keep the Direct anchor fixed to separate disagreement about baseline from disagreement about gain. My new central estimate is .50780 + .25 × (.811953 − .787209) = .51399. A separate two-family anchor gives .49981 for Direct and .50600 after the same update. The percentages above use a subjective Student t with 4 degrees of freedom and scale .05286 as in the challenge, giving .395, .031 and .012. The scale comes from the historical predictor, not an observed distribution for the new system. Score both forecast vintages after any qualifying result. Keep .812 as a development target. New evidence from an independent served comparison would be needed to return to the old transfer assumption.

## First predictions before the challenge

The first prediction was .508 public for Direct and .568 for the first complete redesign. The public score to beat is still [v13's recorded .529](../release-audit-2026-12-11.md). No corresponding new public result exists. The extra digits let us score the predictions later. The historical [22-release replay](../experiments/2026-12-11_board_blind-replay.md) missed by .05286 RMS on held families. That test was on other predictors. It gives a sense of uncertainty, without validating the guesses here.

### What will count

| First eligible result | My point | My probability |
|---|---:|---|
| Direct, unchanged reader and proposal policies, raw-input serving parity | .508 public | 34% above .529 |
| Joint reader and graph generator, fixed 845 development mix | .812 RR@25 | 65% above .800 |
| Same redesign on the public board | .568 public | 72% above .529, 5% at least .650, 1% at least .700 |

These are subjective forecasts. Score each first qualifying implementation against its own forecast, without picking an unusually good checkpoint on this roster. If the implementation never qualifies, mark the public forecast unresolved. Record the actual result and absolute error even for a regression. Score each event as the square of the difference between its predicted probability and its outcome, one or zero. A submission depends on [release evidence](../release-audit-2026-12-11.md). An unresolved prediction is no reason to submit.

The redesign has three jointly trained decisions.

1. Compare candidate atoms, fragments, measured and missing ions across the whole retrieved set. Keep scan conditions and shared errors. Train the order on out-of-family search results including same-formula rivals. Give the model the native writer score as a control. An answer missing from search stays missing for grading and supervises the outside probability.
2. Let the model write a graph from an empty start even when retrieval looks good. Keep more than one precursor explanation, permit missing atoms and ring closure, and supervise failed search branches on training cases. Also train seeded completion. Measure independent generation on real held searches without revealing the answer.
3. Allocate positions across all distinct answers by their predicted chance to win after the new observations. Train with the candidates a wrong intervention displaces, including catalogue answers. Keep fixed-source-position reranking as a control. Use raw-to-final parity and a training-excluded evaluation for promotion.

The [Protenix-inspired relation experiment](../experiments/2026-12-11_v35_relation.md) tested pair updates and recycling on compressed inputs. On strict transfer it lost .00448 relative to independent scoring. Repeating those layers alone would not implement this design. The [held-library spelling experiment](../experiments/2026-12-11_discovery_canonical-grade.md) supports keeping the writer evidence separate long enough to compare its preference against specific rivals.

## Predicted gains on the known development population

Each line starts with a different debit from the [845-owner ledger](../experiments/2026-12-11_board_loss-atlas.md). Measure gross rank improvements on retained keys, gross regressions separately, and new answer credit by the first stage that originally dropped the key. When several rival groups outrank a retained key, use the original ledger's fractional attribution. Hold that attribution fixed when splitting the recovered credit. No term here is a measured improvement.

| Source of lost credit | Available | My predicted recovery | Credit |
|---|---:|---|---:|
| Same formula, same source | .08798 | 16% of rank loss | +.01408 |
| Same formula, catalogue vs generated | .04764 | 20% of rank loss | +.00953 |
| Other formula | .01604 | 12% of rank loss | +.00192 |
| Offered but outside the shortlist | .03053 | Admit 45% at .20 mean RR | +.00275 |
| Excluded by a filter | .00280 | Admit 50% at .30 | +.00042 |
| No original structure offer | .02780 | Admit 20% at .28 | +.00156 |
| Existing credit at risk | .78721 | Lose .7% | −.00551 |

**Total .787209 + .025530 + .004724 − .005510 = .811953.** The two same-formula terms account for 78% of gross gains. That is the main bet. Of [141 cases that Direct lost to the fitted v13 measured-window replay](../solution-loss-map-2026-12-11.md), 125 already contained the answer in both lists. Among [71 shared masked NP answers](../experiments/2026-12-11_discovery_c3-survival.md), 42 of 43 non-winners lost to a catalogue rival of the same formula. In the [two fresh generation runs](../experiments/2026-12-11_discovery_free-grade.md), native generation supplied one new masked answer beyond the old 225-hit union. Generation without spectral analogs supplied none. The 20% recovery of never-offered answers needs a better generator.

**Testable intermediate forecasts.** With the new reader and original 34,615 positions, I predict .80723 on 845 after regressions. On the same held-library 839 calculation used by [37820](../experiments/2026-12-11_discovery_canonical-grade.md), I predict that training directly on the competing choices gets **6 of 31 writer-only answers first** and **.650 masked RR**. The canonical writer alone got 13 first and its primary combined reader zero. On the original 238 masked cases I predict the independent graph route adds **three of the 13** formerly missing answers to the full union. These are judgments about specified interventions, separate from new data. Compare before seeing any test outcome. Two or fewer writer-only firsts would count against the decision objective. Recovering fewer than two of 13 would count against the graph proposal design. If combined net gains are below .010 on 845, the measured deficit to .812 must be explained with the table above before another forecast.

## How I got the original public numbers before the revision

I averaged two anchors for Direct. The first discounts the [historical offline difference](../solution-loss-map-2026-12-11.md) to a quarter, giving .529 + .25 × (.787209 − .804810) = .5246. The second is the mean of the two [v31 releases](../experiments/2026-12-11_board_blind-replay.md), .491. Neither can account for selection and training contamination. I chose equal weights. Changing the historical v13 comparator to its raw-window emulation raises the Direct guess by .0030. Direct's hidden shortlist coverage is unknown. I predict .79. On this assumption, a .508 reader loses .282 to ordering and .210 to coverage.

Transferring my fractional recoveries of 16.83% of ordering loss and 7.73% of missing-answer credit gives **.508 − .0036 + .0475 + .0162 ≈ .568**. At the same search performance, .650 needs **45.9%** of ordering loss recovered and .700 needs **63.6%**. The [earlier .588 calculation](../experiments/2026-12-11_discovery_optimum.md) assumed a .529 starting system and .105 credit per absent answer. That assumption changed after the new search and spelling controls. Neither hidden support nor transfer of these rates is identified. The [public rank study](../experiments/2026-12-11_board_target-premise.md) already rejects a simple change of class proportions as a full explanation.

## Which predictions just failed?

On the same exposed 839, hold out acquisition libraries at the last fit and exclude known contact families. N is full writer log probability. P is formula-only. All scores include misses. [Uniform registration](../experiments/2026-12-11_discovery_uniform.md) · [Canonical registration](../experiments/2026-12-11_discovery_canonical.md) · [Full error accounting](../experiments/2026-12-11_discovery_prediction-check.md).

| Quantity | Common traversal prediction | Result | Training convention prediction | Result |
|---|---:|---:|---:|---:|
| Member N alone | .420 | .17264 | .373 | .36929 |
| Masked N alone | .600 | .23713 | .533 | .62808 |
| Masked NP P alone | .260 | .17428 | .302 | .37840 |
| Joint held-library score | .784 | .78097 | .786 | .78190 |
| Masked joint score | .622 | .61107 | .626 | .60306 |
| Joint change from matched control | +.017 | +.01511 | +.005 | +.00022 |

The controls were original and common traversal respectively, re-evaluated inside each matched batch. Mean absolute forecast error was .11863 and .03450. The corresponding unchanged baselines were .20791 and .13375. Each set got five of six directions right, with event Brier .11873 and .14230. These correlated observations do not establish calibration. **For the three combined scores in the second test, no change was much better than my predictions**, .00284 mean error against .01061. I overestimated how much likelihood gains would survive the final fit.

Two other mistakes changed the direction of work.

- I gave an 80% chance that freezing catalogue scores would avoid at least half the observed member damage. [97.8% remained](../experiments/2026-12-11_discovery_origin-density.md). Freezing actual positions [prevented every member rank change](../experiments/2026-12-11_discovery_generated-order.md) and improved masked RR by .00956 vs my .0127. Overall +.00143, simultaneous [−.00081,+.00368].
- I expected 52 eligible same-formula answer pairs. The [actual 22](../experiments/2026-12-11_discovery_reciprocal-grade.md) came from 17 connected family components. The upper bound was 26. The writer assigned 21 correctly versus my 79% estimate, but got both individual choices right for 13. Removing candidate preference improved this to 15 and hurt ordering on nearby alternatives.

### Tests against competing answers

These are my preregistered forecasts on **839 reused development owners**, with whole acquisition libraries held out during the final fit. The weighted score gives members .85 and masked cases .15. The first three compare against Direct .781177, masked .60521. The matched control for 37868 is Direct with canonical writer likelihood .785819, masked .61204. Each arrow goes from prediction to result. A first means ranking the exact answer first among all candidates.

| Experiment | Weighted score or change | Masked score or change | Firsts among 31 answers supplied only by the writer |
|---|---:|---:|---:|
| [37838, compare same-formula candidates](../experiments/2026-12-11_discovery_rival-field.md) | .7850 → .78191 | .621 → .60691 | 2 → 0 |
| [37842, learn generated ordering](../experiments/2026-12-11_discovery_rival-order.md) | +.00310 → −.00897 | .626 → .55844 | 3 → 2 |
| [37863, fit corrections to Direct](../experiments/2026-12-11_discovery_rival-offset.md) | +.00100 → +.00050 | +.00667 → +.00332 | 1 → 0 |
| [37868, hide shared search offers in training](../experiments/2026-12-11_discovery_source-mask.md) | .779 → .76949 | No point forecast → .62648 | 4 → 3 |

The [answer-aware choice](../experiments/2026-12-11_discovery_rival-ceiling.md) between Direct and the writer offered +.02600 overall versus my +.034 prediction. I underestimated the corresponding opportunity among 94 masked NP cases, +.15781 versus +.065. The answer-aware choice cannot be served. Following the observable writer-only lead on 295 disagreements rescued 13 firsts but lost 195. Training with hidden offers lost 23 member firsts versus my prediction of eight, and gained one. Even setting all 31 writer-only answers to first after that intervention, with no further losses, would score at most .78321 against its .78582 control.

**What changes next.** The [margin audit](../experiments/2026-12-11_discovery_rival-pressure.md) rules out a single writer-only first through changing shared attention weights over the same partners within each formula, holding pair features, fitted slopes, Direct starting scores and formula totals fixed. The intervening model closed a median 3.2% of the deficit. A uniform bonus to writer-only candidates would sacrifice at least 21 correct member heads before the first strict rescue. A decision that replaces the inherited source penalty needs evidence measured on both alternatives, including the molecules that search never nominated. The 6/31 forecast above applies to that full reader. Report member firsts lost alongside writer wins.

### How much do six new firsts buy?

Under the fixed 839-owner mix, taking one masked answer from zero credit to first is worth .15 / 235 = .000638. Moving one member from first to second costs .85 × .5 / 604 = .000704. Six perfect rescues can therefore pay for at most five such member drops, with everything else fixed. Raising masked RR from .60521 to my .650 forecast needs 10.53 units of reciprocal rank. Even six zero-to-first rescues leave **at least 4.53 units** to recover from other rankings. Perfecting all 31 writer-only answers from their current .12887 would add only .01724 overall. These are development weights, and the public split is unknown.

Reproduce both versions of the public forecast and the traversal error calculations from the pinned aggregates without a new grade.

```sh
.venv/bin/python -m scripts.discovery.model_forecast
.venv/bin/python -m scripts.discovery.prediction_check
```
