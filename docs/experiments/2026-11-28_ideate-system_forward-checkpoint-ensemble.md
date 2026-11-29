---
date: 2026-11-28
line: ideate-system
arm: forward-checkpoint-ensemble
status: completed
result: 'Fixed five stock-recipe Forward checkpoints raise locked W1 same-formula MRR@25 .45740→.48225, +.02485 [.01194,.03794]; 85 first gains and 48 losses. Held subset +.01629 [.00341,.02882]. No matching H1/NP500 scores for the four endpoints.'
topics: forward-model, eval-protocol, instrument-shift
---

## 2026-11-28 · Predictions before ranking the five matched checkpoints

Use the stock Forward-v4 score and four stock-recipe 75% V4 endpoints from jobs 29999–30002 on the identical 1,181 W1 same-formula bags. Check source and model receipts and literal geometry before comparing. The 75% endpoints use overlapping complements of the corpus. An arithmetic average of logits tests geometric pooling of checkpoint likelihoods. Three outcomes could lower gain: shared training data, lower calibration or training-data coverage in each 75% endpoint, and common specification error under the same physical fragment law. This test targets the Forward score alone and adds no learned weights.

Register the fixed ensemble of all five and all 31 nonempty subsets. Select the best subset only on four of five held family folds, then rank the untouched fifth. Pooled W1 preference may choose a subset for external H1/NP500 transfer only if all five matching physical score tapes exist. Use the signed same-formula owner roster, exact keys, expected ties and paired family bootstrap. Count gained and lost top-one decisions. Keep the fixed all-five test primary. Declare promotion only when the fixed W1 gain exceeds +.010 and its lower interval is above zero. Report the family-held subset result separately and the source support for external reads. Do not substitute another checkpoint for a missing panel.

Predict fixed five gains at least +.003 W1 (P=.55) but fails the joint +.010 and positive lower gate (P=.75); the family-held subset beats fixed five by less than .005 (P=.70). Estimate 2–20 CPU-s and .2–.8 GiB, floor half a second for digest-checked tape projections plus the 31 rank reductions. No additional fit or inference job.

### Family identifier correction

The first comparison used the five-valued archive `fold_family` assignment as though it were a molecular family ID. This produced only three nonempty assigned folds and an invalid small-cluster bootstrap. Hold by a deterministic hash of the archive `family` identifier and resample that identifier. Leave all five raw checkpoint scores and the formula-cluster sensitivity unchanged.

## 2026-11-28 · Locked W1 result

All four releases match the signed 132,312 literal drawing rows and 327,674 candidate-acquisition terms. The stock baseline reproduces .45739603121872124. Resample 1,020 molecular families among 1,181 competitive owners. The same-direction formula-block sensitivity for all five is [.01215,.03730]. Rows average FP64-converted raw log-likelihoods before key deduplication and exact expected ties.

| Frozen score | MRR@25 | Δ vs stock [95% family interval] | Truth-first gains / losses |
| --- | ---: | ---: | ---: |
| Stock | .45740 | .00000 | 0 / 0 |
| 75% endpoint 0 | .43634 | −.02105 [−.03613,−.00600] | 65 / 93 |
| 75% endpoint 1 | .43555 | −.02185 [−.03731,−.00529] | 77 / 106 |
| 75% endpoint 2 | .45051 | −.00689 [−.02273,+.00902] | 92 / 101 |
| 75% endpoint 3 | .44357 | −.01382 [−.02993,+.00258] | 91 / 104 |
| Four 75% endpoints | .47751 | +.02011 [+.00530,+.03509] | 96 / 65 |
| Stock plus all four | **.48225** | **+.02485 [+.01194,+.03794]** | **85 / 48** |
| Best subset selected on training families | .47368 | +.01629 [+.00341,+.02882] | 73 / 55 |

The all-five arm passes the W1 gate. The best hindsight subset of all W1 is also all five. Choosing on training families yields three to five checkpoints across the five folds and loses .00856 [−.01496,−.00242] versus the fixed all-five choice. The majority of gains emerge from averaging individually weaker models. This is evidence of complementary checkpoint errors under the same scoring law. It does not distinguish optimizer randomness from differences in their training complements. The registered gain and subset forecasts held. The forecast that the W1 gate would fail missed.

The locked H1 K128 and NP500 K128 same-formula stock scores are .26429 (126 bags) and .61737 (475). The four exact checkpoint hashes are present in the W1 score releases and preparation artifacts. No corresponding matched H1/NP500 outputs for all four were found. The stock and different Forward-v3 continuation tapes cannot substitute. H1/NP500 ensemble deltas therefore remain unmeasured. W1 is conditional on same-formula competitive reach and does not establish a served MRR gain or pass SwapGuard.

**T4 cost.** Freeze one candidate/acquisition geometry, cache the peak and input preparation once, accumulate one score vector, and stream the five checkpoints sequentially. The decoder/model portion is five passes, **4× one-pass inference added**. The archived 24-query physical T4 procedures took 106.66–161.92 s inside Forward inference. Five passes with the recorded non-inference overhead paid once price 545.99–821.22 s per such shard versus 119.35–173.54 s for one. Repeating all overhead gives 596.75–867.70 s. The four-extra-checkpoint package grows by 118.36 MiB before any export compression. Streaming avoids retaining five model states in VRAM. These are arithmetic projections on the exact physical fixture, without timing an ensemble. For a full release, budget unchanged work plus five repeated Forward passes; the fixture does not identify the hidden candidate workload. A four-endpoint variant would cost four passes and measures +.02011 W1. The scalar gain does not establish how to ensemble the per-peak CasReadout representation. Its packaged score and the Stage-2 response require separate paired composition and T4 timing reads.

The corrected CPU job 30022 used .79 scoped CPU-s and reproduced the formula sensitivity. [Projection and held selector](../../data/tmp/ideate_system_20261128/forward_checkpoint_ensemble.py) · [Input hashes and paired metrics](../../data/tmp/ideate_system_20261128/forward-checkpoint-ensemble.json) · [Physical fixture and cost arithmetic](../../data/tmp/ideate_system_20261128/forward-ensemble-t4-cost.json)

Failure locus: none
