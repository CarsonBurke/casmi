---
date: 2026-12-11
line: v35
arm: acquisition-pool
status: completed
result: "Synthetic joint likelihood on 4,096 held owners gives .68914 nat vs 1.20182 independent and .80157 calibrated mean. Seven-to-one repeats raise top-1 from .67969 to .72461. Exact copies add zero information. No real V35 read."
topics: likelihood-q, training-recipe, forward-model, eval-protocol
code: scripts/v35/acquisition_pool.py
---

## 2026-12-11 · How much evidence does a second acquisition add?

[Scan order](2026-12-11_v35_scan-order.md) found that averaging signed V34 potentials before ranking improves conditional RR25 by .04726 versus one uniform acquisition on a fixed development slate. This says little about the scale of a joint log likelihood. [Replicate noise](2026-12-11_v35_replicate-noise.md) found a 91.95% persistent residual second moment among selected linked ions. That is a different unit of analysis and supplies no numerical parameter here. [Scan evidence fusion](../ideas/scan-evidence-fusion.md) and [V33](2026-12-11_v33_scan-fusion.md) examine reconstruction and peak selection. The [V35 readout](../../scripts/v35/live_reader.py) produces a complete scan-major vector per arm, then averages. Record search found no conditional joint likelihood test on this interface. Question whether one can recover the full likelihood of these score contrasts under a specified error mechanism and exhibit a setting where treating repeated acquisitions as independent miscalibrates the owner and harms order.

### 2026-12-11 · Synthetic protocol

No measured owner, trained asset, proposal, prior, fixed blend, competition input or protected data. Synthetic only, CPU only. Keep every acquisition and complete distinct-drawing axis in the native [grid projection](../../src/casmi/v35/grid.py) before its mean. Check repeated slots, interleaved owners, sparse scans and zero-acquisition abstention. Treat repeated acquisition IDs or identical packed physical payloads as one observation per owner, preserving their mapping. Reject inconsistent repeated observations. A genuine new measurement at the same dose earns only its conditional contribution. A channel is measured domain, adduct and signed charge, with dose given by the full sorted positive CE set. A stepped scan remains a single observation. Unknown energy forms one setting per channel. No partially shared CE model here.

For K distinct drawings, remove each scan's mean over drawings. Let P = I − 11ᵀ/K. Given the true drawing y, the centered scores X have mean μ times P[:,y] for every scan. Independent Gaussian effects before centering occur at four levels, owner, owner-channel, owner-channel-dose and unique recording. The resulting covariance is C ⊗ P, with C[i,j] the sum of variances for shared effects. Learn μ from centered positive scores and the four covariance moments from labeled synthetic training owners only, weighting owners equally within each available moment. Fit monotone nonnegative cumulative variances by weighted least squares. Fail for missing contrasts or unidentifiable independent noise. For inference, use μ Xᵀ C⁻¹1 up to a common offset. Prove equality against full dense joint likelihood in K−1 independent coordinates and compare weights to a dense solve. No learned action or input changes to the frozen worker.

Use disjoint synthetic training and readout batches with 1,024 owners per layout in each, K=6, μ=2 and variances .25, .50, .75, .50. Layouts are a single scan, four channels, two channels × two doses × two recordings, and seven recordings sharing a channel and dose plus one on a second channel. Compare the fitted joint model, the generating likelihood, independent marginal products, marginal mean and a scalar-calibrated mean learned on the same training mix. Report owner log loss, Brier score, accuracy and calibration diagnostics. Expect fitted joint log loss within .01 nat of the generating likelihood and >.05 nat below independence in the unbalanced repeat group. Expect >.02 accuracy improvement there over the mean. These check a synthetic mechanism. They cannot estimate actual V35 score correlation, achieved performance or generalization.

One synthetic pytest file under cpujob, 2 CPUs, 3G cap, 43s limit, zero GPU. Lower bound imports and one 8,192-owner pass through small arrays ~2 CPU-s and .55 GiB RSS. Forecast 3–12 CPU-s (.0034 CPU-h), .95 GiB RSS and .60 GiB anonymous. A second admission on the same budget covers fixture corrections if needed. No persistent measurements.

### 2026-12-11 · Synthetic fixture correction

37718 passed eight of nine tests including the dense likelihood and calibration checks. The native adapter fixture skipped the serving planner. Concatenating an untyped empty acquisition list in the lower-level block generator changed all scan IDs to floats and the native grid rejected them. Use the same serving.plan path as LiveReader including its integer normalization. Add an independent explicit pair sum on an unbalanced owner to test moment fitting. Unchanged model and synthetic comparison, second admission within the registered budget. 1.42 process CPU-s through calibration and .708 GiB RSS at measurement, .40 GB queue peak anonymous.

### 2026-12-11 · Synthetic joint read

37723 passed all ten [tests](../../tests/test_v35_acquisition_pool.py). The adapter uses `serving.plan`, `grid.project` and synthetic CPU `live_model.score` outputs before averaging. `score_block` returns one selected arm in original block slot order. A repeated drawing shares the same result, a zero-peak acquisition can carry global evidence and an owner without acquisitions gets NaN and zero information. Partial rosters, misaligned axes and contradictory duplicates fail. Identical retained precursor and aligned mass and weight arrays within an owner count once even under a new identity. This conservative rule can collapse physically different recordings with identical retained bytes. The caller supplies stable acquisition IDs. We verified identical outputs, information and training fit under exact copies.

On the centered candidate subspace P acts as the identity. Expanding the Gaussian quadratic form, the cross term for y is μ times column y of X dotted with C⁻¹1. The squared template depends on y only through the constant 1−1/K. Thus the cross term alone gives all log likelihood differences conditional on a present answer. The expected true versus rival advantage for K > 1 is μ²1ᵀC⁻¹1. Within one setting of size n each unique record starts at precision 1/(noise + n × dose variance). Divide by one plus channel variance times the sum of these precisions within its channel, then by one plus owner variance times the new sum over all records. This is three nested rank-one updates, linear after grouping. Dense Gaussian likelihood in K−1 coordinates with a pseudoinverse for exact copies and a separate dense covariance solve for unique scans agree in every fixture. At the generating parameters n genuine same-setting records give 4/(1.5 + .5/n) expected advantage, bounded by 2.667, while independence credits 2n.

The 4,096 training owners gave μ = 1.97911, cumulative variance increments .24913, .47931, .73937 and .50943. The comparison mean fit one global logit slope of 1.71526 on these owners. Product and uncalibrated mean use the fitted single-scan slope. Held metrics use natural logs, summed multiclass Brier score, top-choice confidence and ten equal-width bins for expected calibration error. Synthetic labels are uniform by design.

| 4,096 held owners | Log loss | Brier | Top-1 | Confidence | Calibration error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitted joint | .689136 | .344682 | .745605 | .752545 | .012650 |
| Generating joint | .689139 | .344698 | .745117 | .751960 | .012740 |
| Independent product | 1.201821 | .405298 | .734375 | .843480 | .109105 |
| Mean | .886926 | .426638 | .734375 | .560239 | .174136 |
| Calibrated mean | .801566 | .381310 | .734375 | .725405 | .023051 |

| Layout, 1,024 each | Joint loss | Generating loss | Independent loss | Mean loss | Calibrated mean loss | Joint top-1 | Mean top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 1.129900 | 1.129873 | 1.129900 | 1.129900 | 1.285253 | .583008 | .583008 |
| Four channels | .416497 | .416489 | .440789 | .729141 | .496809 | .843750 | .843750 |
| Balanced repeats | .462811 | .462944 | .780348 | .741814 | .526730 | .831055 | .831055 |
| Seven plus one | .747335 | .747250 | 2.456249 | .946849 | .897473 | .724609 | .679688 |

All three predictions held. With symmetric acquisition counts, joint precision is constant across records so logit scaling affects confidence alone. With seven recordings from one channel and one from another, the independent product gives the first channel seven times the influence. Joint precision discounts its shared errors and improves top-1 by .04492. Mean confidence there is .55216 for the uncalibrated average, .94001 for independence and .74262 for joint pooling. The tiny difference from generating log loss is sampling variation. Assumptions include an exchangeable drawing axis, equal signal across conditions, nested residual dependence and complete present answers. Testing actual deployment would require separately authorized training-only data and out-of-owner calibration. The synthetic generator establishes no real score advantage. The frozen reader remains unchanged.

Reproduce with `scripts/host/cpujob --mem 3G --threads 2 --time-limit 43s --name v35-acquisition-pool -- env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q -s tests/test_v35_acquisition_pool.py`. Process through calibration used 1.485 CPU-s, .707 GiB RSS and the queue reported .39 GB anonymous, .46 GB including pages, zero GPU. Script SHA-256 `56066cb182af0a5d3fa1dad55b43578ac08cc79462a175336721fc61d47836bb`, tests `de940abb759622d01c42b18a1ddc61b0dd888e3e5a6e683bfb208409d081913f`. No artifacts retained.
