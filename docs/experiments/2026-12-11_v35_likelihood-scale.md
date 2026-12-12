---
date: 2026-12-11
line: v35
arm: likelihood-scale
status: completed
result: "13,730 fit vs 2,053 Direct scans. Median raw gaps 2.3734 vs .03166, shared conditional intensity mean 1.348 vs .0347 with local sensitivity .663 vs .653. Reproduced 34,615 complete Direct scores exactly."
topics: forward-model, eval-protocol, likelihood-q, instrument-shift, shortlist
code: scripts/v35/likelihood_scale.py
scratch: data/tmp/v35_likelihood_scale_20261211/
---

## 2026-12-11 · Why do the physical gaps collapse on Direct?

The [difficulty census](2026-12-11_v35_difficulty.md) found median raw winner gap 2.3735 nats over 13,730 training scans with ≥4 candidates, 2.3535 on 2,998 internal measurements and .032 on the 2,053 development scans. [Nomination](2026-12-11_v34_nomination.md) fits measured slates conditioned on acquisition and molecular formula and then issues scores on the Direct roster. [Instrument repair](2026-12-11_v34_domain-transfer.md) restored the missing domain IDs. Search found no algebraic score-scale check across these inputs.

Use fit folds 1–4 and anonymous Direct acquisitions only. No internal zero-fold read, answer file, old rank or label joins, fitting, thresholds, grade or protected data. Verify the same FoldA configuration and physical axes for every term. Check the raw and complete nomination units, fit-only RMS values, frozen coefficients, and recover signed complete deployment scores on 34,615 slots. The raw score should equal the observed weighted log mixture plus .2 times the smoothed log matched probability. Primary contrast raw first minus second on the same scan, keeping widths ≥4. Secondary first vs middle and second vs third, profile positive timsTOF 40 eV near acquisition support, charge, observed energy and candidate precursor ppm. Isolate the contribution of selected shared intensity at fixed matched probability, the common probability of any explained ion, the Gaussian density term, one-sided support, other measured centroids outside that projection, and explicit absence. Do this by the log-mixture divided difference and check the residual. Compare local raw intensity derivative (posterior × observed weight) and nomination contribution of learned intensity coordinates. Separate the effects of peak selection and slate order with measurements on already-issued arrays. Report conditional on ranked candidates and make no causal claim about selection.

Predict matching units to <1e−5 across all observations. Common-support gradients per unit log intensity should differ by less than 3× on comparable timsTOF sources. Expect the large difference among leaders to exceed that between runners-up, and to persist within the near-precursor slice. This would implicate information in the normalized intensity contrasts or unmatched peaks. A large non-reconciling residual, mismatched preprocessing, or missed mass support instead requires correcting the scorer before training. No leaderboard extrapolation.

CPU-only via cpujob. Tiny fixtures 2 CPUs, 2G, 28s, minimum .6 CPU-s/.25 GiB with imports, expected 2–7 CPU-s/.6 GiB. One signed observation pass for the fit and transfer grids (6.40M + 3.25M peak rows), output aggregation and exact scales. Minimum ~5 CPU-s/.9 GiB given 37044 and 37069, estimated 9–24 CPU-s (.0067 CPU-h), 1.6 GiB RSS, 2 CPUs, 3G, 58s. Use bounded geometry chunks and calibration reductions. Only a signed aggregate report in scratch.

## 2026-12-11 · Accounting on the frozen measurements

CPU 37297 ran `python -m scripts.v35.likelihood_scale_read`. The [aggregate](../../data/tmp/v35_likelihood_scale_20261211/report.json) SHA256 is `e81bff8164650cb947d1e9bf283d27d43c4b8baedbab2ea05a32c079eea2ce37`. The process used 8.162 CPU-s, 1.035 GiB peak RSS, .697 GiB sampled anonymous peak, 7.855 CPU-s in the measured scope and zero GPU. CPU 37320 passed all ten arithmetic, axis and attribution fixtures.

**Score units.** The fit and corrected Direct receipts bind the same FoldA weights, physics configuration, extraction source and channels. In `joint_forward_pairformer.py` the denoised, square-root intensity weights are normalized over the measured scan. Raw Forward uses their weighted mean of log signal-plus-noise densities and an explicit .2 log penalty on smoothed matched mass. This is a per-scan composite score. Each extra ion or scan does not multiply the exposure. For M = 1 − unmatched probability, the smoothed log is log((M + exp(−6))/(1 + exp(−6))). Across 139,808 fit and 84,107 Direct measurements, the largest raw identity discrepancy was 4.77e−7 and the inverted mass discrepancy was 1.14e−7.

The complete model in `nomination_model.py` adds the **unscaled** raw score to a learned correction. The 108 correction inputs are centered within each acquisition, divided by a training-only RMS weighting each acquisition equally, and clipped at ±8. The raw coordinate RMS over every width was 2.109 on fit and 1.665 on Direct. I reproduced every saved fit scale with zero difference. Averaging the same complete scores over each candidate's scans recovered all 34,615 archived `nomd_complete` scores with max absolute error zero. There is no missing factor due to feature scale, peak count or pooling here.

**Same-scan contrast.** Compare raw winner minus runner-up at width ≥4. For each selected common peak, write L for log mixture, t for signal posterior and p for the matched pre-Gaussian probability. L + log t recovers the gated log signal. Split its difference into log(p/M), log M, and the remaining effective Gaussian density, since the gate is common. Multiply each part by the observed weight and the log-mixture divided difference, ΔL / Δ(L + log t). The resulting signed means add to the observed gap. This is conditioning an individual event on mass matched anywhere. Overlapping peak windows need not partition that mass.

| Mean raw winner minus runner-up | Fit 13,730 | Direct 2,053 |
|---|---:|---:|
| Conditional intensity on common support | 1.34767 | .03466 |
| Probability of any match in common peaks | .54750 | .01997 |
| Effective Gaussian mass alignment | .01833 | .00162 |
| Support on only one side | .34560 | .01442 |
| Other selected peaks and numerical residual | .00100 | .00097 |
| Outside the selected 48-peak projection | .10214 | .00628 |
| Explicit absence term | .16343 | .00655 |
| Total mean | 2.52568 | .08447 |
| Total median | 2.37341 | .03166 |

The selected common support carries .690 vs .686 of the weight. Its derivative with respect to a local log signal change, summed weight × posterior, is .663 vs .653. This holds the other signals fixed before simplex normalization. The mean sum of absolute conditional intensity contributions drops from 1.709 to .342, then their signed reinforcement (signed sum divided by absolute sum over all measurements) falls from .789 to .101. Winner/runner-up matched probabilities average .812/.430 vs .704/.694. The Direct runner-up often explains nearly as much total mass, and opposing per-ion evidence cancels more. At these same fixed pairs the learned correction's relative intensity block contributes +7.694 vs +.207 to mean complete margins of 14.698 vs .434. The means for second vs third raw score were .939 vs .056, and for first vs middle 4.072 vs 1.040.

**Acquisition controls.** The 1,975 Direct contrasts with both candidates within 10 ppm of recorded precursor had median .03121. The 1,955 with the same neutral mass within 1e−7 Da had .03057. At positive singly charged timsTOF 20/40/60 eV the fit medians were 3.791/2.657/1.661 vs .02693/.02550/.02276. Restricting further to single nominal 40±.1 eV, precursor m/z 275–360 and both candidates within 10 ppm gave 3,470 vs 149 measurements, median 2.639 vs .02378. Selected intensity sensitivity was .706 vs .724 and matched mass .808/.383 vs .794/.790. These compare nominal settings before the learned mass and instrument CE transform.

This is an acquisition-weighted diagnostic conditional on the two leading raw candidates. No score was judged against labels. A global multiplier cannot restore directional agreement between peaks or create missing mass differences. A more relevant training contrast would include rivals within the same precursor window that already have high matched mass and competitive conditional intensity. These reads do not establish that candidate selection is the only difference, nor that any score change improves leaderboard performance.

## 2026-12-11 · Additional sensitivity check, predeclared before perturbation

The local derivative above holds every other ion fixed. The [replicate-noise](2026-12-11_v35_replicate-noise.md) and [pooled-terms](2026-12-11_v35_pooled-terms.md) records examine other predictors. Search found no derivative of complete choice with respect to changes in the same two candidates' relative predicted intensities.

Use the same top two fixed by raw, all widths ≥4. Vary their intensity contrast in the projected response only. On common observed ions with positive weight, unsaturated p and unclipped likelihood ratio, scale log p deviations from the pairwise log midpoint by 1±.001. Preserve each candidate's original subtotal over these peaks. Recompute signal posterior, likelihood ratio, normalized gain, intensity error, log density and global observed and raw increments. Preserve support, Gaussian alignment, absence, latent within-window attribution, the rest of each scan and all other rivals. Re-evaluate the full frozen choice function with its own context and clipping. This gives directional sensitivity to a change in the stored peak response, without assuming each centroid window has independent adjustable physical channels. Verify central finite differences against the analytic raw derivative and unit-test conservation, label swap, empty support and derivative convergence.

Expect smaller mean absolute response in Direct for both raw and complete, but a difference under 3× in their mean absolute derivatives divided by the mean absolute weighted perturbation. If the frozen readout is insensitive here, further global rescaling is unlikely to recover directional evidence. No outcome reads. CPUjob, 2 CPUs, 2G/28s for fixtures (.6 CPU-s, .25 GiB minimum, 2–7 CPU-s and .6 GiB RSS expected). Two blocked replays at fixed endpoints, 2 CPUs 3G/58s, ~6 CPU-s/.9 GiB minimum from the acquired per-pass cost, estimate 10–22 CPU-s (.0061 CPU-h) and 1.3 GiB RSS. Keep only the aggregate sensitivity report.

## 2026-12-11 · Measured sensitivity of the learned correction

37403 caught an out-of-range opponent index before the intended validation error. After validating axes first, 37407 passed all six [fixtures](../../tests/test_v35_likelihood_scale_gradient.py). 37409 ran [the sensitivity calculation](../../scripts/v35/likelihood_scale_gradient.py) at 8.583 CPU-s, 8.304 in scope, 1.062 GiB peak RSS and .532 GiB sampled anonymous. [Report](../../data/tmp/v35_likelihood_scale_20261211/gradient.json) SHA256 `41cf883953b6b6007b80d03e90ca29555f3caf22d2fcda2e5f3bba7c54441436`.

For each side, a peak's log intensity tangent is half its log ratio to the opponent, minus the side's own predicted probability weighted mean of those half ratios. This removes any change in the candidate's selected common mass. The raw derivative is the difference of the two sides' observed weight × posterior × tangent sums. On all pairs the largest error against the ±.001 central derivative was 7.69e−6. The complete readout reran its whole within-scan context and clipping at each perturbation. The budget below sums observed weight × absolute log tangent over both candidates. Normalized sensitivities divide the mean absolute derivative by the mean budget. Scans without at least two eligible shared ions contribute zero.

| Same raw leaders, fixed projected subtotals | Fit | Direct |
|---|---:|---:|
| Eligible scans | 13,710 / 13,730 | 1,948 / 2,053 |
| Mean weighted perturbation budget | 1.865 | .394 |
| Raw signed derivative | .882 | .0235 |
| Raw absolute derivative | .890 | .0780 |
| Raw normalized sensitivity | .477 | .198 |
| Complete signed derivative | 1.887 | .148 |
| Complete absolute derivative | 2.481 | .600 |
| Complete normalized sensitivity | 1.330 | 1.523 |
| Relative intensity correction, absolute derivative | 1.587 | .437 |

At the deployment endpoints the learned readout responds at least as strongly per unit of change on this path. The available perturbation itself is much smaller and yields evidence of mixed signs. Amplifying all differences would also amplify the opposing directions. Distinguishing real from spurious relative intensity differences on similarly competitive candidates is the untested part. These are response derivatives on a frozen candidate set. They do not assert that a normalized peak response can be realized exactly by a change to fragment logits, or that the leader deserves to win.
