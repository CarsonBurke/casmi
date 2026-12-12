---
date: 2026-12-11
line: v33
arm: response-forecast
status: completed
result: On 261 near training-side held pairs, shared-height forecast single .55364 vs flat .46169, paired +.09195 [.03720,.15071]. Of 48 net directions, −5 on the 94 one-end pairs with identical one-cut support.
topics: forward-model, neural-ranker, shortcut-leakage, eval-protocol
code: scripts/v33/response_forecast.py, scripts/v33/response_forecast_fit.py
scratch: data/tmp/v33_response_forecast_20261211/
---

## 2026-12-11 · Can a structural intensity forecast discriminate positional isomers?

The [paired response idea](../ideas/paired-spectrum-response.md) asks for signed predictions of spectral changes. The [direct reader](2026-12-11_v34_response.md) has a free ranking head. Here the ranking score must follow from predicted relative intensities. The [local reader](2026-12-11_v33_ion-direction.md) got .57341 single on 126 endpoint moves and .508 on the 94 with identical one-cut support. The [intensity audit](2026-12-11_v33_response-intensity.md) found query weight alone gave .66595 AUROC on query-relative signs but .50068 after orienting to X minus Y. The earlier [conditional height fit](2026-11-25_omni-np_v5-readout-intensity.md) used detached Forward states and no paired differences.

Use the [signed projection](2026-12-11_v33_response-inputs.md), [local edit descriptors](2026-12-11_v33_response-edit.md) and intensity targets on 16,850 pairs in global training fold 1 only. Fit on 13,646 pairs in local component folds 1–4. Reject targets outside that support and verify the 3,204 fold-zero rows by digest. No predictions from other models, presence, source, owner or companion observation enter the reader. Forecast from local paths 0–59, edit 0–19 and context mass ratio, log mass, defect, polarity and energy. Exclude cross-peak links, series, intensity and peak count from predictors. Require at least one supported path under each graph. This criterion is observable on a single scan. It does not require the held partner to contain the ion.

Fit two shared linear ridge regressions with penalty .01 of each column's weighted sum of squares. Weight eligible ions equally within each query and queries equally. Predict D, the log X-minus-Y intensity ratio, from differences of molecular features. Reverse the signed training ratio on t. Predict M, the two candidates' mean log height, from mean molecular features and mass context. Its training target is the query log height minus half the query-relative ratio. Center M and its target within scan to remove scale. Use the same centering for scoring, with observed log height from eight times q column 4. Average D times (observed minus M) over jointly supported query ions, divided by a common fit residual variance. This is the signed equal-variance Gaussian score with unknown scan offset removed. A scan with fewer than two supported ions abstains. Clipped targets, selective peak retention and correlated errors limit this approximation.

Primary contrast is single-query accuracy with half credit for ties on the 261 near held pairs against a flat-amplitude attack retaining all mass identities and graph information. Flat equals the average score under all permutations of measured intensities in that scan. Compare also no edit features, a deterministic fair sign flip per fit pair in D supervision, and zero midpoint. Verify that swapping the graphs reverses signs. Freeze margins before grading. Report strict both, assignment, ties and paired component bootstrap intervals with 4,096 draws, also on all held pairs, the 126 one-end moves and the 94 equal one-cut subset. Predict .53–.62 single on near, at least +.025 over flat, a smaller positive effect on moves and near chance for the sham. This is an adaptive training-side diagnostic. No reserved data or submission claim.

Run synthetic checks via cpujob 2 CPUs / 2G, estimated 2–7 CPU-s (.002 CPU-h), .5 GiB resident with an import floor of 1 CPU-s / .1 GiB. Then `python -m scripts.v33.response_forecast_fit` via cpujob 2 CPUs / 4G. Minimum one hash and sparse scan of 1.36 GB of mapped inputs, overlapping Gram matrices for about 278k or fewer eligible rows, a small dense solve and a single pass over about 280k held peaks. Approximately 34 GFLOP or less in the Gram matrices, 4–7 CPU-s with imports and .7 GiB minimum resident. Forecast 10–35 CPU-s (.010 CPU-h), .8–1.3 GiB anonymous and 2–3 GiB RSS. Zero GPU. Keep parameters, margins, receipts and aggregate scores under the cited scratch directory.

### 2026-12-11 · Amplitude helps mostly where the candidates have different one-cut support or require another edit

36770 passed all four [fixtures](../../tests/test_v33_response_forecast.py) in .31 s, including held-feature poisoning, target isolation and exact enumeration of the flat control. 36772 fit [parameters](../../data/tmp/v33_response_forecast_20261211/parameters.npz) on 237,659 supported targets from 24,325 training scans. All 6,408 held decisions in every arm reversed exactly under graph exchange. The [frozen margins](../../data/tmp/v33_response_forecast_20261211/margins.npz) hash begins `526adb0187eb`. The [report](../../data/tmp/v33_response_forecast_20261211/report.json) records full hashes and intervals. Each table entry is a proportion. The interval is a paired component bootstrap for the difference in single-query accuracy.

| Local fold zero | Pairs | Single | Flat | Full minus flat [95%] | Both | Strict assignment | Tied directions |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 3,204 | .75546 | .25359 | +.50187 [.48454,.51880] | .57397 | .81617 | .00999 |
| Near | 261 | .55364 | .46169 | +.09195 [.03720,.15071] | .27969 | .55556 | .00766 |
| One end | 126 | .53175 | .47619 | +.05556 [−.02326,.13333] | .23016 | .54762 | .01587 |
| Equal one-cut support | 94 | .47606 | .50266 | −.02660 [−.11290,.05978] | .15957 | .46809 | .01596 |
| Other near | 135 | .57407 | .44815 | +.12593 [.04317,.20802] | .32593 | .56296 | 0 |

On near pairs single accuracy was .55843 without edits, .48467 under sham training and .57088 without the midpoint term. Full minus sham was +.06897 [.00994,.12689]. On the full panel the fitted midpoint hurt by .05532 [.04685,.06358] compared with zero midpoint. The sham reached .39685 there. One randomized training contrast can pick a systematic wrong orientation across many held pairs. Its bootstrap conditions on those fitted coefficients. Flat averages signed scores over intensity permutations and can be actively misleading when the fitted midpoint is informative. Its .25359 on all pairs makes the large contrast an estimate of sensitivity to the attack. It cannot be interpreted as the gain over chance or over a deployed scorer.

Of 48 net directions gained over flat on near pairs, 34 came outside one-end moves. Subtracting the equal-support subset after grading gives +19 on the other 32 moves and −5 on the 94 with identical one-cut support. This implementation learns structure-dependent intensity contrasts, but the hardest same-support cases remain unresolved. The earlier local reader still leads on near pairs (.67146) and the full panel (.94164). This test supplies no basis for a score override or a claim about competition performance.

36772 used 5.99 process CPU-s, 1.67 GiB peak RSS, .43 GiB peak anonymous and zero GPU. Hash checks and loading took .64 s, fitting .84 s, prediction including a second reversed pass .82 s and grading 1.63 s. The measured load was below forecast. Nested ridge fits reused Gram matrices and 512-scan blocks bounded their working memory.
