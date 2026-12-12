---
date: 2026-12-11
line: v35
arm: likelihood-proxy
status: completed
result: "37873 on 3,105 hidden shared offers. V34 physical ridge reduces squared ll_E error 75.73% [73.17,77.97], preserves 83.91% [82.95,84.86] of same-formula order and just 41/328 hidden likelihood leaders. No identity labels."
topics: eval-protocol, forward-model, shortlist, prior-shift
code: scripts/v35/likelihood_proxy.py
scratch: data/tmp/v35_likelihood_proxy_20261211/
---

## 2026-12-11: likelihood-proxy (v35)

### 2026-12-11 · Registration before reading

[37677](2026-12-11_discovery_c3-margins.md) identified missing upstream likelihood on writer-only keys. Searches for ll_E, likelihood-proxy, writer imputation and slate-drawings found [the prior projection](2026-12-11_v34_slate-prior.md), [physical projection](2026-12-11_v34_slate-physics.md), [36962 literal audit](2026-12-11_v34_slate-drawings.md), [v32 E architecture](2026-12-11_v32_e-grid-same-formula.md) and [Direct reconstruction](2026-12-11_discovery_direct-issue.md), no equivalent hiding assay. The archived v31_prior_head_and_loco.py writes ll_E from the first six terms. The first three select raw E according to acquisition / mass class and the others adjust for Forward max and adduct subsets. E is learned over a larger slate including inverse retrieval. Direct separately reads raw log_L_E. Test the two targets and the underlying v8 Forward summary as a diagnostic. Keep their scales distinct.

On the fixed 845-owner 34,615-slot candidate projection, verify the corrected V34 model, selected search spelling and engine keys, acquisition means, prior and seven public inverse channels. Use prediction-only inputs. No answer labels, judge files, ancestry, estimates of score against truth, private or reserved inputs, or changes to issued artefacts. OOF ll_E is itself a calibrated model output. Only use this value or raw E as a target and as an anchor on visible search keys. Exclude all ranks, gaps, writer traces, route, generated flag, priors, Direct score, key, spelling and formula as predictors. Use those proposal distinctions only to define and audit support.

Primary hiding assay conceals all 3,105 shared search and V5 offers throughout, fits coefficients on search-only keys outside each held owner fold, and anchors the scale with observed search-only values on that owner. Hold out owners by stable ordinal modulo five. Separately hide each known candidate once, randomly balanced within owners over five fixed shards, to measure performance on search-only generated and catalogue candidates. Within each read, leave the hidden keys and held owners out of coefficient fitting. Retain exhaustion of anchors explicitly. Reuse all V34 physical inputs, even on hidden slots, as they would be available at imputation. Compare the visible mean, calibrated raw likelihood, calibrated V34 physical channels, inverse alone and their joint control. Use fixed standardized within-owner ridge with a local residual correction for the joint control. No model selection. Save a prediction-only control for actual writer-only support using all visible search anchors, separate from the measured hiding assays.

Report MAE, RMSE, bias, explained error relative to the visible mean, within-owner ordering against visible keys and same-formula rivals, and effects on the top likelihood decision. Split shared read by catalogue, generated, same spelling, alternate spelling, canonical or raw aliases. A shared key receives the search drawing. Only identical spelling directly tests the writer's original representation. Count exact writer spellings and cite 36962 for graph equivalence. Include owner resampling uncertainty on the primary error contrast. Predict physical-only fails to halve squared error vs visible mean on shared keys and preserves <80% of their order against visible same-formula rivals. Require both thresholds for a viable approximate stand-in on observed support. Even a positive result cannot identify error on structurally missing offers.

CPU only via cpujob. Schema check on authenticated upstream Forward and prior projection, one CPU/1G/14s, floor one digest pass and interpreter .1 CPU-s/.07 GiB, estimate .2–2 CPU-s (.0006 CPU-h), .22 GiB RSS. Synthetic checks one CPU/2G/25s, import floor .8 CPU-s/.25 GiB, estimate 1–6 CPU-s (.0017 CPU-h), .65 GiB RSS. One full read 2 CPUs/3G/55s, zero GPU. Cost floor 2 CPU-s/.45 GiB to authenticate projections, join selected keys and reduce within-owner comparisons. Forecast 5–30 CPU-s (.0084 CPU-h), 1.35 GiB RSS. Keep a bounded report and numerical imputation controls only.

### 2026-12-11 · Schema and fixed specification

37859 verified the v8 and Part-5 schemas, .253 CPU-s/.105 GiB RSS. The v8 file has a raw key and owner ID without atom order. Both nominal-domain and blended-domain sums exist. Check both against the acquisition sum underlying the issued average. Bind selected literal spellings from the engine assembly to the signed 36962 audit, with no new graph parses. Distinguish a literal match from matching upstream packed atom tensors, which these projections cannot certify.

Center each feature and target at the mean over visible owner anchors. Fit standardized ridge with penalty .01 times the training row count and report the V34 physical head as primary. Use signed raw, conditional and shared model predictions, scan means of observed likelihood, unmatched probability and smooth log mass, and sum and maximum Forward likelihood. Controls use raw alone, seven archived inverse channels, joint features, and joint with two local residual slopes for raw and retrieval shrunk by four standardized observations. Resample represented owners 4,096 times on fixed out-of-fold predictions for paired squared-error gain and same-formula concordance. Rank compares each hidden key to all visible same-owner keys, ignoring true ties and half-crediting predicted ties. Count preservation of any old likelihood leader after replacing a hidden block. Include whether the old leader was hidden. No alternate writer spelling is physically re-evaluated. Use [readout](../../scripts/v35/likelihood_proxy_read.py) and [fixture checks](../../tests/test_v35_likelihood_proxy.py).

### 2026-12-11 · Read and verification plan

37872 passed six synthetic tests, including response masking, held-owner exclusion, rank-independent partitioning and fractional leader credit. 37873 ran python -m scripts.v35.likelihood_proxy_read in 2.575 CPU-s, .877 GiB RSS and .633 GiB sampled anonymous. Preserved 21,125 search-only, 3,105 shared and 10,385 writer-only keys. Every owner had exactly 25 exclusive anchors. The physical control exceeded both thresholds in the approximate substitution test, contrary to prediction. Before closing verify saved source and array digests, every writer-only index against the prior channel, finite output shapes, and exact report counts. One CPU/1G/14s under cpujob. Floor one digest and import .08 CPU-s/.04 GiB, estimate .15–1.5 CPU-s (.00042 CPU-h), .12 GiB RSS, no GPU.

### 2026-12-11 · Prediction and order preservation

Of 845 development owners, 692 have a hidden shared key. The other 153 still contribute visible training anchors. The following are errors against archived ll_E. Gain is one minus the ratio of total squared error to that of the visible mean. Same formula compares each hidden key only against visible same-formula keys. Near compares all hidden versus visible pairs, across formulas, with absolute original ll_E difference greater than zero and at most one model unit. All comparisons are within owner.

| Control | MAE | RMSE | Gain | Same formula | Near | Hidden leader credit |
|---|---:|---:|---:|---:|---:|---:|
| Visible mean | 2.377 | 3.356 | 0 | .6630 | .5744 | 1 / 328 |
| Calibrated raw V34 | 1.759 | 2.451 | .4665 | .7740 | .6365 | 23 / 328 |
| Physical | 1.248 | 1.653 | .7573 | .8391 | .6680 | 41 / 328 |
| Inverse | 1.943 | 2.745 | .3309 | .7391 | .6107 | 27.1 / 328 |
| Joint | 1.208 | 1.599 | .7730 | .8438 | .6670 | 43 / 328 |
| Joint with local slopes | 1.071 | 1.467 | .8090 | .8547 | .6858 | 48 / 328 |

Physical preserved 60,896/72,573 same-formula pairs, 17,576/26,310 near pairs and 84.49% of all 77,585 non-tied pairs. Its mean absolute displacement among visible rivals was 3.88 positions. Fixed-prediction owner bootstrap 95% intervals were [.7317,.7797] for squared error gain and [.8295,.8486] for same-formula preservation. The corresponding local joint values were [.7878,.8284] and [.8458,.8635]. These intervals condition on the reused slate, available models and fitted coefficients.

For the leader test, replace all shared ll_E values on an owner at once, leaving all 25 search-exclusive values untouched. Credit is the fraction of resulting top ties that also attained the old maximum. The physical control preserved 370/692 overall. On the 328 owners where at least one old maximum was hidden, it preserved 41/328 (12.5%). These are likelihood leaders among the retained search keys. No correctness signal or full search prior entered that test. Against raw log_L_E separately, physical MAE was 1.596, RMSE 2.083, gain .7871, same-formula preservation .8491 and hidden leader credit 46/332.

| Physical ll_E reading | Keys | Estimate minus old | MAE | RMSE | Same formula |
|---|---:|---:|---:|---:|---:|
| Shared generated | 1,270 | −.703 | 1.406 | 1.775 | .8531 |
| Shared catalogue | 1,835 | −.036 | 1.139 | 1.563 | .8290 |
| Shared identical writer spelling | 1,229 | −.716 | 1.402 | 1.776 | .8527 |
| Shared alternate spelling | 1,876 | −.041 | 1.148 | 1.568 | .8299 |
| Generated search-only, random fifth | 8,032 | −.088 | .767 | 1.020 | .8353 |
| Catalogue search-only, random fifth | 13,093 | +.113 | .764 | 1.045 | .8352 |

Each search-only row was hidden once, with remaining search keys including shared ones available as anchors. Over all 24,230 random holds, MAE was .811 and same-formula preservation .8358. The 263 raw-to-canonical key changes had .803 MAE, and the 18 keys with multiple raw alternatives had .747. These counts cannot explain the remaining discrepancies.

The selected original search spelling matches the physical projection on all 24,230 keys with upstream scores. The same writer spelling is a stricter overlap criterion and correlates with generation route. [36962](2026-12-11_v34_slate-drawings.md) showed that 1,801 of the other 1,876 shared offers were equivalent stereo-free graphs, 68 represented different drawings and seven lacked a writer graph. Their V34 inputs use the search representative. The reported prediction errors do not evaluate those alternate writer graphs. Even on the 1,229 identical spellings the uncalibrated V34 acquisition sum differed from nominal-domain v8 by .956 MAE. Across 24,230 common keys, none matched exactly, 292 were within .01, MAE was 1.051 and same-formula concordance .7507. Against domain-blended v8 the corresponding counts were zero and 254, MAE 1.102 and concordance .7422. Matching by raw key and selected spelling does not reconstruct v8 packed atom order, the larger E rival slate or its scoring context.

**Decision.** Keep the physical control as an approximate evidence feature. Its calibrated predictions lose most hidden likelihood leaders. Applying them as if they were measured upstream scores would carry a systematic disadvantage on generated shared keys. Support also shifts on the real 10,385 missing offers. Raw V34 scores fall below the minimum visible search value on 40.73% of them, and the physical ll_E prediction falls below the measured minimum on 38.57%. No observed error bound extends to these keys. The study leaves the source indicator and the effect on identification unresolved.

37876 verified both source copies by digest, all writer-only slots and finite predictions, .127 CPU-s/.076 GiB RSS. [Report](../../data/tmp/v35_likelihood_proxy_20261211/report.json) SHA-256 `41c3553d40382dd75b3f633b4eee1aceec9fc37818c85e9aa1f6ffbefd3a1474` contains fold coefficients and source pins. [Control](../../data/tmp/v35_likelihood_proxy_20261211/writer.npz) SHA-256 `f59162c937d63a70b64067528f57d3d29a3ab6789dfd5e2fb2e9afcf36096e85` stores zero-based Direct slot, then arrays mean, raw, physical, inverse, joint and adapted, each 10,385 rows by two columns ordered ll_E and log_L_E. This separate application keeps all known search anchors visible, with slopes still fitted outside each owner fold. No grade, promotion or change to the original scores.
