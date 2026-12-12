---
date: 2026-12-11
line: board
arm: loss-atlas
status: completed
result: "845 owners. Direct .78721, same-formula rank loss .13562 of .21279. Fitted v13 raw window .78051. Direct minus v13 on 97 masked NP −.25334 [−.33175,−.17318], on 141 masked Enveda +.06345 [.00388,.12315]."
topics: dev-panels, eval-protocol, architecture, neural-ranker
---

## 2026-12-11 · Macro loss accounting

[Old reach analysis](../../data/tmp/reach_vs_order_20261211/analyze.py), [the C2 mass correction](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) and [the choice study](2026-12-11_discovery_choice.md) left open which failures dominate total error, which v13 already solved, and which improvements would survive a common input convention. Measure a complete error budget and **gross** one-sided rescue, regression and residual on the entire exact roster. Control v32 historical drop-alt, new direct V5 rerank, its leave-library transfer and global calibration. References v13 original and raw mass-window emulation. Every miss counts. Reuse registered models, no new fits or endpoint selection. Report the extra 167 historical C3 views separately for v32. Their acquisition duplicates preclude pooling as independent owners.

For each ranked truth use all above and tied keys, group by formula and catalogue/generated channel relative to the best scoring truth. Share 1 − expected RR@25 by averaging marginal gains over all orders of removing the four competitor groups. Keep missing, dropped and proposed-but-unranked as separate costs. Report exact residual to 1, signed change, loss unique to one arm, maximum of already-issued answers as a diagnostic, family bootstrap for every primary cell, exposure and class sensitivity, including actual full search union vs the retained fusion slate. This is retrospective accounting. Rival deletion and a perfect choice between systems use labels, so neither is an implementable gain.

Expect >.10 exact lost after truth reaches the scorer, with within-formula catalogue ambiguity the largest single gross debit. Predict generated-vs-catalogue choice explains >.03 of exact loss, v13 rescues >.035 gross over direct against much smaller net difference, and direct still behind on masked questions. Ground formula, canonical key and source assignments in the scored rows as well as panel metadata. Keep unknown cases explicit. CIs condition on learned weights and this panel.

Run python -m scripts.discovery.loss_atlas under cpujob, 4G 2 CPUs 72s. Floor one projected 572,179-row census, one pass through cached 34,615 proposal observations, aggregate 845-owner counts and 8,192 family draws, ~3 CPU-s with imports, .5 GiB. Predict 8–24 CPU-s, ~1.6 GiB RSS, .007 CPU-h, 0 GPU. Synthetic tests 3G/2 CPUs cap 45s, projected ~5 CPU-s, .7 GiB vs ~2 CPU-s, .3 GiB import. Combined integration after sort repair reuses the budget in [joint](2026-12-11_v33_joint-forward-pairformer-factorial.md), 90–135 CPU-s, ~2 GiB RSS. No reserved read. Output data/tmp/loss_atlas_20261211/.

### 2026-12-11 · Initial score accounting and targeted follow-up

36355 produced [report.json](../../data/tmp/loss_atlas_20261211/report.json) in 2.51 CPU-s, .883 GiB peak RSS. On direct .78721 the .21279 residual consisted of .02780 unreached, .00280 filtered, .03053 outside the fusion shortlist, .13562 same-formula and .01605 other-formula rank losses. Removing every wrong-route candidate with labels would give .03627. The v13 raw-window one-sided improvement is .06324 versus .06994 in the reverse direction. The perfect three-way choice among these and v32 would score .85909. The NP example pool as a whole scores .74631 vs .87373 for v13, but 99 NP members had .97576 vs .97980. The 97 masked NP examples are the concentration. An inspection of the historical archive for these 97 gave .76548 with the v13 writer and .77012 without, versus v32 .42806. No claim of independent discovery. On the extra 167 historical views, not part of the exact 845, v32 .36625 vs .62111 v13 raw-window.

Repeat the pinned projection adding member/masked subdivisions within each library, pool and instrument, a check on absolute errors above ten ppm and the older exposure mask. Expect a direct deficit >.20 on the 97 NP masked examples but a lead on the 141 Enveda-180 masked examples. Expect inter-channel competition rather than missing candidates to account for much of that NP deficit. Report demand for distinguishing close rivals independently of the gross v13 gap. Retain all prior numbers. Identical cost cap, .002 CPU-h estimated, .9 GiB RSS, 0 GPU. Report generation uses aggregates only. Estimate .005 CPU-h including local headless rendering under cpujob, floor one HTML render, .6 GiB resident, cap 3G/2 CPUs. No new endpoint, fitting or intervention on the outside population.

### 2026-12-11 · Where the residual concentrates

36373 used 2.876 CPU-s, .865 GiB peak RSS, no GPU. [Aggregate source](../../data/tmp/loss_atlas_20261211/report_slices.json), [interactive summary](../reports/loss-atlas-2026-12-11.html) and [interpretation](../solution-loss-map-2026-12-11.md). 845 unique targets, 581 merged families. Direct kept 792 of 816 proposed answers. Expected top one .71880, top 25 .93152 with .85/.15 weights. Masked NP .51214 (88/97 retained) vs .76548 v13. Of 54 losses, 46 retained the answer in both. Opposite-channel same-formula rivals account for .31500, same-channel same-formula .06249. Enveda-180 masked .68769 (133/141 retained) vs .62424. The two corresponding debits are .08742 and .15674. On 574 catalogue owners within ten ppm, .84938 vs .84380. The 33 others have v13 original .52967, raw approximation zero and Direct .26114.

These are expected RR@25 differences with 8,192 paired family draws, conditional on the fitted scores. Individual 95% intervals follow. Over the 11 mixed-score comparisons in this accounting, Direct minus v32 has simultaneous interval [−.00188,+.03686]. The larger [choice menu](2026-12-11_discovery_choice.md) widens it to [−.00740,+.04119]. Do not use the narrower analysis to select a model.

| View | n | Direct − v32 | Direct − fitted v13 raw window |
|---|---:|---:|---:|
| Weighted | 845 | +.01689 [.00240,.03063] | +.00670 [−.01544,.02642] |
| NP examples, members | 99 | −.00011 [−.01456,.01490] | −.00404 [−.01628,.00275] |
| NP low literature | 79 | +.00942 [−.02414,.03794] | +.02308 [−.04489,.10559] |
| NP high literature | 349 | +.01305 [−.01393,.03639] | +.03002 [−.00374,.05640] |
| Heavy or other ion, no twin | 79 | −.00570 [−.04933,.03499] | +.04058 [−.01471,.09838] |
| Public subset | 234 | −.00843 [−.02672,.00846] | +.04172 [−.00585,.08643] |
| Enveda-180 | 300 | +.02542 [.01253,.03975] | +.02398 [−.00833,.05661] |
| Masked | 238 | +.06777 [.04872,.08831] | −.06566 [−.11668,−.01356] |
| Masked NP | 97 | +.08408 [.05218,.11734] | −.25334 [−.33175,−.17318] |
| Masked Enveda-180 | 141 | +.05655 [.03223,.08394] | +.06345 [.00388,.12315] |

Correction to the first read. The .77011 masked NP run removes written rows and c2 features together while retaining c2-derived prior stages. [Earlier evidence persists](2026-12-11_discovery_edit-transfer.md). All 845 answers entered [downstream fitting](2026-12-11_discovery_historical-exposure.md) including slot-fill nulls. Both v13 controls are retrospective. The [additional 167](2026-12-11_discovery_upstream-loss.md) include 58 repeat owners and 109 distinct PUB targets. Never pool those views with the exact set as independent observations.

36403 passed 33 tests including exhaustive attribution and price-transition fixtures. 36421 and 36460 verified all 504 interactive combinations across 63 views, 4 systems and 2 anchors in offline Chromium, with no external requests, .12 GiB anonymous. Rebuild using python -m scripts.discovery.render_atlas on the two pinned aggregates.
