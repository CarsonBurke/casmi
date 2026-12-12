---
date: 2026-12-11
line: v33
arm: ion-direction
status: completed
result: "Local direction + query supervision improves single .05077 [.01924,.08464] on 261 near pairs vs previous teacher. Of 26.5 net directions, 25 are outside the 126 one-end moves. Linked votes improve NLL but hurt ranking."
topics: forward-model, neural-ranker, training-recipe, eval-protocol
---

## 2026-12-11: ion-direction (v33)

Can [oriented boundaries](../ideas/oriented-ion-boundaries.md) teach which of two isomers yielded an exclusive ion? In the [paired teacher](2026-12-11_v33_ion-teacher-fit.md), rich paths beat counts on log loss but the directional contribution on 261 near pairs was .00094 [−.00154,.00356]. [Frontier ions](2026-12-11_discovery_frontier-ions.md) found 126 one-end moves within these 261 and 94 had equal one-cut formula sets. A learned comparison of distinct retained sides and complementary or nested witnesses could reduce those ambiguities. [Linked chemistry](../ideas/linked-diagnostic-ion-chemistry.md) and [paired co-detection](../ideas/paired-ion-teacher.md) motivate different parts of this comparison.

### 2026-12-11 · Before scoring

Use the exact same training-only 16,850-pair roster and observations, checked against its signed digests. Same 13,646 fit pairs from local component folds 1–4 in global training fold 1. No global confirmation or external spectra. Compare each registered arm on 3,204 local test pairs, 261 near (Morgan ≥.5), the 126 one-end subset, the 94 with identical one-cut support, and other near pairs. These are reused exploratory diagnostics. Retain chronology of additional probes. No fit on a diagnostic answer. Structural strata via the frontier code are judge-only. Reproduce counts and previous teacher before interpreting changes.

The new objective is signed log loss conditional on exclusive detection. Train a swap-equivariant MLP using only exclusive peaks for direction. Weight eligible scans equally and each exclusive peak in a scan equally. No truth-conditioned subsampling at inference. Sum the single-query ion log odds without a second intensity multiplier. Query weights remain input and participate in neighbor aggregation. Test whether using those weights again improves ranking. Primary read is single-query accuracy giving ties half credit, with exchange, strict both, exclusive NLL, directional accuracy and paired component 95% intervals. Report gains and reversals versus previous teacher and count control. The directional proper score conditions on observed exclusive ions using the original packed weight convention. Unconditional three-way log loss would instead reward identifying shared ions.

Track (1) original scores and count control, also uniform pooling, (2) same pooled evidence as original with new objective, (3) separate channels and retained-end descriptors grouped by one, two and three cuts, and (4) those features plus co-support from other ions at each oriented boundary, the primary model. Compare single-cut restriction and removing the two-cut block by refitting. Enforce graph-swap equivariance, exclude each ion from its own witness, verify match support against the original and prove structure-only membership for the one-end subset. Predict the primary improves single ≥.025 near, ≥.03 on one-end, conditional log loss ≥.005 on one-end versus original. Predict restricting to one cut reduces near accuracy. If improvements are due to pooling only, the new representation has yet to prove its claim.

Use cached graph, formula, cut and fragment mask columns, monotone emission joins and sparse accumulation at each oriented bond. No RDKit or dense peak-pair scoring. Reuse one feature extraction across all treatments. The previous fit took 32 CPU-s including 20.8 for two neural arms. Predict 80–170 CPU-s (.048 CPU-h), 0 GPU-s, four CPUs, 2–3 GiB anonymous, 5 GiB RSS, 7G cap and 144s timeout with cold maps. Floor about 35 CPU-s from two small physical reads, packed ion/bond joins and six fits, 1.1 GiB resident inputs. Fixture compilation and tests two CPUs 2.5G cap, 42s limit, expected 12 CPU-s versus a 3s import floor. Keep aggregate report and parameters in `data/tmp/v33_ion_pairs_20261211/`.

### 2026-12-11 · First read

36278 and 36286 tested directed masks above 64 atoms, removing self-witnesses, path parity, sign exchange, query quarantine and clustered readback. Five passed. 36288 ran [the learner](../../scripts/v33/ion_direction.py) at SHA256 `5bf20844030ad1243f241a27387e50fa4559258bf9da9e67868366308afe7223`, [path computation](../../scripts/v33/ion_direction_paths.py) at `33a1dc48` and [readout](../../scripts/v33/ion_direction_read.py) at `ea31953f`. [Report](../../data/tmp/v33_ion_pairs_20261211/direction.json) `0da824da`, [weights](../../data/tmp/v33_ion_pairs_20261211/direction.npz) `716334b0`. Input order, total peak count, mass-match counts at all depths, teachers' accuracies and conditional losses all matched. 872,571 measured-exclusive training ions. 74.34 CPU-s, 35 s wall, 5.18 GiB peak RSS, 2.17 GiB anonymous and 6.65 GiB including the page cache. No GPU.

| Treatment | Single all | Single near | Both near | Exclusive near NLL | Single one-end | Single equal one-cut |
|---|---:|---:|---:|---:|---:|---:|
| Counts | .89326 | .61111 | .28352 | .62195 | .55556 | .49734 |
| Previous teacher | .90996 | .62069 | .30268 | .61849 | .56746 | .50266 |
| New objective, previous pooled inputs | .91230 | .62261 | .33333 | .61242 | .57143 | .51330 |
| Only ≤1 cut, linked | .89349 | .61782 | .24138 | .62186 | .57143 | .50000 |
| Without two cuts, linked | .89958 | .62644 | .33333 | .60497 | .56944 | .51330 |
| Separate depths, local | .93461 | .66379 | .37548 | .58818 | .59325 | .52926 |
| Separate depths, linked (primary) | .91924 | .62835 | .34483 | .57015 | .55159 | .48936 |

**Primary prediction failed for ranking.** The additional 18 linked features compute mass shared by a directed cut with the other ions in this scan, independently at each ordered depth pair. They improve near exclusive NLL by .01803 [.00619,.02877] over local and improve its signed mean margin by .11788 [.08003,.15657]. Single drops by .03544 [.00187,.07003]. The gain in signed mean cannot by itself tell separation from a change in scale. The primary beats one-cut but is close to removing all two-cut paths on near. Weighting ions by packed strength raises the linked result to .64176 but drops the local result to .65230.

**The registered local ablation** counts boundary orientations, valence context, cut depth and emissions within each observed peak. Its near single gain over the prior teacher is .04310 [.01347,.07549] across 214 components, 47 pairs improved and 25 worse, 22.5 net directional wins. Both gain .07280 [.02199,.13011]. The 126 one-end pairs in 116 components gain .02579 [−.01969,.07341], 21 better and 15 worse. On the 94 with identical one-cut formulas the gain is .02660 [−.02712,.08511] with NLL .69089, still close to even odds. Other near pairs gain .05926 [.01563,.10355]. On the full 3,204 single gains .02466 [.01832,.03043] and both .04775 [.03608,.05908]. The intervals pair 2,048 formula/skeleton component resamples, conditional on this reused roster. They are descriptive after comparing arms.

### 2026-12-11 · Registered follow-up after observing the objective mismatch

The linked model can turn evidence for a single cleavage into gradient on many peaks. Fitting only exclusive ions might allow unopposed votes on co-detections. In the judge only, partition the frozen votes into shared-only and exclusive-only decisions. Predict the linked model has more damaging shared votes than local on near, despite better conditional log loss. A shared-only score near chance does not by itself imply them harmful. Compare the number of corrected and damaged directions when those votes enter.

Continue both the frozen linked and local models for two epochs on training pairs only, 0.001 learning rate. Hold ordering and schedule fixed and compare exclusive-only continuation, adding a neutrality target on shared ions, and adding a signed whole-query assignment loss. Treat the last as the intended correction. Each preserves the exclusive direction objective. Predict the linked model gains at least .015 in near single from whole-query supervision versus continuation. The same diagnostic component fold is now repeatedly used. No new population-level test.

Read only the new pathways, once. Expect 45–90 CPU-s (≤.025 CPU-h), ~2 GiB anonymous and 5 GiB RSS, 4 CPUs and 7G cap, 105s timeout, no GPU. Minimum about 24 CPU-s for the chemistry join and 12 continued passes, .9 GiB for packed features. Additional fixtures expected under .004 CPU-h at two CPUs, 2.5G cap and 40s.

### 2026-12-11 · Empty-training-scan repair

36308 exposed a wrong label-swap permutation in the fixture, corrected in 36310 (eight passed). 36311 ran the six continuations in 48.18 CPU-s but rejected a NaN in the query training trace when serializing. The pooled denominator had no empty-training-scan guard. The partially written output is invalid. Set the denominator to one on a no-peak scan for exact even odds with zero model gradient, require finite batch losses, record the count, and check whether recomputation reproduces the original finite parameters (partial archive digest `df160e7d`). No change in data, arms, shuffling or comparison. Repeat cost as above, now estimated 48–55 CPU-s.

### 2026-12-11 · Inference equivalence

Score each of the 6,408 directions on its own from registered parameter archives. Require exact aggregate single, strict both and exchange accuracy on the known populations and test sign reversal on small examples. One query and two graphs per call, no alternative acquisition, graph-order remapping, training labels or source information in scoring. Expect 8–18 CPU-s (.005 CPU-h), .8 GiB anonymous and <2.5 GiB RSS, four CPUs and 4G cap, 48s timeout. Minimum a single physical pass over 6,408 observations, 12,816 cached graph reads and ~.4 GiB for mapping and execution. Fixtures as above. No further treatment selection using this check.

### 2026-12-11 · Follow-up and inference read

36323 passed nine fixtures. 36325 found five empty training observations. The [two-epoch continuation](../../scripts/v33/ion_direction_fit.py) produced the identical `df160e7d` [weight archive](../../data/tmp/v33_ion_pairs_20261211/direction_fit.npz) after the empty-scan repair. [Report](../../data/tmp/v33_ion_pairs_20261211/direction_fit.json) `31d1ac80`. 63.26 CPU-s, 4.18 GiB RSS, 1.40 GiB anonymous. Every exposure and optimizer batch is shared across the three continuations for each family. Give each observed-exclusive scan unit mass in its local BCE. The neutral arm adds mean BCE against one half on shared ions. The query arm instead adds BCE for the true graph on the sum of all signed logits divided by square root of peak count. No label conditions this sum.

| Model | Single all | Single near | Both near | Single one-end | Single equal one-cut |
|---|---:|---:|---:|---:|---:|
| Local, continue | .93571 | .65613 | .37165 | .55754 | .48670 |
| Local, shared neutral | .93430 | .65613 | .39080 | .57341 | .50266 |
| Local, query | .94164 | .67146 | .39464 | .57341 | .50798 |
| Linked, continue | .92385 | .64464 | .37165 | .56548 | .49734 |
| Linked, shared neutral | .92704 | .63793 | .35632 | .56349 | .50000 |
| Linked, query | .93532 | .66284 | .39464 | .58333 | .50532 |

The absolute fraction of near directions damaged by adding shared votes to exclusive-only voting was .11686 linked versus .13410 local. The prediction of more damage was wrong. The linked votes helped fewer directions as well (.07663 versus .12069), producing a larger net decrease (.04023 versus .01341) despite more accurate shared-only voting (.59579 versus .54023). This comparison uses co-detection labels in the judge and cannot be served. The direction predictor can access the entire observed scan through the linked features, so a gain on exclusive ions does not identify the responsible peak.

The linked query treatment gained .01820 [−.00875,.04594] on near single versus its continuation. The local query treatment gained .01533 [−.00586,.03694]. Over all pairs the query term gives .01147 [.00758,.01525] and .00593 [.00264,.00933] respectively. The near intervals do not establish a benefit. Only 32 of 126 one-end examples have different one-cut formula sets. The 94 others remain close to chance.

Job 36339 passed ten fixtures. 36340 used the [one-scan adapter](../../scripts/v33/ion_direction_score.py) on all 6,408 directions and matched all 60 aggregate single, exchange and both statistics across four checkpoints and five strata. A 64-query swap with different batch size had maximum residual <5e−9. 7.16 CPU-s, 2.00 GiB RSS, .45 GiB anonymous, no GPU. The fixture CPU calls isolated a mixed-module Numba sort collision in the original peak selector. The adapter used the corrected one. Jobs 36304 and 36306 proved identical observation and target bytes on the 33,700 registered scans. The trainer received only the [guarded parity check](../../scripts/v33/ion_teacher_parity.py) after 36288.

### 2026-12-11 · Direct paired contrasts before final readback

Add direct, component-paired intervals and signed counts for the local query treatment against the original teacher and count baseline. Do not compose intervals across separate comparisons. These point estimates are already known. Use only the frozen one-sided scores, the same 2,048 resamples, and require every score aggregate to match. Expect 8–15 CPU-s, .8 GiB anonymous, 2.2 GiB RSS, four CPUs, 4G cap, 44s limit, no GPU. Minimum two reads of registered physical evidence on 6,408 observations, approximately 4 CPU-s and .4 GiB runtime. Report inline and in mlq logs only.

### 2026-12-11 · Direct signed gains

36350 [replayed the controls](../../scripts/v33/ion_direction_compare.py) exactly, 15.99 CPU-s, 1.79 GiB RSS, .47 GiB anonymous. The model below is `local_query` throughout. Single means averaging the two isolated spectrum decisions, with half credit per tied direction. Columns better and worse count pairs changing their mean against the previous teacher, whereas net counts credited directions. Intervals are paired 95% component bootstraps conditional on the local split. The local query treatment was identified after a series of comparisons, so these intervals omit selection uncertainty.

| Pairs | Single | Gain vs teacher | Gain vs counts | Better | Worse | Net |
|---|---:|---:|---:|---:|---:|---:|
| All 3,204 | .94164 | +.03168 [.02550,.03752] | +.04838 [.04183,.05446] | 282 | 80 | 203 |
| Near 261 | .67146 | +.05077 [.01924,.08464] | +.06034 [.02383,.09634] | 50 | 23 | 26.5 |
| One-end 126 | .57341 | +.00595 [−.04065,.05310] | +.01786 [−.03252,.06884] | 18 | 17 | 1.5 |
| One-end equal one-cut 94 | .50798 | +.00532 [−.04945,.06058] | +.01064 [−.04945,.07279] | 14 | 13 | 1 |
| Other near 135 | .76296 | +.09259 [.04478,.13946] | +.10000 [.04851,.15145] | 32 | 6 | 25 |

On near pairs both-correct improves .09195 [.03879,.14826] over the teacher and .11111 [.05287,.16850] over counts. Exchange changes +.04215 [−.01136,.10175] and +.02299 [−.04079,.08842]. For one-end moves the both-correct change is −.00794 [−.07438,.05600] versus teacher. **The near gain comes mostly from the 135 other structural contrasts.** Treat the local query model as a candidate for a new component-disjoint ranking evaluation. This roster does not establish a leaderboard gain or a useful placement policy for one-end repairs.

Use `IonDirectionScorer.load().score_pairs(store, rows, spectra, scan_ids)["local_query"]` from `scripts.v33.ion_direction_score`, where each row supplies two stored molecular indices and one independent packed scan ID. Positive mean logit favors the first drawing. This orientation is uncalibrated across pairs. The score cannot be exposed as out-of-fold evidence on overlapping global fold-1 training components. Retain independent provenance and acquisition checks when applying elsewhere.
