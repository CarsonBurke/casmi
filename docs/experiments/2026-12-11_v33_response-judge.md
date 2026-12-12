---
date: 2026-12-11
line: v33
arm: response-judge
status: completed
result: "261 near development pairs. Full .81513 vs local_query .67146 (Δ .14368, simultaneous 95% [.08225,.20511]). Post-hoc raw FoldA .84004, full minus raw −.02490 paired 95% [−.05495,.00552], physics minus raw −.00575 [−.03014,.01725]."
topics: neural-ranker, eval-protocol, shortcut-leakage
code: scripts/v33/response_judge.py
scratch: data/tmp/v33_response_judge_20261211/
---

## 2026-12-11 · Independent assessment of paired structural responses

The [last signed head](2026-12-11_v33_ion-direction.md) gained 26.5 net directions on 261 near pairs versus its teacher. Of those, 25 came from outside the 126 one-end moves. [Transfer](2026-12-11_discovery_ion-transfer.md) found 83 incumbent wins overwritten but five restored across 536 real finalist pairs. Test the new response model with an [independent judge](../ideas/response-judge.md) before inferring any bearing on ranking.

Use the [16,850 training-only pairs](2026-12-11_v33_paired-ion-teacher.md) in the authenticated pair file. Component fold 0 retains 3,204 pairs, including the 261 Morgan ≥.5, in file order. No other owners, confirmation scans, public outcomes or official labels. Formula and skeleton components are the resampling units. Count acquisition domains and libraries before seeing predictions to define a proxy for target-like comparisons from these pairs alone. No fitting. Local component fold 0 is already subject to adaptive development reuse.

Require one SHA-bound NPZ with finite float32 [3204,2] X-minus-Y margin arrays for local_query, full, paths, physics, no_intensity, independent and no_edit. Independently bind row order by SHA-256 of little-endian int64 (s,t,row_x,row_y) tuples in original held order. Recompute every local_query one-scan mean with the archived scorer and compare signs and aggregate results to the original. Prediction-only inference excludes the partner acquisition and labels, which enter only after the tape is frozen. Evaluate primary full minus local_query single on near, then all, one-end, identical one-cut support, other near, timsTOF and library strata. Show strict both and assignment (s margin > t margin), one-sided accuracy with half a win per tie, strict and tie sensitivity, (s−t)/2 response, (s+t)/2 intercept, absolute intercept, one-scan logistic loss with no fitted temperature and the ablation contrasts. Assignment can be solved with two measurements even when the one-sided decision fails.

Compute paired component bootstrap 95% intervals and simultaneous sensitivity across all declared contrasts and core single-accuracy cells. Expect improvements on near smaller than .04, with ambiguous gain on one-end equal support and weaker evidence after the simultaneous adjustment. A larger mean response alone is insufficient because scaling can alter it. The auxiliary assignment task does not reproduce retrieval, catalogue priors or one-spectrum deployment.

CPU only. Pair inventory and digest checks via 2 CPUs / 2G / 16s, minimum .15 CPU-s / .06 GiB, expected .5–2 CPU-s / .18 GiB. Synthetic fixtures 2 CPUs / 2G / 20s, minimum .6 CPU-s / .15 GiB, expected 1–4 CPU-s / .4 GiB. Per frozen evaluation 2 CPUs / 4G / 53s, floor ~4 CPU-s for cached one-scan evidence, sparse readout and 4,096 paired draws with .4 GiB working set. Expect 8–23 CPU-s, .007 CPU-h, ~2.2 GiB RSS with shared read-only mappings, .8 GiB anonymous. Keep only aggregate reports. No GPU.

### 2026-12-11 · Define transfer slices and simultaneous scope before grading

36662 counted 1,190 held components. The held row digest is 465b9378224a6591aa60dd26c9783cc29f75040b177179e513a8be03bd168b5c. All 2,829 timsTOF pairs come from Enveda-180, including 239 near cases. Other libraries together have 22 near cases. Instrument and library comparisons are therefore confounded. As a structural and instrument proxy for the difficult W1 comparisons, predeclare the timsTOF subset of near one-end moves and show its identical one-cut subset. This is a training-only proxy. It does not represent the W1 finalist distribution. Also partition near by whether at least half of the selected peaks are co-detected, averaging the two per-scan fractions equally. Co-detection is a retrospective stratum inaccessible to the model. One-end means a common rooted graph witness for moving one bridge endpoint, restricted to the existing near threshold. Equal one-cut means that among these moves the two candidates have the same one-cut formula sets. Use the projected [overlap checks](2026-12-11_v33_response-checks.md) when available. Near rows with both maximum training T values below .50, best aligned training pair T at least .50, no shared scaffold and no graph/acquisition overlap are separate sensitivity slices.

36670 verified the precomputed [response inputs](2026-12-11_v33_response-inputs.md) receipt cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2. Compute every reference mean independently on the exact held offsets from the signed per-peak local_query logits. This reuses the frozen scorer run once by the feature builder. Require the submitted values within 1e−6 absolute plus relative, with exact directional sign, tie and assignment agreement, and reproduce all five original strata before reporting. The score tape SHA and its row-order binding must be supplied independently. A malicious permutation specific to a single treatment cannot be detected from an unkeyed array alone.

Use 4,096 common bootstrap draws of the 1,190 connected components. Retain every selected pair for each sampled component, renormalize by its cell count and pair the estimators. Report pointwise percentiles and a simultaneous centered maximum absolute standardized bootstrap deviation sensitivity over seven single-accuracy cells (all, near, one-end, equal one-cut, other near, near timsTOF and timsTOF one-end), eleven prespecified contrasts (full versus each other arm and each ablation versus local_query). Flag zero variance, sparse or empty cells. This addresses the present contrasts only. The prior feature and model selection history is outside this bound.

### 2026-12-11 · Sparse and unresolved strata before tape publication

36689 passed seven fixtures including permuted controls, missing arms, graph overlap alignment, zero-response ties and a hand-checked clustered statistic. Include near T in [.50,.65) versus ≥.65. With the acquisition check, show held pairs with equal or differing measured precursor, plus near after excluding any flagged copy within the pair and raw energy mismatch. Exclude unknown identity/skeleton from no-graph-overlap and unknown scaffold from no-shared-scaffold. No change to the 77 simultaneous contrasts.

### 2026-12-11 · Separate response from drawing preference before predictions

After 36693 passed the revised seven fixtures, bind the 3,204-row overlap SHA 5891f7cbd9b1f9b0963bc61aba4b763d5e882d7450ab7d92aefcb7ecac9c4035. There are 49 near pairs with neither endpoint ≥.50 to any training endpoint and 31 with aligned pair T ≥.50. The [model objective](../../src/casmi/v34/response.py) includes a pair term. Given the two margins a and b for X minus Y, define R = (a−b)/2 and I = (a+b)/2. The signed single margins are R+I and R−I. Report the weaker margin R−|I|, the loss log(1+exp(−R)) in the assignment objective and the excess single logistic loss due to I. This excess is nonnegative by convexity. It can diagnose brittleness to the model's persistent preference for a drawing, which can persist with a positive assignment response. Terms are in each model's own scale and do not jointly calibrate their scores. Only the individual a or b is available in an actual one-spectrum decision.

### 2026-12-11 · Frozen model comparison

36702 passed all seven [fixtures](../../tests/test_v33_response_judge.py). 36720 ran the [judge](../../scripts/v33/response_judge.py) on predictions 9ec33169921d9ce39de8d97afc398d63ebe2aff7b9339b11ea7c717fb291ecaa, 3.18 CPU-s, .914 GiB peak RSS and .51 GiB anonymous. Reusing the projected observations made this cheaper than expected. Reference maximum error 4.77e−7, all decisions and assignments matched. 36725 and 36729 checked [training receipt](../../data/tmp/v34_model_20261211/receipt.json) f4040f1b and [aggregate output](../../data/tmp/v33_response_judge_20261211/9ec33169921d9ce39de8d97afc398d63ebe2aff7b9339b11ea7c717fb291ecaa.json) SHA-256 1d79e10760ec1ce6d2daee7bda375d3e90f090b28d76ac039a17ec261695df71. Simultaneous critical value 3.217 across 77 single-accuracy contrasts.

| Slice | Pairs | Single local → full | Δ 95% paired | Strict both local → full | Assignment local → full |
|---|---:|---:|---:|---:|---:|
| All | 3204 | .94164 → .97956 | [.03236,.04340] | .89014 → .96223 | .96660 → .98845 |
| Near | 261 | .67146 → .81513 | [.10603,.18013] | .39464 → .66667 | .72414 → .88506 |
| One-end | 126 | .57341 → .74008 | [.11327,.22072] | .21429 → .52381 | .61905 → .80952 |
| Equal one-cut | 94 | .50798 → .69947 | [.12371,.25663] | .10638 → .45745 | .54255 → .76596 |
| Near timsTOF | 239 | .67364 → .82218 | [.10919,.18750] | .39749 → .67782 | .72803 → .89121 |

The 214 near components gained 75 correct directions across 522 scan decisions, with 90 pairs improved and 15 worse. The simultaneous intervals were [.08225,.20511] near, [.07805,.25529] one-end and [.08160,.30138] equal one-cut. The timsTOF one-end proxy (115) rose .57826 → .74348, pointwise interval [.10663,.22222]. Outside timsTOF the 22 near cases rose .64773 → .73864 [−.03333,.21154]. The two instrument groups differ in library too. The 49 near pairs with neither endpoint at T≥.5 to training rose .68367 → .76531 [.01064,.15116]. Near with no shared scaffold (128) rose .64453 → .81641. Shared-majority (168) rose .62798 → .79464 vs .75000 → .85215 for the other 93. The graph and scan exclusions retained all 261. The [order audit](2026-12-11_v33_response-checks.md) makes the model's independent reorder-and-reverse test important.

Near per-arm single accuracy was .65613 paths, .83429 physics, .80939 no_intensity, .82280 independent, .83621 no_edit. Full minus paths gained .15900 [.11712,.20072]. Full minus physics scored −.01916 [−.04426,.00587], minus independent −.00766 [−.03470,.01796], minus no_edit −.02107 [−.04906,.00690]. These results support testing the supplied physical features as the source of the gain. There is no clear incremental evidence here for the extra edits or exchange layers.

Near single logistic loss fell .63968 → .49437 with Δ [−.24237,−.03463]. Assignment loss fell .63861 → .21231 as mean R rose .13442 → 9.31237. Mean I rose −.00283 → .14292 but mean |I| rose .06061 → 2.69175. The intercept penalty rose .00108 → .28206. On equal one-cut it was .32482 on top of .38902 assignment loss, leaving full at .71385 vs local .69297. Improvements in directional accuracy can coexist with confident errors on this subset.

### 2026-12-11 · Additional raw Forward controls registered after the comparison

The [FoldA export](2026-12-11_v33_response-physics.md) contains the signed scoring inputs underlying the reader. Before reading raw performance, compare full and physics to each of raw ll_fwd and ll_obs with the same roster, exact signs X minus Y per individual scan, unchanged tie rules and all previously reported cells. Also compare no_edit minus paths, which adds 16 physical channels to the 78 path channels with the edit channels absent. Expect raw Forward to capture at least half of the near gain, with smaller gains for the new readers over this stronger control than over local_query. No new fits, model selection, calibration or hyperparameters. Use 4,096 paired component draws and a separate simultaneous sensitivity across these 35 additional single-accuracy comparisons. This is explanatory work on reused outcomes.

Estimated 4–9 CPU-s (.0025 CPU-h), ~1 GiB RSS/.55 GiB anonymous, floor ~3 CPU-s and .5 GiB from 36720, with 2 CPUs/4G/53s. Separate additional fixtures and aggregate checks through 2 CPUs/2G/20s each, .6 CPU-s and .15 GiB floor, expected 1–4 CPU-s and .4 GiB. No GPU.

### 2026-12-11 · Raw Forward already carries the discrimination

36766 bound FoldA stage-1 EMA be0e1c8a and the previously used physical receipt 8472ea66, global.npy bcf3de65. 36775 passed both [additional fixtures](../../tests/test_v33_response_judge_forward.py). 36776 ran [the post-hoc reader](../../scripts/v33/response_judge_forward.py) in 2.31 CPU-s, .889 GiB RSS and .41 GiB anonymous. The one shared global tape avoided rereading all observed features. The four repeated learned arms matched the frozen means exactly on every populated stratum. 36778 checked [forward.json](../../data/tmp/v33_response_judge_20261211/forward.json) SHA-256 f9addda5dcce13af66821aa1aaf02b2edcb7d33671d20c546d67235fc31b6d41. Combined outputs 946,438 bytes, reporting only aggregate results.

| Slice | ll_fwd | ll_obs | Full | Physics | Full − ll_fwd 95% paired | Physics − ll_fwd 95% paired |
|---|---:|---:|---:|---:|---:|---:|
| All 3204 | .98034 | .97971 | .97956 | .98143 | [−.00383,.00226] | [−.00139,.00365] |
| Near 261 | .84004 | .83812 | .81513 | .83429 | [−.05495,.00552] | [−.03014,.01725] |
| One-end 126 | .76389 | .76389 | .74008 | .73611 | [−.07411,.02459] | [−.06977,.01289] |
| Equal one-cut 94 | .71543 | .71543 | .69947 | .68883 | [−.07944,.04528] | [−.08101,.02685] |

Near ll_obs comparisons likewise gave −.02299 [−.05253,.00704] for full and −.00383 [−.02824,.01852] for physics. Adding the physical channels in the no-edit architecture (no_edit minus paths) gained .18008 [.13909,.22014], simultaneous [.11818,.24197]. The 35 additional single-accuracy contrasts had simultaneous critical value 2.931. Near timsTOF raw .84728/.84519, one-end timsTOF .76957/.76957. On the 49 near pairs with neither endpoint close to training, both raw scores and physics achieved .77551 vs .76531 full.

Relative to ll_fwd, full improved 21 near pairs, worsened 34 and lost 13 net directions. Physics improved 16, worsened 19 and lost three. Strict both and assignment were .69732/.90421 for ll_fwd and .69349/.91188 for physics. The latter assignment difference was .00766 [−.02713,.04264]. There is no clear accuracy gain here beyond raw Forward. Equivalence would require a specified tolerance and stronger precision.

The native-scale near logistic loss for physics was .31465 vs .51732 for ll_fwd, Δ −.20267 [−.24756,−.15616]. Raw likelihood differences have no trained temperature here. Any claim that the reader adds information from this comparison alone would conflate scale with discrimination. Full and physics had similar assignment losses (.21231 and .21572) but very different excess single losses from the intercept (.28206 and .09893). A persistent preference can harm a decision on one scan even when two-scan assignment succeeds. No threshold, temperature, mixture or model was fitted on these outcomes. Neither the magnitude of the gain vs local_query nor performance on these reused development pairs is a leaderboard forecast.
