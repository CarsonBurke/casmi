---
date: 2026-12-12
line: discovery
arm: acquisition-loss
status: completed
result: "38328 TRAIN 18,038 supplied formula. .539395 vs .541350, Δ−.001955 [−.006712,+.002802] simultaneous. Matched double wins 53/169 vs 49. 38314 pooled away repeated fine features on 8,831 of 69,114 multiscan FIT owners."
topics: inverse, training-recipe, neural-ranker, eval-protocol
code: src/casmi/inverse/acquisition.py, tests/test_inverse_acquisition.py
---

## 2026-12-12 · Can one acquisition teach the full observation which rival to exclude?

[38125](2026-12-11_discovery_scan-rows.md) gives a verified collision under the pooled representation. [The encoder](../../scripts/discovery/refit_spectra_features.py) sums within each channel before keeping the strongest 128 fine fragment and 128 fine loss bins. Scan identity, covariance and some rare ions disappear. [38181](2026-12-11_discovery_view-spectra.md) issued two complementary physical views of 69,114 multi-scan TRAIN owners, different on 69,112. Exactly 1,788 singletons share the same acquisition. [38204](2026-12-11_discovery_round-grade.md) used one randomly selected view or full bag in a step, +.002895 [−.001947,+.007738] vs catalogue and .56395 wins against nearest rivals at ≥.80 vs .58866. Seeing one bag at a time gives no explicit gradient when the pooled measurement discards evidence. [38232](2026-12-11_discovery_rotation-grade.md) achieved .541350 after expanding negative exposure, 49/169 matched pairs correct on both. Records search for acquisition consistency and complementary rival losses found no comparison of rival-specific retention across these signed views.

Train the same one-network [paired reader](2026-12-11_discovery_pair-objective.md) with [complementary evidence](../ideas/acquisition-evidence.md). Score all measured candidates in the batch from the union and both halves during one update. Define the error against rival j as its log score minus the correct log score. For each rival individually use the smaller half error as the attainable exclusion. Its row logsumexp rewards explaining a rival on whichever half contains the evidence. Split the ordinary retrieval row weight equally between the raw row and this supervised complementary row. Column retrieval, fingerprint BCE, the paired contest and the expanded catalogue denominator still use the full bag. The catalogue tower runs once.

For each measured rival where the full error exceeds the better partial error, add the binary KL divergence from that partial wrong-choice probability to the full probability. Weight by the detached current full retrieval posterior, with retrieval-row coefficient .5. Detach the partial target. This gradient pushes only toward correcting a rival the full observation excludes less convincingly. It imposes no cost for the union beating both halves. Retain the same total supervision on identical observations in the deterministic limit. Training dropout makes repeated singleton presentations stochastic. A half may win by chance and biased targets may amplify that. There is no transfer term for the unmeasured catalogue negatives. Evaluate the unchanged single full query. Nothing can recover evidence absent from the inference input in all equivalent representations.

**Prediction before tests or fit.** .547 RR@25 vs .54135 on the same 18,038 TRAIN queries, 51/169 matched double wins and +.003 nearest wins at ≥.65. Expect smaller change for singleton measurements. The contrast uses the fixed 24-epoch schedule with 38224 rotating rivals. No reserve, shortlist or leaderboard claim. The shared trainer and judge own full jobs, budgets and simultaneous comparisons.

**Resources.** Synthetic fixtures only via cpujob 1 CPU 3 GiB 30s, expect 2–6 CPU-s (.0017 CPU-h) and 1.05 GiB process peak RSS vs 1.4 CPU-s and .45 GiB imports. Zero GPU here. For the integrated profile, one extra batch of two sparse-view projections, shared in-batch structure embedding and two 1,024×9,472 by 9,472×1,024 contractions add approximately 110 GFLOPs forward. With backward, the additional arithmetic floor is roughly 1.4 ms per update at 200 TFLOP/s. Estimate 3–5 ms and .7–1.2 GiB per captured width, including 256 MiB BF16 dense scatter outputs. Two additional signed device input tables take .50 GiB total. Never read held scans inside training.

### 2026-12-12 · Fixture result and a direct test of lost evidence

38302 passed all seven fixtures in 1.16 pytest seconds, two seconds in scope, .35 GiB peak sampled anonymous. The analytic derivative of the one-sided binary transfer matched, including zero derivative when the full bag improves. Repeated identical views recovered original paired values and parameter derivatives in dense and bag modes. The two extension hooks received the correct single full measurement and cumulative objective in FP32 and CPU BF16 autocast. Ruff passed. No GPU.

A token loss due to acquiring more information is measurable independently of model fits. [38181](2026-12-11_discovery_view-spectra.md) measured variation but never counted how many channel coordinates disappear from the full input. No matching audit found in records search for reproducible formula compression. Compare the signed three projections over FIT only. Report unique token counts, sum of squared per-view feature values, and losses when both halves contain a coordinate, including when that coordinate occurs on no other measured same-formula owner in any projection. Require a competitor in that last measure. Predictions among 69,114 multiscan owners, before measurement. More than 45% lose at least one fine fragment or loss term present on a half, 10–30% lose at least one such term seen on both halves, and <5% of combined squared feature amplitude disappears over all channels. No target-dependent feature, evaluation or claim of structural specificity.

Compare sorted groups via channel-indexed membership, O(total retained tokens) plus stable group ordering and guarded array loads, no pair expansion. Reuse existing signed projections without materializing a separate persistent store. CPUjob tests 1 CPU 3 GiB 29s, 2–7 CPU-s and .9 GiB RSS vs 1.5s/.43 GiB imports. Census via cpujob 1 CPU 4 GiB 38s, estimate 5–13 CPU-s (.0037 CPU-h), 1.95 GiB RSS vs ~3s/1.48 GiB for .91 GiB immutable data, integrity checks and imports. Zero GPU.

### 2026-12-12 · Measured input losses

38312 passed the [census fixture](../../tests/test_discovery_acquisition_census.py), including singleton formulas, multiple owners, unique and shared repeated drops. 2.52 pytest seconds, .49 GiB sampled anonymous. [38314 census](../../scripts/discovery/acquisition_census.py) took 3.97 process CPU-s, 1.719 GiB peak RSS, 1.321 GiB sampled anonymous. The implementation verifies complete owner alignment, scan counts, per-owner support conservation and squared amplitude, and zero lost singleton coordinates.

A coordinate counts once per owner-channel-bin. “Either” counts coordinates present in at least one view. “Both” requires independent physical halves. “Exclusive” also requires a measured same-formula competitor and no retained observation of the same coordinate in any of the three projections for any such competitor. Lost means absent from the full pooled input. Exclusive support can reflect measurement artifacts, acquisition conditions and bin edges. It does not imply chemical specificity.

| Channels | Either | Lost | Both | Both lost | Exclusive | Exclusive lost |
|---|---:|---:|---:|---:|---:|---:|
| All | 44,391,191 | 6,576,399 | 27,662,106 | 69,820 | 4,304,775 | 18,896 |
| Fine fragment | 9,940,261 | 1,804,922 | 5,669,956 | 14,234 | 1,332,086 | 6,224 |
| Fine loss | 9,767,737 | 1,720,462 | 5,660,410 | 13,003 | 1,285,818 | 5,793 |
| Isotope | 3,051,665 | 586,913 | 1,622,900 | 5,121 | 350,421 | 1,360 |

Among 69,114 multiscan owners, 55,037 (79.63%) lose at least one fine fragment or loss coordinate, 8,831 (12.78%) lose one carried by both halves. Among 59,092 with measured peers, 4,200 (7.11%) lose a fine coordinate carried by both halves and exclusive to their measurement. The count across all channels is 7,073 (11.97%). Across all multiscan owners 17.89% of fine coordinates disappear, contributing .349% of the summed squared feature amplitude of the two fine channels. All dropped coordinates contribute .292% of the two normalized input vectors' total squared amplitude. Pooling also **recovers** 53,700 coordinates found on neither individual projection, of which 38,934 are fine.

The measurement supports a limit on the loss treatment. There can be no direct gradient at inference to an input coordinate that the encoder removed. A learned response must instead use other correlates or a different measurement encoding. An uncapped or recurrence-aware encoding is a separate experiment. Run this audit with `scripts/host/cpujob --mem 4G --threads 1 --name acquisition-count --time-limit 38s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.acquisition_census`.

### 2026-12-12 · Full paired comparison

[38328](2026-12-12_discovery_challenge-grade.md) .539395 vs .541350 paired control, Δ−.001955 simultaneous [−.006712,+.002802]. The .547 forecast was high by .007605. On all receivers first .412269 and paid .855721, improving 3,726 and harming 3,785. Singleton n=506 Δ−.00921 [−.03063,+.01221], multiscan n=17,532 Δ−.00175 [−.00647,+.00298]. The smaller-scope 169 measured contests gained four independent double wins to 53, but both complete-ranking firsts stayed 18. This loss over measured in-batch rivals does not establish improvement over the full catalogue. [Recurrence projection](2026-12-12_discovery_recurrence-spectra.md) directly restores information lost before scoring.
