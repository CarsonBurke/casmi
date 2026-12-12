---
date: 2026-12-11
line: v33
arm: ion-teacher-fit
status: completed
result: "3,204 held pairs. Rich local ion model beats cut counts by .01670 [.01085,.02229] single. Near 261 pairs, .61686 vs .60728, gain .00958 [−.02487,.04492]. Almost all near log-loss gain is shared detection."
topics: forward-model, neural-ranker, training-recipe, eval-protocol
---

## 2026-12-11: ion-teacher-fit (v33)

Can fragment chemistry predict which of two measurements contains a particular ion, and does local supervision help a one-spectrum decision? [Earlier broad timsTOF pairs](2026-11-29_ideate-system_forward-reciprocal-held.md) already had .988 both correct under the large Forward. [The development loss audit](2026-12-11_v33_isomer-evidence.md) had strict reciprocal support in 4/90 cases. Neither addresses this [paired ion target](../ideas/paired-ion-teacher.md). This is a local teaching experiment, with no learned Forward, panel or leaderboard read.

### 2026-12-11 · Before feature extraction

Use all 16,850 [registered pairs](2026-12-11_v33_paired-ion-teacher.md) from clean skeleton fold 1, input SHA256 `d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb`. Train on local component folds 1–4, test once on component fold 0 (3,204 pairs). This local index is distinct from the global split. Formula and skeleton components may not overlap. Include all empty scans as tied for ranking. Report near (Morgan Tanimoto ≥.5), timsTOF, other domains and near timsTOF. Local results concern observed peaks only, so failure to record an ion on either instrument cannot be distinguished from failure to make it.

Train on both scan orientations. For each query take up to 48 strongest positive peaks below precursor −1.5 Da. The target is X-only, Y-only or shared, using any recorded peak in the other packed spectrum within max(3 mDa, 30 ppm). Shared denotes co-detection within tolerance. The other scan has no path to the inputs. Read query intensity and measurement conditions, and interpret each ion through cached bond cuts and the 64 Forward-v10 emission channels on both drawings. Retain capped molecules and report sensitivity to complete stores. No library, owner, nearest-neighbor score, row position or route as input. No matching across hypotheses to a known correct member.

Compare a training-frequency table over binary fragment support, a swap-equivariant MLP on the same support plus query context, and the same MLP adding cleavage count, bond lability, alternative channels, mass error and opportunity. Fixed five epochs, 32 hidden units per layer and AdamW. Use normalized packed weights over selected ions within query for the three-way log score and Brier. The primary comparison is full versus support MLP. For query-level assignment sum weighted log odds of X-only + half shared versus Y-only + half shared. Assigning half shared to each is a decision rule, with no claim that shared abundance is uninformative. Report single-query accuracy, exchange accuracy (matched total above swapped), both directions independently correct and ties. Strict positive margins only. Include a fixed support-count vote and a directional diagnostic conditioned on genuinely exclusive peaks using labels only in the judge. Paired 95% intervals cluster by component. Predict full gains ≥.02 nats on local log loss and ≥3 percentage points both-correct on near cases versus support MLP. Gains limited to predicting shared ions, or near gains confined to forced two-spectrum matching, would question this as a standalone objective.

One pass over 33,700 unique structures in molstore and packed scans with monotone mass joins, up to 1.62M supervised ions and ten passes of a small MLP in total. A linear read, channel checks and batched matrix products need roughly 12–20 CPU-s and .35 GiB for the retained evidence, plus runtime, mapped reads and tests. Predict 50–125 CPU-s (.035 CPU-h), 0 GPU-s, 1.5–2.5 GiB anonymous and up to 5.8 GiB RSS. Use cpujob, four CPUs and 7G cap, 146s limit for cold reads, two CPUs 2.5G cap and 38s for fixtures. Keep the aggregate report, small model parameters and provenance under `data/tmp/v33_ion_pairs_20261211/`. No fitting on near labels or condition-specific selection.

### 2026-12-11 · Primary read

Jobs 36214 and 36228 exercised the [fixtures](../../tests/test_v33_ion_teacher.py) against Forward's reference CPU item table, graph swaps, label isolation and ties. Four passed, 3 s and .44 GiB anonymous on the final run. Job 36229 used the [feature reader](../../scripts/v33/ion_teacher_features.py) and [teacher](../../scripts/v33/ion_teacher.py) on 1,194,815 fit ions from 13,646 pairs and 280,310 held ions from 3,204 pairs in 1,190 components. No empty directions. All 33,700 structures had cached fragments, 35 capped. 32.13 process CPU-s, 23.43 s wall within the script, .87 GiB peak anonymous, 3.78 GiB peak RSS, 4.70 GiB cgroup including mappings and page cache, 0 GPU-s. The 10 training passes together used 20.8 CPU-s. [Report](../../data/tmp/v33_ion_pairs_20261211/teacher.json) digest `913c3e63`, [parameters](../../data/tmp/v33_ion_pairs_20261211/teacher.npz) digest `7f2ba015`.

| Population | Pairs | Local NLL | Brier | Exclusive direction | Single | Exchange | Both | Direction ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All, table | 3,204 | 1.03375 | .62113 | .56568 | .68352 | .80993 | .50749 | .14451 |
| All, support | 3,204 | .98091 | .58987 | .56568 | .68258 | .80368 | .50499 | .14419 |
| All, full | 3,204 | .78734 | .46316 | .75956 | .90949 | .95818 | .82834 | .00094 |
| Near, table | 261 | 1.08294 | .65328 | .51436 | .21839 | .28736 | .07663 | .63410 |
| Near, support | 261 | 1.12613 | .66345 | .51436 | .21456 | .27203 | .07280 | .63410 |
| Near, full | 261 | .74055 | .41390 | .59967 | .61686 | .68199 | .30268 | .00766 |
| timsTOF, full | 2,829 | .79143 | .46658 | .75968 | .91304 | .96147 | .83457 | .00053 |
| Near timsTOF, full | 239 | .72817 | .40620 | .60725 | .61925 | .68201 | .30544 | .00418 |
| Other, full | 375 | .75650 | .43737 | .75879 | .88267 | .93333 | .78133 | .00400 |
| Near complete, full | 259 | .73893 | .41299 | .60142 | .61776 | .68726 | .30502 | .00772 |

The fixed vote and frequency table agree in ranking. With half credit per tied direction, support → full single is .75468 → .90996 across all pairs and .53161 → .62069 on near pairs. The preregistered strict both gain is +.22989 [.17930,.28289] on near pairs across 214 components under 2,048 paired component resamples. This is inflated by baseline abstention. Half credit applies to exclusive-ion directional ties throughout the table.

All-pair local NLL changes by −.19357 [−.19988,−.18715], with −.13229 [−.13673,−.12789] of that in the exclusive direction term. Near NLL changes by −.38558 [−.41367,−.35712], with just −.01709 [−.02379,−.01102] in direction. This decomposition weights direction by measured exclusivity. The full model predicts shared probability .32445 overall against .29792 observed. Near, it predicts .53304 against .72815. **The primary gains exceed predictions, but most near separation in local loss is shared-ion recognition.** Neither the membership of this training-only slice nor the broad V4 pairs represent deployed finalists. No comparison against the served ranker follows.

### 2026-12-11 · Additional controls registered after the primary read

The support control often ties. [The earlier identifiability study](2026-11-21_omni-full_identifiability-bound-red-team-corrections-and.md) also flagged ties and tested restrictions to different classes of peak. Revisit the same local diagnostic split only, label the following comparisons exploratory, keep the primary frozen. Retrain the identical model on support, match and path counts, mass accuracy, number of formula opportunities, and zero to three cut counts. This uses the first nine features, withholding bond and channel chemistry. Compare full versus counts with half credit on single ties and strict exchange and both. Predict the single gap shrinks below .04 near.

Test the [idea's](../ideas/paired-ion-teacher.md) remaining abundance term on this same split. For shared events train a second symmetric tower to estimate both graphs' log packed ion weights and a common log variance by Gaussian likelihood. Remove intensity and count inputs to that tower. At inference the single observed log weight has a Gaussian likelihood ratio under those two predicted means. Use its sigmoid to allocate the original model's shared mass, preserving the three-way measured posterior. Check conditional shared direction log loss against log 2 and paired single, exchange and both decisions against the original half split. Predict little detectable single improvement on 261 near pairs and conditional shared direction NLL within .03 of log 2. Both projected labels and the paired truth are restricted to the judge and training targets.

One additional feature pass from cached fragments, five epochs on 1.19M ions and five on co-detections only. Forecast 25–42 CPU-s (.012 CPU-h), .95–1.3 GiB anonymous and 3.8 GiB RSS, four CPUs and 6G cap, 65s limit. Minimum approximately 16 CPU-s and .35 GiB plus mappings, 0 GPU-s. Two CPUs, 1.5G and 20s for additional synthetic fixtures.

### 2026-12-11 · Control read

36251 passed all six fixtures, 3 s and .44 GiB anonymous. Job 36252 ran the [additional controls](../../scripts/v33/ion_teacher_control.py), verified the frozen source hashes and reproduced every primary full-model statistic exactly on the broad and near groups. 22.74 CPU-s, 3.71 GiB peak RSS, .91 GiB anonymous, 4.69 GiB including file cache, 0 GPU-s. [Report](../../data/tmp/v33_ion_pairs_20261211/teacher_control.json) digest `c594a259`. The table shows strict accuracies. Paired single differences give ties half credit. All three models tie on the same fraction of directions (.00094 all, .00766 near).

| Population | Local NLL | Single | Exchange | Both |
|---|---:|---:|---:|---:|
| All, counts | .82586 | .89279 | .95069 | .79650 |
| All, full | .78734 | .90949 | .95818 | .82834 |
| All, full + shared abundance | unchanged | .91074 | .95630 | .83115 |
| Near, counts | .80708 | .60728 | .70115 | .28352 |
| Near, full | .74055 | .61686 | .68199 | .30268 |
| Near, full + shared abundance | unchanged | .61877 | .67050 | .31034 |

* **Over all pairs** the richer features improve single by .01670 [.01085,.02229] and both by .03184 [.02148,.04199]. Of the .03852 reduction in log loss, .02400 [.02199,.02609] is directional.
* **Near pairs** have a .00958 [−.02487,.04492] single difference and .01916 [−.03089,.07270] both. Exchange changes by −.01916 [−.07590,.04231]. Of the .06653 log-loss gain, .06559 is co-detection. The directional gain of .00094 [−.00154,.00356] leaves no clear advantage over counts. The original support comparison overstated what channel and cut chemistry add once mass fit and multiplicity are available.
* **Shared abundance** used 322,244 detected training observations. If multiple packed rival peaks matched, the target used the largest matching weight. The conditional shared owner log loss is .65384 overall (74,201 held shared observations) and .69087 near (14,366), against .69315 for even odds. Near single changes by .00192 [−.01639,.02090] and overall by .00125 [−.00196,.00466]. The Gaussian head cannot establish an extra ranking benefit. The observed support, approximate co-detection labels and normalization by each whole scan limit this test of abundance.

**Interpretation.** Retain a strong count and mass-fit baseline. Report co-detection, conditional exclusive direction, and end-to-end one-sided ranking separately for any learned ion head. Near cases need ion-specific signs. Next compare learned local cut environments and competing rearrangement channels against the same counts control, preserving paired conditional direction even for weak peaks. The current pooled features discard which bond neighborhood and which pathway explain each emission. Co-detection accuracy alone can reward an improvement that contributes little to the final ranking. This exploratory comparison reuses the training-only local test components after the primary read. No decision was confirmed outside them.

### 2026-12-11 · Integrated readback investigation

36266 produced 90 Da as the first retained fragment of a synthetic scan where the only omitted mass should be 50 Da, with 51–98 Da in ascending order. This contradicts the standalone checks. Test standalone, after other Numba compiles and against a pure-NumPy stable selection on every training pair. Prediction: the issue depends on shared code state or JIT cache ordering. Treat exact scan order as mandatory for the monotone joins. No change to the registered source or tapes. Fixture and scan comparison budget .01 CPU-h each, 0 GPU-s, peak ~1.4 GiB including library mappings, 4G cap and two CPUs vs ~.6 GiB import plus one 48-wide observation table and ~4 CPU-s minimum for 33,700 rows.

36274, the two affected files together, passed 15/15. 36275 compared all 1,475,125 ions of 33,700 training recordings against NumPy stable descending intensity then original position using the production loader. 28,203 records exceeded 48 peaks, 1,894 tied at the intensity boundary. Zero order or selection differences. 2.48 CPU-s, 1.126 GiB peak RSS. Test JIT collision on a small synthetic interleaving before committing a change. Restore the original fixture and measurements if the seam is in the test runner.

### 2026-12-11 · Stable truncation under combined imports

36276 exposed a failure when the graph repair and teacher code ran together. 36289 isolated cached Numba quicksort.partition.v39 symbol reuse between frontier_repair integer argsort and teacher integer sort. The stable bounded heap in 601c9846a keeps the original order on ties. Independent 36304/36306 projections over 33,700 scans and 1,475,125 ions (28,203 truncated, 1,894 boundary ties) had identical complete labels and arrays, SHA-256 1a637d692f78bb09f5f3ea2e61200be65973b8c776f45ec2f80a7bd817270101. About 3.23 CPU-s and 1.21 GiB RSS. 36330 passed 17 tests. The comparison concerns this teacher and current graph-repair paths only.
