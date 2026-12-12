---
date: 2026-12-11
line: discovery
arm: choice
status: completed
topics: writer, metric-key, generation, eval-protocol, shortcut-leakage
result: "845 direct .78721 vs v32 .77032 (+.01689, simultaneous [−.00740,+.04119]). Competitors Δ+.00053 vs global, C3 +.01428. Leaving libraries out Δ−.00333 vs global."
---

## 2026-12-11: choice (discovery)

Can [chemical comparisons between proposal sets](../ideas/cross-proposal-geometry.md) exceed the [global arbiter](2026-12-11_discovery_writer-arbitration.md) while protecting the members and PUB? [v32 C2](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) found near-isomer errors and a PUB mass mismatch. [v12](2026-12-03_v12_regime-engine-trust.md) motivated conditional trust across independent scoring functions, [rival attention](2026-12-11_posterior_rival-attention.md) found a difficult fixed-census comparison. Records search found no Tanimoto-consensus read on the raw writer. Native V5 log probabilities were not in the release and the raw draw chunks are gone. Writer-only keys have no measured physical scores.

Before training, check support, fingerprint-cache coverage and numeric ranges of issued observables only. No outcome joins or held data. Start from the existing canonical primary archive and the fresh blind V5 receipt. The support for learning is the first 25 distinct search-exclusive keys including cutoff ties and all writer keys including shared tails. Check the registered E likelihood and retrieval evidence. Use existing caches and never infer features from cache membership. Freeze the treatment menu after the support read. Budget 0 GPU-s. Support read lower bound ~1 CPU-s and ~.3 GiB resident for projected slates and keys. Expect 2–8 CPU-s and <1.6 GiB RSS under cpujob 3G / 2 CPUs.

### 2026-12-11 · Candidate evidence before training

36146 found 24,230 retained primary search matches. Shared structures total 3,105 and writer-only 10,385, with 12 search-only formulas unavailable. Numeric E and retrieval scores were finite. The direct Morgan cache missed 5,084 search drawings. Use the existing v32 Stage-1 archive where available and the common cache for other drawings, adding only previously uncached Stage-2 drawings. CPU 1.75s and RSS 1.69 GiB, including memory-mapped hash pages. Peak anon .57 GB. The earlier <1.6 GiB resident estimate missed those cache pages.

The existing v32 panel contains frozen Spec2FP query encodings and the two-head weights. Compute the actual direct retrieval score on every union key including writer-only proposals, then verify known scores on primary search drawings. Retain the predicted bit compatibility terms and within-list pairwise Tanimoto matrix for the experiment in data/tmp/discovery_20261211/choice_observations.npz, with no answers or acquisition labels. Use the highest-scored primary drawing for shared keys. Expected 2–12 CPU-s and <2.3 GiB RSS with a 4G cap and two CPUs. Floor one read of the 156 MB Stage-1 archive and ~1.4M pairwise overlaps with batched candidate and predicted bit products. No outcome joins. Require matching exact order and signed sources on reuse.

### 2026-12-11 · Registered model comparison before fitting

36154 recovered direct inverse features on all 34,615 candidate keys from the v32 query encoder archive b7969264 and V5 fingerprint archive 0c07d92e. Recomputed scores agree within 2.68e−5 on all 24,230 search keys. The other 10,385 now have direct spectrum evidence. Read 19,039 search drawings from v32's Stage-1 cache and 5,191 from the common cache, extending the latter by 2,601 previously uncached Stage-2 drawings. Output [observations](../../data/tmp/discovery_20261211/choice_observations.npz) bff0a7d0. CPU 3.50s, RSS 1.11 GiB. The direct terms use a separately trained spectrum-to-fingerprint predictor already present in search. Its outputs are correlated with v32. No forward scores are imputed for new writer keys.

Freeze three learned arms against the published global fit. Use its regularized multinomial likelihood including the outside event with unit L2, same lower bounds and fixed additional feature scaling. No tuning. Every key in the 25 search-exclusive plus all-writer shortlist competes. Unselected exclusive keys have no rank in the 25 and truths outside score zero. Full search ranks and margins are computed before this cutoff. Empty writer falls back to search. No model reads query attributes, library, folds, identifiers, assignment, historical offer status, literature features or class. Canonical aggregation by best primary score and earliest distinct writer rank. Seven shared keys had inconsistent or absent formulas, so skip formula features. The original v32 scores can encode priors and the slate may retain older biases.

1. Direct adds relative inverse logit, predicted-bit likelihood, embedding cosine and predicted Tanimoto. Include relative search E likelihood, mass and isotope support where present. Add separate interactions for shared and novel writer proposals.
2. **Competitors** is primary. Add structural support among distinct competitors under soft search and reciprocal writer rank distributions. Use predicted differences on nonshared fingerprint bits scaled by rival separation, including chemical similarity interactions. Let agreement, internal diversity and spectrum confidence modify individual writer and shared-key evidence. Aggregate over rival scores, never a key's input position.
3. Protected applies the additional competitor model features only on writer-supported keys, preserving the remaining search order. A separate stress repeats global and competitors with search logits replaced by negative log midrank to remove incumbent gaps while preserving candidate selections. Direct inverse and E scores remain. This control retains ordinal and upstream search priors.

Use the original five held-out folds and a separate leave-library-out run for all fits, purging merged family relatives in either case. Repeat every comparison with the three exposure families removed before fitting. Assert the primary global scores and refit control reproduce both prior reports. Compare to v32 and both v13 references including all misses. Read .85 member + .15 masked C3 exact plus all six registered secondary views. Use 8,192 paired family resamples per population, conditioning on the fits. Report pointwise CIs and simultaneous exact intervals over every pair of arms on that population, including both split policies, via the centered maximum standardized family bootstrap statistic. Use the full roster as primary. Purged rerun and individual views are sensitivities. Existing adaptation, eight legacy copy exposures and possible non-nested v32 upstream training remain. No held data, leaderboard labels or promotion.

Prediction competitors >global by .003 on exact and >.015 on C3. Expect smaller PUB losses for protected than global. Expect the structural fit to retain an advantage over the corresponding global under degraded score information. Uncertain whether it exceeds v13 raw and doubtful it beats v13 original. CPU only, zero GPU. Analytic floor one projected read, ~1.4M within-query pairs, 156 small convex fits and cluster sums. Prior 18 fits plus I/O took 2.35 CPU-s. Expect 12–50 CPU-s, .6–1.6 GiB resident, 3G cap / 2 CPUs, <.03 CPU-h. Save aggregate data/tmp/discovery_20261211/choice.json.

### 2026-12-11 · Registered read

Job 36169 [aggregate report, coefficients and family intervals](../../data/tmp/discovery_20261211/choice.json) via `python -m scripts.discovery.choice`. All original and exposure-purged global coefficients and grades reproduced. The 156 fits and grading took 4.20 CPU-s, .794 GiB RSS, .60 GB peak anon. Fixed direct terms and rival summaries were computed once per query. The initial estimate scaled the earlier job's I/O and resamples by number of fits, which overstated cost. 36168 passed four tests covering fingerprint and score parity, permutation equivariance, rival changes, rank degradation, control training and family purges.

| Model | Exact | Members | C3 | PUB | np250 | Low lit | High lit | e180 | Heavy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Competitors | .78426 | .81316 | .62054 | .67708 | .97587 | .68492 | .83207 | .81406 | .83903 |
| Direct | .78721 | .81740 | .61614 | .67172 | .97576 | .68910 | .83863 | .81230 | .83544 |
| Protected | .78310 | .81317 | .61271 | .66757 | .97576 | .68390 | .83556 | .80739 | .83376 |
| Global | .78374 | .81506 | .60626 | .66590 | .97576 | .68264 | .83489 | .80751 | .83439 |
| v32 | .77032 | .80948 | .54837 | .68015 | .97587 | .67968 | .82559 | .78688 | .84114 |
| v13 raw window | .78051 | .79792 | .68181 | .63000 | .97980 | .66602 | .80861 | .78832 | .79487 |
| v13 original | .80481 | .82652 | .68181 | .69776 | .97980 | .69083 | .82437 | .78832 | .84550 |

Full 845 (607 members and 238 masked) with 581 merged families. The maximum statistic covers 105 exact contrasts among 15 models including all controls and transferred fits. Intervals conditional on fitted predictions, pointwise unless indicated.

* Primary competitors vs global +.00053 [−.00998,+.01139], simultaneous [−.01776,+.01882]. C3 +.01428 [+.00369,+.02555] and members −.00190 [−.01410,+.01057]. C3 gains fell just short of prediction. PUB +.01118 [−.00094,+.02411] recovers much of the global loss against v32. Vs v32 exact +.01395 [+.00435,+.02251], simultaneous [−.00135,+.02924]. The exact shift required for 80% power in the empirical menu simulation against global is .02250.
* Direct is the highest point estimate, exact +.00347 [−.00126,+.00856] vs global and +.01689 [+.00240,+.03063] vs v32. Both adjusted intervals include zero at [−.00465,+.01159] and [−.00740,+.04119]. Compared to the v13 raw-window replay +.00670 [−.01544,+.02642] and to the original −.01760 [−.03967,+.00228]. Original v13 C3 retains a .06567 advantage over direct. No resolved win over the incumbent.
* Protected gained .00167 on PUB vs global but lost .00064 exact. With incumbent gaps removed, competitors .77180 vs degraded global .77349, Δ−.00169 [−.00885,+.00626], contrary to prediction.
* Holding each library and its relatives out, competitors .77710 and direct .77812 vs global .78043. Competitors still gave +.01666 masked and +.00503 PUB. The member shift −.00686 more than offset those gains. Plain within-library RR for competitors vs global ranges from −.06135 on 59 Spectraverse queries and −.02093 on 45 Pluskal to +.02347 on 60 RIKEN queries. These are correlated, small and heterogeneous samples.
* Removing six owners in the three legacy fit-match families before training and grading, competitors .78683 and direct .78786 vs global .78677 and v32 .77298. Direct vs v32 +.01488 [+.00194,+.02646], simultaneous [−.00544,+.03520]. Direct vs global +.00109 and competitors +.00006. Both negative vs their own leave-library global. This sensitivity leaves earlier model fitting unchanged. These cross-fits cannot validate an upstream model with non-nested exposure. No promotion.

### 2026-12-11 · Post-read diagnostic before attribution

Use the existing fitted logits to locate rank movement with no further training. Compare direct and competitors against global both on primary and leave-library splits. For each truth divide the rivals above or tied with it into three sets, search-only, writer-only and shared. Attribute the RR change by replacing those counts from the two models one set at a time, averaging all six orders. Also partition by which routes proposed the truth. Report aggregate contributions with full denominators and verify they sum exactly to each measured contrast. This is a diagnostic of what changed, with no causal claim about individual input weights. Expect the member transfer loss to concentrate in search-only rivals. Budget 0 GPU-s, projected reads plus fixed scores and integer rank counts ~1.5 CPU-s and .6 GiB RSS floor, expected 2–6 CPU-s and .8 GiB, 3G / 2 CPUs. Output data/tmp/discovery_20261211/choice_attribution.json.

### 2026-12-11 · Rank accounting

36183 [post-read contributions](../../data/tmp/discovery_20261211/choice_attribution.json) reproduced every reported cell contrast without fitting. CPU 1.30s and .863 GiB RSS. 36182 passed five tests, including ties and missing truths. The table allocates the total mean change within each condition twice. Each triple sums to the total up to rounding. “Only” means absent from the other route on this shortlist.

| Contrast vs corresponding global | Total | Answer search only | Answer writer only | Answer shared | Rival search only | Rival writer only | Rival shared |
|---|---:|---:|---:|---:|---:|---:|---:|
| Competitors, masked | +.01428 | +.00347 | +.00726 | +.00355 | +.01052 | +.00106 | +.00270 |
| Competitors, members | −.00190 | +.00470 | .00000 | −.00660 | −.00377 | +.00012 | +.00175 |
| Competitors, PUB | +.01118 | +.00904 | .00000 | +.00214 | +.00242 | +.00166 | +.00710 |
| Leave-library competitors, members | −.00686 | +.00018 | .00000 | −.00704 | −.00296 | +.00015 | −.00404 |
| Leave-library direct, members | −.00517 | −.00051 | .00000 | −.00467 | −.00298 | +.00004 | −.00223 |
| Leave-library competitors, masked | +.01666 | +.00371 | +.00438 | +.00857 | +.01391 | +.00191 | +.00084 |

The transfer loss is concentrated in shared member answers. Both shared and search-only rivals matter, contrary to the prediction that search-only rivals dominate. Writer-only rivals cost essentially nothing in this change. On masked cases the competitor arm improved writer-only answers and helped candidates pass search-only rivals. This points to the uncertainty in updating already-supported structures as a place to focus the next comparison. Conditioning on a key being shared or a member is valid for this external diagnosis only. The fit knows which keys appear on both lists and never knows whether the answer does.
