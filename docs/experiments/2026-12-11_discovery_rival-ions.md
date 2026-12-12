---
date: 2026-12-11
line: discovery
arm: rival-ions
status: completed
result: "37997 and 38007, 845 menus. p256 drops 40.75% of high-contrast fragment observations and 7.82% of weight. Coherent same-formula rival deficit .03408 vs shuffled .02778 on 818. Nine ridge inputs, no identification grade."
topics: forward-model, neural-ranker, eval-protocol
code: scripts/discovery/rival_ions.py
---

## 2026-12-11: rival-ions (discovery)

Can one same alternative explain a candidate's unexplained peaks across scans? [37918](2026-12-11_v35_common-forward.md) preserved 11,316,076 scan-candidate-peak cells. [37935](2026-12-11_discovery_common-e.md) pooled to 6,268,106 then scored. The [common choice](2026-12-11_discovery_common-choice.md) head sees two new physical values. [Legacy observation](2026-11-19_legacy_toy-observe.md) found .962 RR for the E180 replicate comparison on measured rivals and withdrew extrapolation to the whole database. [Ion residual](2026-12-11_discovery_ion-residual.md) failed on a restricted challenge set. [Relations](2026-12-11_v35_relation.md) improved local ambiguous RR by .00252 with transfer −.00448. No presumption of transfer here.

Following the [Protenix review](../protenix-review-2026-12-11.md), keep each *same opponent* fixed across observations before reducing. Conditional on observed ions, measure whether an entire challenger explains multiple intense failures together, whether supporting peaks cohere across different measurements and if candidate-specific relative intensities agree. Use the ranker's actual rivals, no true ion or parent labels. A posterior here is a model output. Only the external listwise judge can learn how much to trust it. Preserve the candidate axis, unknown formulas, all menu sizes, common E and Forward release. Avoid answer, identity, prior rank, acquisition source, held score or teacher targets.

Diagnostics without identification grades. Measure candidate-discriminating observed support and intensity mass before vs after E peak selection, explainable disagreement between close rivals and within formulas, spread and residual variance of each column after the two scalar gaps, on complete 845 development input only. Predict E omits over 20% by count and less than 15% by safe weight of high-contrast observations. Expect at least a quarter of within-menu variance in standardized pair evidence left after linear projection against the two supplied scalar gaps. A residual can be noise. No search over identification grades, features and ridge scales freeze before the external judge. The model's coverage of latent missing ions cannot be established here.

All CPU via cpujob, no GPU. A streamed 232 MB authenticated native array plus one menu of at most 41 candidates over 256 peaks per scan and its small pairwise Gram matrix costs .22 GiB mapped plus ~.45 GiB anonymous for numeric and Torch imports. Minimum one pass over 11.3M cells and Gram operations at 41 rivals for ~.9G flop per matrix type. Expect 2–9 CPU-s per full read, 1.4 GiB RSS, .65 GiB anonymous, 3G cap with one BLAS thread. Synthetic tests via cpujob 2G one CPU, expect 1–5 CPU-s .45 GiB RSS vs .5 CPU-s and .12 GiB imports. Total .04 CPU-h including one complete real profile, audit, tests and verification. Read v8 physical arrays, common E and numerical formula slot axis only. No new persistent assets.

### 2026-12-11 · Freeze

37977 measured 2.15 CPU-s including imports, .96 GiB process RSS, .36 GiB anonymous. Before handoff removed row-specific renormalization for comparative weights. Identical explanations with unequal E can otherwise get different scores from the omitted self mass alone. The common measure assigns self zero signed advantage. Job 37981 caught a synthetic oracle mistake in the disjoint example. Each competing explanation loses to another on exactly one ion, so all three tie on maximum loss after centering. 37983 passed 8/8 after correcting the test. No conditional outcomes were read.

Final model SHA-256 05ca35da8e56dbdb11f1639d92b58d52182d04a9e4c3b4d4bdda529ddb9c896f. Job 37985, single BLAS thread, 34,615 by nine float64 matrix SHA-256 c26023888d2c2ced69325f069f768c5e1de45fb7b123c8e646727346a9b323f4. Load .30s, kernel .65s, 1.93 CPU-s total, .95 GiB RSS and .38 GiB anonymous. Within-owner SD .156–.370 at the original scales. Parent calibrates in an independent fit. No coefficient from this diagnostic enters that model.

For the compression comparison use native selection via stock p256 reader with a marker in the peak likelihood to recover retained ordinals. Contrast means posterior range at least .5, with the same check among known formula equals and between the first two E choices (stable graph order resolves ties). Exclude zero-safe-weight peaks and nonfragments under the existing 1.5 Da guard. Measure panel-pooled counts and per-scan-safe mass, coherence of the most intense unresolved peaks against a single rival vs any rival per peak. Within-owner center values then withhold owner index modulo five when projecting each coordinate from the scalar gaps of common_choice. Also report squared deviation for the identical reader restricted to p256 relative to the full coordinate variance, anchors held fixed. No model comparisons on outcomes. CPUjob 3G, one CPU, 37s, predicted 5–19 CPU-s and 1.3 GiB RSS with imports vs ~2 CPU-s and .9 GiB for 37985 alone.

### 2026-12-11 · Physical compression, prior to the external grade

37997 [readback](../../scripts/discovery/rival_ions_check.py) used 4.89 CPU-s, 1.10 GiB RSS and .45 GiB anonymous. The native p256 selector retained precisely 153,066 centroids and 6,268,106 slots × centroids. Two owners have zero usable fragment weights and receive all zeros. Counts below are distinct scan-centroids and fractions of summed measured safe weight, excluding precursors and zero-weight observations.

| Criterion | Owners with ≥1 | Centroids | Dropped by E | Missing weight |
|---|---:|---:|---:|---:|
| Any eligible | 843 | 244,703 | 101,861 (41.63%) | 7.46% |
| Some pair has ≥.5 posterior spread | 833 | 142,670 | 58,139 (40.75%) | 7.82% |
| Some same-formula pair has ≥.5 spread | 825 | 124,691 | 53,094 (42.58%) | 9.06% |
| First two E rows have ≥.5 spread | 457 | 5,738 | 2,300 (40.08%) | 11.50% |

The first two share a known elemental composition in 803/845. Holding the leader and each of its measured deficiencies fixed, compare squared-weight mean (1 − leader posterior) × rival posterior. Allowing a different best rival per peak yields .05719 mean over 843 owners. A single rival for the entire observation gives .04351 (−23.92%), gap >.01 in 266 owners. The direction of this inequality follows from taking a maximum of sums. The size is an empirical contrast.

| Coordinate | SD | Variance left by scalar gaps | Squared change using only p256 / full variance |
|---|---:|---:|---:|
| RMS hard miss against E-weighted challengers | .370 | 46.19% | .28% |
| Maximum coherent intense miss | .320 | 39.77% | .024% |
| Covered mass weighted by posterior rarity | .169 | 73.20% | 1.29% |
| Affinity to normalized signal-density profile | .287 | 32.32% | .36% |
| Recurrent support within an adduct | .156 | 46.84% | 1.06% |
| Repeat-adjusted directional contrast | .362 | 42.56% | 1.26% |
| Same with square-root weights | .356 | 43.47% | 2.75% |
| Same-formula contest | .328 | 85.93% | 1.54% |
| Co-wins minus co-losses across scans | .351 | 45.82% | 1.37% |

The comparison changes only the set of ions available to these nine summaries, holding Forward, E and the full-scan safe weights fixed. It does not rerun E with a different cap. Many dropped observations are weak. Their number overstates their effect on this block. Large residuals can also reflect nonlinear rescaling, knowledge of formula groups or noise.

**Diagnostic stress test.** Hold the E leader fixed and independently permute rival assignments at each fragment 16 times, preserving all within-peak marginal values. Compare actual maximum coherent miss with its randomized counterpart for all rivals, then among same-composition alternatives when there are at least two. Predict larger real coherent support since closely related drawings may miss the same groups of peaks. Separately try a cubic reconstruction with interactions of both scalar gaps and their within-menu midranks. Predict at least 20% residual variance on directional contrast. These are label-free description checks on the fixed head, with no ranker changes. One BLAS thread, CPUjob 3G, 39s, 6–20 CPU-s and 1.4 GiB RSS expected, floor the original 37985 read plus streaming permutation of ≤362M cells and a narrow least squares solve. No p256 reissue.

### 2026-12-11 · Keep the same rival across observations

38007, 4.96 CPU-s and 1.11 GiB RSS, .48 GiB anonymous. The exact output digest repeated. The [nine-coordinate block](../../scripts/discovery/rival_ions.py) retains one alternative across ions. Taking the maximum after summing misses admits alternatives that are each complete drawings. Reassign the identities of rivals independently by ion. Their marginals and the fixed leader are unchanged.

| Opponents | Owners | Observed coherent deficit | Mean over 16 permutations | Across-permutation SD of mean | Observed minus shuffled >.01 / <−.01 |
|---|---:|---:|---:|---:|---:|
| Whole menu | 843 | .04351 | .03578 | .000145 | 146 / 5 |
| At least two known same-composition rivals | 818 | .03408 | .02778 | .000121 | 105 / 0 |

Joint structure remains after restricting formula. A rival tends to explain multiple intense shortcomings of the E leader together more than under independent reassignment. Shared acquisition residuals, differing fragment coverage and broader candidates can do this even when the leader is correct. The table measures model geometry. Its SD describes the finite permutation intervention, not uncertainty over queries.

With both gaps and their midranks, all interactions through degree three and the same held-owner projection, the variance fractions remaining were .426 hard misses, .359 intense misses, .688 rarity, .271 shape, .393 recurrence, .226 directional contrast, .295 breadth, .574 isomer, .368 scan agreement. Contrast with the small squared changes from masking out the tail. If the downstream grade gains little, the data support a specific follow-up. Test, on observed paired spectra of matched same-formula structures, whether the same rival's complementary explanation actually predicts *which graph generated the spectrum*. Control for total fragment coverage and repeated ion dependence. The present observation-only arrays lack predicted unseen peaks and latent fragment ancestry, and the physical weights already condition on E. These comparisons cannot assign observed correctness or locate every lost structural distinction.

The [diagnostic](../../scripts/discovery/rival_ions_check.py) runs as `python -m scripts.discovery.rival_ions_check` or with `--stress`, under cpujob and one BLAS thread. Job 38009 confirmed all ten [synthetic cases](../../tests/test_discovery_rival_ions.py) including a marginal-preserving permutation example and exact recovery of stock p256 ordinals on ties and uneven scan quotas. Peak anonymous .45 GiB, 1.85s pytest. No asset produced beyond the frozen model and record.
