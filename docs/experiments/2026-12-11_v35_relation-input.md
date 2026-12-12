---
date: 2026-12-11
line: v35
arm: relation-input
status: completed
result: "On 845 owners, 1,755 of 691,871 pairs identical after V35 normalization and masking, spanning 132 slots and 6 owners. All lacked active matches. Float32 added 3 ties, clipping and weight masking added zero."
topics: architecture, forward-model, neural-ranker, eval-protocol
code: scripts/v35/relation_input.py, tests/test_v35_relation_input.py
scratch: data/tmp/v35_relation_input_20261211/
---

## 2026-12-11 · Which structure distinctions survive into ion comparisons?

[Graph refinement](2026-12-11_v34_degeneracy-count.md) separates all 691,871 within-owner pairs by round eleven. [Scale mismatch](2026-12-11_v35_scale-mismatch.md) shows the extractor keeps globals from the full pack, with a separate cap of 48 selected ions. [Likelihood scale](2026-12-11_v35_likelihood-scale.md) finds a much narrower leader gap than on fit choices. [Lineage](2026-12-11_v35_lineage.md) reports 114 identical-input comparisons that acquire tiny numerical order differences. [Fingerprint collisions](2026-12-11_v35_collision-grade.md) concern a different representation. The [Protenix review](../protenix-review-2026-12-11.md) motivates the new [relation network](2026-12-11_v35_relation.md). Exchanging candidates with identical physical features at every aligned ion in every scan cannot change the inputs of an equivariant network. Count exactly where the available distinctions end, including the effect of normalization and scan coverage. This is a label-free information audit of the issued tapes. No grades, models, protected data or candidate identifiers as features.

### Prediction before analysis

Use only the authenticated corrected 22df6343 observation and global arrays and the 7bf65f43 slot-to-scan assignment. Validate each complete owner × candidate × acquisition mapping including row identity and centroid positions. Keep all 845 development owners, 34,615 slots, 2,053 scans and 84,107 occurrences. The issued rows preserve measured ion order. Source centroids, omitted fragment alternatives and the unprojected latent states are outside this audit. No inference about where information was lost before the tape beyond the graph-separation result.

For each owner intersect the within-scan equivalence relations, preserving all acquisitions, candidate identities and ion order. First compare all issued physical channels, then remove candidate-specific rounding of the repeated measured weights, then compare full V35 features on ordinary CPU and the [reciprocal/rounded-root control](../../scripts/v35/lineage.py). A separate control removes normalized peak rows with common zero weight. Report globals alone, scalar likelihood, match/support patterns and local features separately. Do not turn a tiny score tie or a common match pattern into a claim of full indistinguishability. Include no-ion scans via their globals. Compare disjoint newly collapsed pairs at each stage, checking that exact identity never splits under deterministic preprocessing. Check rows with any actual match and groups with nonempty acquisitions separately.

For an exact equivalence class of size m, count m(m−1)/2 unresolved pairs. Count owners and slots with any unresolved rival and total distinguishable classes. Classes divided by slots is the identification ceiling if a uniformly chosen original slot is encoded by its anonymous input, then decoded with knowledge of its class. No leaderboard or actual target prior is assumed. Count near matches separately by maximum absolute difference across every normalized channel at matched positions ≤1e−6 and ≤1e−3, excluding exact pairs. Near is not transitive and will never be used for an identification ceiling. Avoid pair materialization using exact row groups and sorted coordinate-range windows on one machine word per candidate.

Predict exact aliases in fewer than 5% of owners and over 100 pairs after normalization, mostly already present upstream in the physical observations. Predict common measurement weights will cause some further merges. Expect fewer than 1% of pairs within 1e−3 after normalization. Compare scan-local losses against those that persist across all acquisitions.

Fixture CPUjob 1 CPU/2G/36s, floor 1.5 CPU-s and .4 GiB imports, expect 3–9 CPU-s (.0025 CPU-h) and .75 GiB RSS. Complete read CPUjob 2 CPUs/3G/64s, minimum one 208 MB mapped pass and float32 reductions over 3.25M selected observations plus imports and one bounded working batch, ~3 CPU-s and .7 GiB RSS. Expect 6–22 CPU-s (.0062 CPU-h) and 1.15 GiB RSS. No GPU. Keep an aggregate report only.

### 2026-12-11 · Fixture correction

37639 passed 16 cases and caught an invalid synthetic expectation in two zero-ion examples. The examples supplied positive smooth log masses. V35 maps positive values of that channel to zero, so the intended distinctions vanished. Use physically valid negative log masses to test global-only separation. No real input read yet, same budget.

### 2026-12-11 · Signed comparison

37641 passed 18 [fixtures](../../tests/test_v35_relation_input.py) in 1.43 pytest seconds, .41 GB sampled anonymous. 37642 measured the [full report](../../data/tmp/v35_relation_input_20261211/report.json) SHA-256 5b12c0a7fd9f4d103a06e9b8b0f51758ed54cb515a69a5acde037c46f15f0c43. Scope 1.10 CPU-s, .39 GiB anonymous. Process 1.72 CPU-s, .90 GiB peak RSS. The CPU cost fell below estimate because the range intersections stop when only the exact equivalence class remains. Exact grouping compares finite rows in full with signed zero canonicalized, no lossy hash or numerical tolerance. All 2,053 acquisitions, 84,107 occurrences, 3,245,385 selected rows and 691,871 within-owner pairs were covered. The projection authenticates the positional alignment of selected rows and slot assignments. It does not export individual measured m/z values to independently audit the upstream centroid selection.

Across all acquisitions, among 845 owners and 34,615 keys, count pairs that remain identical on the indicated features and slots involved in at least one such pair. Features use their own axes. The last four rows form nested equivalence classes. The normalization uses the [CPU reconstruction](../../scripts/v35/lineage.py) of reciprocal and square-root arithmetic. This is a numerical control, not a claim that the exact GPU intermediate was archived.

| Available coordinates | Owners | Slots | Pairs | Distinguishable classes |
| --- | ---: | ---: | ---: | ---: |
| Matched ion indicators | 845 | 24,502 | 170,305 | 14,354 |
| Predicted ion probabilities | 15 | 349 | 5,606 | 34,281 |
| Scalar Forward likelihood | 7 | 139 | 1,967 | 34,486 |
| All globals | 6 | 137 | 1,854 | 34,488 |
| Local ion rows, measurement weight shared | 12 | 330 | 4,615 | 34,310 |
| All issued channels | 5 | 129 | 1,752 | 34,498 |
| Single common observed weight per measured ion | 5 | 129 | 1,752 | 34,498 |
| All normalized channels | 6 | 132 | 1,755 | 34,496 |
| Positive-weight normalized channels and globals | 6 | 132 | 1,755 | 34,496 |

Ordinary CPU normalization has 1,763 exact pairs. Eleven are tied only there and three are tied only in the reciprocal/root control. At the active inputs, another 507 pairs are within 1e−6 on every aligned coordinate and another 608 within 1e−3, both versus exact equality. The second includes the first. These pairs have distinct inputs. Equal slot count classes divided by slots gives 34,496 / 34,615 = .996562 hypothetical uniform-key resolution. A network can fail to use even large differences. This ratio has no interpretation as leaderboard accuracy or actual target coverage.

All 1,755 exact active collisions lack a single active matched explanation on either candidate in any scan. Two owners collapse completely. One with no positive-weight ion contributes 820 pairs. Out of 13,219 owner pairs indistinguishable on at least one scan, 11,464 separate when another acquisition is retained. Across 1,681,201 within-acquisition comparisons, 22,720 were already identical, 43 more coincided after weight sharing and 54 more after normalization. Per-scan collisions remain in 60 acquisitions. Common weights added no collisions surviving all acquisitions, contrary to the prediction.

Of 79,233 real selected ion positions, 3,061 (125,501 expanded rows) in 546 scans have common observed weight zero. At 57 such positions the other normalized coordinates vary between candidates. Removing them as padding did not make any additional pair identical even within a single scan. All 18 scans without any positive weights had no exported ion positions at all. They still contributed globals. Forty-five scans lacked an active matched explanation from any candidate.

The examples test three distinct paths. Two residuals of 11 and 12 saturate identically after normalization. At common weight zero, two different peak likelihood ratios can disappear despite valid measured positions. For three otherwise identical drawings, a zero-ion acquisition with one different global term resolves two ties and leaves one.

### 2026-12-11 · Precision attribution after census

The three extra normalization ties may come from clipping, masking unsupported cells or float32 operation rounding. Recompute a lossless representation of normalized values before finite arithmetic, keeping pre-scaled values under monotonic transforms and applying their exact saturation limits. Report input channels that vary inside newly identical classes. Independently reconstruct the masks per acquisition without padding. [Earlier BF16 witness](2026-11-20_legacy_frozen-f-step-4737-precision-on-the-21961-fixture.md) concerns Forward itself. Here [the relation fit](../../scripts/v35/relation_fit.py) autocasts the learned projections to BF16 and the [relation](../../src/casmi/v35/relational.py) adds a float32 raw likelihood skip. Stress the observed Direct inputs by BF16 rounding the candidate-specific learned inputs, and separately retain the unrounded skip. Predict a larger number of BF16 learned-input collisions than exact, especially for candidates lacking any observed match. This is a precision sensitivity diagnostic on the same issued Direct grid, no fit or training-grid claim. Record anonymous class multiplicities, no identifiers. Secondary comparison only.

CPUjob for [precision](../../scripts/v35/relation_input_precision.py) under two CPUs / 2G / 28s. Floor .9 CPU-s/.6 GiB RSS from the mapped evidence and one complete preprocessing pass, forecast 2–7 CPU-s and .95 GiB RSS. Combined tests, one CPU/2G/27s, floor .8 CPU-s/.35 GiB imports, expect 2–5 CPU-s and .7 GiB. Zero GPU.

### 2026-12-11 · Attribution and interpretation

37655 passed all 20 fixtures, 1.45 test seconds and .41 GB sampled anonymous. 37656 produced [precision.json](../../data/tmp/v35_relation_input_20261211/precision.json), SHA-256 d56380b43dccbf072a3e334c74da2ed335224c68c386be17c029f35373f5bada, 6,208 bytes. Process 1.86 CPU-s, .78 GiB RSS. Scope 1.21 CPU-s and .31 GiB anonymous. Independent unpadded per-scan comparisons reproduced the shared-weight, normalized and active counts and class summaries in 37642.

The 34,496 active classes include 34,483 singletons, three doublets, one triplet, two quadruplets, two groups of five, one group of seven, two of eight, and two of 41. The two complete collapses account for 1,640 / 1,755 pairs. No structure, role, source, rank or key bias was used to break any tie. Only 352 of the 34,615 slots lack an active explanation in all acquisitions. They form 5,606 within-owner pairs with each other.

The lossless monotone control applies the same masks and saturation points, retaining unscaled coordinates under one-to-one transforms. It adds zero collisions after sharing the measured weights, at both scan and owner levels. All 54 additional scan-level ties, including the three that survived all scans, arise under float32 arithmetic. Among those three, the original peak log likelihood differs on three pairs and the global observed log likelihood on one of the same three. Maximum raw channel span 4.76837e−7. No other original coordinate differs there.

| Precision stress on Direct inputs | Owners with ties | Slots with rivals | Pairs | Classes |
| --- | ---: | ---: | ---: | ---: |
| Normalized float32 active evidence | 6 | 132 | 1,755 | 34,496 |
| If both learned input projections read BF16 | 9 | 163 | 2,342 | 34,467 |
| BF16 learned inputs and original raw skip | 7 | 139 | 1,967 | 34,486 |

The BF16 branch adds 587 exact ties across acquisitions. In 586 of the 587 neither endpoint has a matched active observation. Keeping the float32 likelihood skip eliminates 375 of the additional ties. The remaining set coincides exactly with the scalar-only equivalence relation, since scalar equality is required and its count is the same. These are counterfactual input collisions on development slates. No model calculation, fitted precision effect, actual training population or GPU numerical matching is asserted.

A larger network preserving the same symmetries cannot restore missing distinctions for identical ordered inputs. The primary exact-collision failure on this tape precedes normalization and concentrates in unmatched evidence. The tape cannot identify whether the lost distinction first vanished in scoring, centroid selection or extraction. Candidate relations may make better use of differences already present. Even perfect exploitation of the common-weight raw distinctions would only separate three further pairs here. The 11,464 pairs separated by another acquisition make keeping every real scan a much stronger protection against ties on this sample. No actual answer or leaderboard effect follows from these counts.
