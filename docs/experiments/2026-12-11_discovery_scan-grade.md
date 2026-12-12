---
date: 2026-12-11
line: discovery
arm: scan-grade
status: completed
result: "38138 TRAIN fold 0 with supplied formulas, n=18,038. Paired RR@25 .525677 vs catalogue .528454, Δ−.002776 [−.006035,+.000445]. Paired vs diagonal on 17,532 multiscan +.001855 [−.000758,.004541]. Both correct on 126 vs 118 of 438 measured pairs."
topics: inverse, architecture, retrieval-recall, eval-protocol, metric-key, shortcut-leakage
code: scripts/discovery/scan_grade*.py
scratch: data/tmp/discovery_scan_grade_20261211/
---

## 2026-12-11 · Can co-variation within a measured scan bundle identify isomers?

### Protocol before scoring

Search found the [spectral alignment stack](../ideas/spectral-alignment-stack.md), the [Protenix analysis at 85767b8](../protenix-review-2026-12-11.md), the confounded [in-context arm](2026-11-30_specuni_incontext-v1.md), [38066](2026-12-11_discovery_isomer-grade.md), [38114](2026-12-11_discovery_isomer-hard-grade.md) and [38118](2026-12-11_discovery_energy-grade.md). No prior scan-grade study found. Aligned collision-energy moments exceeded their sign-flipped control by .015117 RR@25 but exceeded the original catalogue model by only .001281 [−.003135,.005730]. At ≥.65 almost all the advantage over sign flipping came from distant competitors. [38122](2026-12-11_discovery_isomer-exchange.md) separately measured 313 correct assignments among 438 pairs at ≥.65 versus just 118 correct in both directions. No metric on those privileged pairs can estimate the impact on all queries.

**Decision.** Test centered outer products of measured ion rows within each owner, without external spectra. The paired fit projects cross-ion covariance. Diagonal retains means and per-coordinate variances. Use both signed checkpoints from the prescribed independent fits, in order paired then diagonal. Require the same 38043 sampled training support as 38057, no warm start, 1,680 updates on 70,902 TRAIN fitting owners and 424,020 scans per arm. Both evaluate all receiver scans in exactly the original sampler order. Each arm gets its matching scan projection as well as the same original spectral observations. The structure tower sees the unmodified 38064 packed bits. No owner IDs, acquisition IDs, formula, answers or rival metadata enter either encoder.

**Population.** Supply each of 18,038 TRAIN fold-0 queries its known formula. Score the entire frozen catalogue, 8,352 formula groups, 20,785,817 structure representatives and 88,171,434 prices per arm. Use 106,004 receiver scans, 10,668 merged families. Never omit the 446 misses from the primary. Use the same floating-point accumulation, spelling representative, expected tie credit, top-25 cutoff, physical order and layout as 38066. Seal both rows before opening answers, prior scores or grade reports for this run. Check source and release digests, reconstitute 38066 control orders, counts, null, ties and nearest summaries via the unchanged 38114 judge. Require catalogue and contrast aggregates to agree with both archived grades. Old models do not participate in fitting. No protected fold or other data. Repeated TRAIN development with the true formula provided cannot estimate leaderboard performance.

**Primary.** Paired minus archived catalogue RR@25, all 18,038. Mechanism contrast paired minus diagonal. Also report diagonal minus catalogue to quantify what a mean and variance representation gains. Report first, recall@25, wins and harms, full and ≥2-scan eligibility, single-scan complement and nearest Morgan-2 ≥.65 and ≥.80, including the multiscan intersections. Eligibility is fixed by physical counts in the signed input, independent of score or answer. Multiscan does not guarantee variation, and single scans can move owing to changes in shared fitted weights. Include near-only and far-only ranking and symmetric attribution as in 38114. Descriptive forced rotation, uniform owner assignment and excess over the latter on owners sharing a formula. Pointwise paired 95% intervals from 4,096 whole-family resamples condition on these fitted models and fixed candidates. Rotation subgroups use the earlier family sandwich interval. No new policy selection or promotion.

**Reciprocal check.** After freezing predictions, reproduce the [38122](2026-12-11_discovery_isomer-exchange.md) endpoint and score-independent stratum hashes. Keep its 438 supported measured pairs ≥.65 and the nested 169 with equivalent complete acquisition bundles. Within each stratum compare paired, diagonal and catalogue on u+v positive (half credit at zero) and both u and v strictly positive, where u and v are each owner's correct score minus the partner's score. Subtract in float64. Cluster paired 4,096-draw intervals on family components joined through either endpoint, as in 38122. Require exact catalogue assignment and both-correct controls before reporting. This addresses exposure to additive candidate preferences. It cannot remove query-dependent candidate preferences. No centering, reweighting or score adaptation.

**Predictions.** Paired .5320 RR@25, diagonal .5295, +.0028 paired over diagonal on multiscan. Nearest win at ≥.80 .593 paired and .590 diagonal. I expect paired to assign 320 of 438 correctly and to choose both answers in 122 of 438. A resolved gain over diagonal limited to distant rivals would support global recognition without establishing isomer localization. A change in correct assignment with little change to both-correct would implicate candidate preferences as an obstacle to deploying the discrimination. The same restricted pairs cannot establish broad transfer.

### Predicted compute

Cap .06 CPU-h inclusive, two CPUs, 5G host maximum. Synthetic fixtures via cpujob 1 CPU 3G 29s, 2–6 CPU-s and .90 GiB RSS per pass, minimum 1.4 CPU-s and .45 GiB for torch and numpy imports and small states. Include ragged projection, receipt failures, tiled parity, orientation, ties, missing and reciprocal cancellation. Allow separate synthetic adapter and judge checks. Profile only after authorization via mlq priority 2 and gpuscope, 2 CPUs 4G host 8G device 23s cap, three original 262,144-row windows on the signed inputs. Expected 5–12 GPU-s, 4–11 CPU-s, 2.3 GiB RSS, 5.2 GiB reserved. Lower bound ~4s, 1.3 GiB host and 3.4 GiB device for model, receipt, sparse projections and tiled products. Whole issue via same allocation, 50s cap, expected 16–32 GPU-s, 14–30 CPU-s, 2.7 GiB RSS and 5 GiB reserved. Measured 38117 gives a floor near 13s, 2.4 GiB RSS and ~3 GiB allocated for the 23.94 GB read and two 705 MB combined score rows with minimum materialization. Stay under 80 GPU-s including profile. Grade via cpujob 2 CPUs 5G 52s, single BLAS thread, expected 7–22 CPU-s, 1.9 GiB RSS against ~5 CPU-s, 1.45 GiB for checked tapes, masked ranks and paired reductions. Reuse sparse signed geometry and original raw protocol tokens for the reciprocal diagnostic, no new fingerprints. Keep only compact issue and grade receipts after explicit release of the dense tape. Budget one independent proof check via cpujob 1 CPU 2G 16s ~1 CPU-s / .1 GiB RSS, stream hash minimum .3 CPU-s and .02 GiB from 38119.

### 2026-12-11 · Pre-issue checks

[38125](2026-12-11_discovery_scan-rows.md) signed 21e57120 for fit, 4a049a31 for receiver and 8afb7d1c for the consumer. Receiver has 106,004 scans with 14,486,508 nonzeros, 17,532 multiscan owners, 506 single scans and no exact repeats across every scan of a multiscan owner. [38134 fixtures](../../tests/test_discovery_scan_grade.py) passed 7/7 in 1.81 CPU-s, .872 GiB RSS, .45 GiB anonymous. The issuer 039c3c09 checked both ragged projections against dense explicit second moments and all paid candidate scores across reordered queries, including a short last batch. Exact per-batch counts avoid host synchronization. There is no training tail padding in receiver queries.

To clarify the proposed contrast, the [trainer](2026-12-11_discovery_scan-fit.md) uses projected **uncentered** second moments in the paired arm. Diagonal uses the outer product of means plus the exact projected diagonal of the centered covariance. Their difference isolates off-diagonal centered covariance at fixed projection. Separate fitting can change all weights. Receiver observations travel together in the fixed catalogue query permutation with each owner's original physical order. Grade 105c009c includes the same [38122](2026-12-11_discovery_isomer-exchange.md) complete-bundle and close pair definitions, including transitive family clustering, without any privileged preference adjustment.

### 2026-12-11 · 38136 authenticated profile and issue declaration

The lead authorized issue after profile and the separate grade after score freeze and control checks, using [38135](2026-12-11_discovery_scan-fit.md) SHA-256 `ad2f78fdd5c951f128f6aff9a187bcbded918095f9bdf93842ff4d4e9ba937e8` only. 38136 verified both checkpoints and 17,532 multiscan receivers. Three real 262,144-structure windows over disjoint portions of the 38064 physical catalogue took .221/.171/.168s, with .061/.055/.058s summed reads. 4.44 CPU-s, scope 4s, 1.951 GiB RSS, 1.218 GiB anonymous, 4.908 GiB allocated / 5.621 GiB reserved device memory. No prices published. Estimate issue 16–30 GPU-s, 14–28 CPU-s, 2.65 GiB RSS and 5.7 GiB reserved. Use two CPUs, 3G host and 7G VRAM given measured peaks plus the .657 GiB dense host output. Keep the 50s cap. Combined GPU limit 73s including profile.

### 2026-12-11 · 38138 catalogue outcomes

[38137](../../data/tmp/discovery_scan_grade_20261211/issue/scores.json) sealed both complete FP32 rows. The independent [38138 grade](../../data/tmp/discovery_scan_grade_20261211/grade/grade.json) authenticated both rows before reading answers. It reproduced 38066 top-25 orders, counts and uniform null, all catalogue and contrast means and ties in 38066 and 38114 and the 38122 exchange populations and reference credit. Keep all 10,668 families, 17,592 covered answers and 446 misses. Catalogue had 25 queries with score ties at the answer, paired 28 and diagonal 27. These cells use expected credit under ties. Pointwise 95% intervals below resample whole families, conditional on these models and fixed catalogue.

| Measure | Catalogue | Paired | Diagonal | Paired − catalogue [95%] | Paired − diagonal [95%] |
|---|---:|---:|---:|---:|---:|
| RR@25, all 18,038 | .528454 | .525677 | .524178 | −.002776 [−.006035,.000445] | +.001500 [−.001123,.004121] |
| RR@25, 17,532 multiscan | .536424 | .534008 | .532153 | −.002416 [−.005809,.000823] | +.001855 [−.000758,.004541] |
| RR@25, 506 single | .252292 | .237032 | .247855 | −.015261 [−.030427,−.001124] | −.010823 [−.021334,−.000158] |
| First, all | .402040 | .401098 | .399878 | −.000942 [−.005913,.004046] | +.001220 [−.002914,.005359] |
| Recall@25, all | .846712 | .842998 | .841446 | −.003714 [−.006661,−.000865] | +.001552 [−.000895,.004098] |
| Nearest win ≥.65, 6,343 | .648536 | .648458 | .651926 | −.000079 [−.007832,.007860] | −.003468 [−.010169,.003271] |
| Nearest win ≥.80, 1,032 | .588663 | .582849 | .580426 | −.005814 [−.027659,.015033] | +.002422 [−.014149,.020054] |
| Nearest win ≥.65, 6,123 multiscan | .650280 | .650117 | .653628 | −.000163 [−.008000,.007909] | −.003511 [−.010141,.003437] |
| Nearest win ≥.80, 989 multiscan | .590495 | .582912 | .581395 | −.007583 [−.030514,.015026] | +.001517 [−.015368,.019782] |

Both models fell below the .5320 and .5295 forecasts. Paired improved RR@25 for 3,521 and harmed 3,793 relative to catalogue. Diagonal minus catalogue was −.004276 [−.007234,−.001264] with 3,335 improved and 3,721 harmed. Paired recovered some of this loss on multiscan. The 506 one-scan owners have no off-diagonal covariance signal. The pointwise loss there can arise from changes in fitted weights even when representations agree at fixed weights.

At ≥.65 the paired minus diagonal full-list difference was −.002745 [−.006938,.001601]. Keeping only nearby competitors gave −.005120 [−.008827,−.001329]. The symmetric loss attribution assigned +.004207 extra loss to close competition and −.001462 to distant competition. Against catalogue, paired's nearby-only RR changed by −.000631 [−.004695,.003755] and distant-only by −.004935 [−.010348,.000485]. Diagonal versus catalogue gained .004490 [.000124,.008770] nearby-only and lost .005484 [.000083,.010740] distant-only. At ≥.80, paired versus catalogue full-list RR changed by −.009752 [−.022635,.003781] while nearby-only changed by −.001470 [−.012594,.009027]. The 38118 and 38138 sign and covariance contrasts probe different inputs and different controls.

On the 12,750 owners sharing their formula with another owner, catalogue/paired/diagonal RR@25 was .528310/.526870/.522708. Forced rotation gave .021156/.020647/.020639 and uniform reassignment .140333/.139731/.138617. Excess over uniform increased .003048 [.000582,.005514] paired against diagonal. Against catalogue it changed by −.000838 [−.003937,.002261] for paired and −.003886 [−.006752,−.001020] for diagonal. These intervals use family sandwich estimates. The subset suggests some recovery of the diagonal deficit in spectrum assignment. It does not establish improved identification of the nearest isomers.

### 2026-12-11 · Reciprocal read and interpretation

| Measured pairs | Model | Correct assignment | Correct both ways | Same winner |
|---|---|---:|---:|---:|
| ≥.65, 438 | Catalogue | 313 | 118 | 304 |
| | Paired | 314 | 126 | 287 |
| | Diagonal | 311 | 123 | 286 |
| Complete acquisition match, 169 | Catalogue | 126 | 46 | 121 |
| | Paired | 128 | 46 | 120 |
| | Diagonal | 131 | 42 | 123 |

The first group covered 804 owners in 318 connected components, 119.0 effective. The complete subgroup covered 326 in 150 components, 120.5 effective. Paired gave 314 assignments versus the forecast 320 and 126 both-correct versus 122. Paired minus catalogue assignment +.002283 [−.030999,.036631], both +.018265 [−.010057,.050078]. Both-correct changed on 44 pairs, 26 improved and 18 harmed. With complete matches it changed on 20 pairs, 10 improved and 10 harmed. Paired minus diagonal both-correct +.006849 [−.023824,.035088] and +.023669 [−.018293,.068077] respectively. The modest reduction in same-winner counts is shared by both new fits. Neither the larger catalogue nor the narrow matched assignment assay establishes a gain from the off-diagonal component.

This particular input compresses scans into 2,048 nominal fragment and loss bins and projects the second moment to 24 by 24 without conditioning each ion relation on the candidate. Co-variation mixes acquisition conditions with chemical changes. This comparison leaves finer physical resolution, matched-condition alignment and interactions tied to candidate-specific fragment alternatives open. The catalogue baseline remains the stronger measured system in this comparison. No leaderboard or independent confirmation claim.

### 2026-12-11 · Costs and retained evidence

38137 used one 23.94 GB stream, 2,540 tiles and 234,695,464 rectangular positions per arm, retaining the exact earlier arithmetic over 88,171,434 paid comparisons. Core 12.897s with 3.775s summed reads. Scope 16s, process 16.20 CPU-s, 2.632 GiB RSS, 1.900 GiB anonymous, 4.908 GiB allocated / 5.621 GiB reserved VRAM. Profile plus issue occupied about 20s measured inside scopes and 30s of coarse GPU service samples. 38138 took 6.73 CPU-s and 1.828 GiB RSS / .509 GiB anonymous. 38139 checked the signed receipts, linked code and old control outcomes plus the full payload hash before retiring the authorized 705,371,472-byte transient, .344 CPU-s and .020 GiB RSS. Total including fixtures and GPU-side processes ~29.52 CPU-s (.0082 CPU-h). No remaining need for prior dense catalogue, score or feature files by this study.

- Issue receipt 4,315 bytes `c41d261a0327d3f6caab236dd01bb351040f4c24ba36549092ff5fb4f6401c3e`
- Paired grade 95,795 bytes `cd0413542caea8dd3678ae580c5f23b23f956b4da9839128141d06f4d8af891e`
- Retired price hash `428320d8ca542485202eddeecf84b294443f08aec6d692ee2ffef0bc31bb8e66`
