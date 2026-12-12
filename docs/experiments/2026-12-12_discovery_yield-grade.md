---
date: 2026-12-12
line: discovery
arm: yield-grade
status: completed
result: "39313–14. Combined .743288 vs independent .738461 on 18,038 supplied, Δ+.004827 [+.002445,+.007208]. Mixed historical .267650 vs .269942 Δ−.002292 [−.015745,+.011161]. Joint .779269 and .537383."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/yield_grade.py, scripts/discovery/yield_counts.py
scratch: data/tmp/discovery_yield_grade_20261212/
---

## 2026-12-12 · Does additional opportunity induce a spurious price penalty?

Search for yield-grade found none. Search for yield-reader, path-reader, ion-two-cut and unique products found the [latent-yield protocol](2026-12-12_discovery_yield-reader.md), [39199 and 39200](2026-12-12_discovery_event-grade.md), [39205–08](2026-12-12_discovery_path-alias.md), [39213–14](2026-12-12_discovery_observed-path.md) and the [signed product coordinates](2026-12-12_discovery_ion-two-cut.md). In 39200 coupled gained .07981 RR on historical answer drawings with fewer bridges than median competitor and lost .01734 on those with more. On the 79 heavy550_notwin menus independent joint .5311 vs .5821 paired joint. Different upstream raw-search outcomes are handled by a separate grader.

Use the locked [event judge](../../scripts/discovery/event_grade.py), same two exposed menus and tenets of 39199–39200. The issuer specifies contrasts with combined versus the immutable independent K2 decision primary. Verify previous logits and outside scores when repeated. On 18,038 supplied formulas predict .744 yield, .743 repeat, .750 combined, .785 combined with public offsets. On 845 mixed historical .282 and .555. Changes in ability to price assignment-free offers or outstanding losses are diagnostics, with no proposal, retrieval, reserve or deployment claim.

Before opening any new trial, fix the best previously priced rival excluding the answer in independent and independent joint for each reached query, using price argmax and lowest slot on ties. Include every rival with identical K1 support and every historical alternative. The sparse count projection has no training consumer. From the signed K1 and K2 releases count non-hydrogen atoms, bridges, all directed two-boundary products, distinct unshifted two-boundary element inventories, measured path identities, measured distinct inventories and peak support. Count identical 16-element inventories once regardless of charge, hydrogen rearrangement, scan, adduct, mode or cleavage identity. Also count distinct K2 compositions previously reachable via K1. Count measured composition and route repetition separately from unique peaks. No structural parsing or resampling.

Stratify by sign of answer minus earlier strongest rival in each comparison, and separately by relative rank of the answer among all live historical products. Include heavy550_notwin, complete and partial support, same coverage, controlled source and historical C3. Compare learned changes in margin and pair AUC vs independent at fixed competitors. Include the original observed score and simultaneous intervals on the primary registered comparisons. These conditional effects do not compare random competitors. Particularly when selecting a strongest rival under the comparator, regression to the mean is expected. All shared-coverage rivals and the all-historical roster provide checks against that bias.

Prediction on 79 heavy historical menus +.04 combined joint over independent joint. Combined on historical transfer gives +.025 or better where the answer offers more distinct theoretical inventories than the highest fixed rival, with a smaller gain when fewer. On K1 coverage ties expect less penalty for the answer with more distinct inventories despite no gain in K2 peak count. Distinguish a change that uniformly favors size on every offer from better conditional pricing. No parameter updates from this comparison.

CPU only through cpujob with two CPUs. Fixtures 3 GiB 40s for each stage, expect 5–10 CPU-s and .7 GiB anonymous vs 3s and .47 GiB imports. Prepare sparse projections once, per role 5 GiB 52s, estimate 11–21 CPU-s and 3.3 GiB RSS with 1.1 GiB anonymous vs 39123–24 ~9s and 2.8 GiB plus signed score checks and the product census. Profile the first 2,048 selected structures. Primary grade 4 GiB 53s each per the event-grade protocol. Supplementary per-role grade 4 GiB 47s, estimate 10–19 CPU-s and 2.9 GiB RSS with 1.1 GiB anonymous vs ~7s and .8 GiB for authenticated metrics and imports. Avoid repeated chemistry work and allocate uncertainty draws only for the predeclared tasks of interest.

### 2026-12-12 · 39264 and 39268–69 signed counts

Six fixtures passed in 7.54s, .59 GiB anonymous. Sparse counts for 97,685 selected supplied slots (91,908 drawings) and all 34,615 historical slots (34,387 drawings), 6,487,883 bytes in total. `counts.json` receipt hashes 5cd923254ef87c429fd744a8678a2a8069429a332b84797a438d7ecc80d656c5 and dcab31437ff1bcdff1bb0f079d6b820951d31bceff64a170cc11f3946199b65d. 39268 first block .012s and full .595s, 9.41 CPU-s, 3.99 GiB peak RSS, .78 GiB anonymous. 39269 .014s and .226s, 11.00 CPU-s, 2.40 GiB peak RSS, .93 anonymous. The larger-than-forecast supplied RSS reflects sparse incidence reads from the full memory-mapped 178M events. Product counts compare both 64-bit words, no hash approximation.

K2 unshifted composition uniqueness 6,272,451/10,257,541 in the supplied selection vs 3,871,126/9,695,240 historical. Measured unique compositions 1,357,512/1,862,571 directed paths vs 868,630/1,766,011. This includes different selection rules. Run the same supplemental diagnostics once on independent vs environment from 39199–39200 and 39092–93 as an earlier reference under the same quotas. Expect a larger penalty with more theoretical products and the same measured peak count on historical, consistent with the heavy regression on actual raw search. Assess the sign on all historical rivals to limit dependence on selecting a rival from the comparison prices.

### 2026-12-12 · 39294 fixtures and 39296/39298 historical controls

[Yield comparison](../../scripts/discovery/yield_grade.py) SHA 4964c95e. Eight fixtures in 3.39s, .52 GiB anonymous. Run `python -m scripts.discovery.yield_grade ROLE` with no grade pin for this control. 39296 and 39298 used 9.13 and 10.32 CPU-s with 1.25 and 2.37 GiB RSS and .74 and 1.08 anonymous. Independent K2 versus environment on historical heavy550_notwin gains .00965 RR without the public offset and loses .02965 with it [−.09574,+.03644], NLL 2.904→3.385. On 184 historical answers with fewer directed K2 products than the median rival, RR change +.04711 and joint +.03352. On 120 with more, +.02133 and +.01972. On 288 answers with more distinct compositions than the median rival, RR change +.02910 and joint +.00896.

| Historical answer vs rival, equal K2 peak count | Directed pairs | Owner-weighted AUC environment → independent | Pair log loss |
|---|---:|---:|---:|
| More K2 paths | 727 | .71214 → .69741 | .75804 → .90531 |
| Fewer K2 paths | 834 | .76991 → .81086 | .82400 → .57384 |
| More distinct K2 compositions | 2,080 | .65813 → .67563 | .89707 → .80096 |
| Fewer distinct K2 compositions | 2,820 | .70686 → .71193 | .72628 → .72063 |
| More paths minus distinct compositions | 2,732 | .69570 → .69109 | .73342 → .79636 |
| Fewer paths minus distinct compositions | 2,186 | .67124 → .69720 | .87412 → .72919 |

On the subset also matching the exact K1 supported peak set the AUC change is −.02588 with more paths, +.05740 with fewer. The supplied analogous subset gains +.00587 with more and +.01818 with fewer. These cohorts differ by chemistry. The historical error is more closely associated with path multiplicity than with many compositionally different possible products. Equal K2 count allows different peak identities. This control cannot say whether chemically distinct paths sharing an inventory should have independent, dependent or indistinguishable rates. Compare the combined and independent models without changing any group on these results.

### 2026-12-12 · 39313–14 primary comparison

39307 sealed 9ab0dbb3 and 2ac835c8 using fit 6a22030c. Receipts in `data/tmp/discovery_event_grade_20261212/yield_reader/{receiver,historical}/grade.json` SHA256 b6340c2e62b71a157b0146e04f7e12ad0ad8b4f20e1c2c5854b49a16afb0d3c4 and 9532aa8cff09b3fe786fe416165f82c6730bf02a213be17d613430a22bcc8711. CPU 14.31 and 13.06s, peak RSS 2.93 and 2.43 GiB and sampled anonymous 1.16 and 1.11 GiB.

| Arm | Supplied RR | Historical mixed | Supplied joint | Historical joint |
|---|---:|---:|---:|---:|
| Independent | .738461 | .269942 | .775802 | .535140 |
| Latent | .740617 | .267322 | .775760 | .537624 |
| Repeat | .741944 | .267572 | .778920 | .537477 |
| Combined | .743288 | .267650 | .779269 | .537383 |
| Fixed | .736275 | .270416 | — | — |
| Isolated | .733667 | .260542 | — | — |

Primary combined minus independent +.004827 simultaneous 95% [+.002445,+.007208] supplied, −.002292 [−.015745,+.011161] historical. Joint +.003466 [+.001116,+.005816] supplied, +.002243 [−.009879,+.014364] historical. On supplied formulas combined outperforms latent +.002671 [+.000459,+.004883] and repeat +.001343 [−.000329,+.003016]. At fixed weights, fixing yield costs .007013 [.004622,.009404] and removing neighbors costs .009621 [.006488,.012753]. On historical neither intervention resolves beyond noise. The combined RR predictions were high. NLL 1.139→1.104 supplied and 4.434→4.357 historical. Joint .979→.951 and 3.473→3.384.

First rescues vs losses 392/285 supplied and 12/14 historical. On full one-cut aliases 71/52 and 2/1. Same-coverage AUC changes +.002139 [−.000682,+.004959] and +.000761 [−.007659,+.009181]. On supplied reader-never +.00596 RR and unseen formulas +.00428. Incomplete scan support +.00774 vs complete +.00480. Historical natural-product C2 −.00637 vs +.00585 joint. C3 −.00208 and +.00122 joint.

### 2026-12-12 · 39320–21 frozen opportunity controls and benchmark variation

Supplementary comparisons used the original 39199–39200 logits. CPU 8.28 and 9.46s, RSS 1.28 and 2.40 GiB with .82 and .96 GiB sampled anonymous. The repeated 39151 independent outputs have identical aggregate RR on both axes and both offsets but 140,756 changed supplied scores (max .009408) and 3,662 changed historical (.000505). Both routes load the same original reader and weights, with no guarantee of deterministic GPU reductions. Check every deployed position, owner credit, uncertainty impact and conditional error before concluding how much this matters. Use the same supplemental quotas per role plus one fixture job. Expect zero paid credit changes, at most five firsts and fewer than 0.5% changed top-25 orders.

### 2026-12-12 · 39320–21 relative opportunities

Run `python -m scripts.discovery.yield_grade ROLE --grade GRADE_SHA256` with the primary receipts above. Fixed comparator is the original 39199–39200 tape. The 79 historical heavy menus gain .00206 [−.02297,+.02710], joint .01027 [−.02217,+.04271], below the .04 forecast. Joint firsts 29→31 and NLL 3.385→3.241. Historical transfer +.02112 on 92 answers above median bridges and −.01710 on 166 below. By count of directed products +.01974 on 120 above and −.01263 on 184 below. Distinct K2 composition count gives +.00555 on 288 above and −.00876 on 433 below. Among 306 answers with more distinct compositions than the prior strongest rival, +.00545 [−.00700,+.01790] vs the predicted ≥.025. Among 385 with fewer −.00267. Supplied +.00680 [+.00365,+.00996] on 7,255 with more and +.00476 on 7,084 with fewer.

On same K1 support and equal K2 peak count, more distinct compositions than the rival improves transfer AUC .61824→.62633 on historical, .71764→.72058 supplied. Fewer distinct compositions .65892→.65630 and .76218→.76066. Historical more paths .55097→.54388, fewer .73986→.71580. Among all historical alternatives with equal K2 peak counts and more redundant paths .69109→.69757. This is a small partial correction. The contrasts do not establish that the primary earlier penalty comes from this opportunity mechanism.

### 2026-12-12 · 39344 and 39349–50 exact order audit

[Reissue audit](../../scripts/discovery/yield_reissue.py) d0eee855. Two fixtures passed in 3.65s and .52 GiB anonymous. Both jobs reused the original independent path reader. On all 2,249,921 supplied and 34,615 historical scores, reissue RMS change 2.78e−5 and 3.00e−6. Above .001 absolute difference 133 and zero, respectively. GPU arithmetic was nondeterministic at this resolution. At both offsets there are **zero** changed top-25 positions, target comparisons, correct-answer ranks or paid credits on either panel. Therefore the paired credit differences and all resampled RR intervals reproduce exactly. Below rank 25, 6 supplied transfer and 3 joint orders, 0 historical transfer and 1 joint changed, all by one adjacent swap each. Mean NLL change at most 2.81e−7, largest individual change .00310. 9.99 and 10.61 CPU-s, RSS 1.42 and 2.40 GiB, .89 and 1.02 GiB anonymous. These controls apply to the exposed scoring tapes only.
