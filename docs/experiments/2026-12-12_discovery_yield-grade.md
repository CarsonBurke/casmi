---
date: 2026-12-12
line: discovery
arm: yield-grade
status: running
result: unknown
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
