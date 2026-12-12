---
date: 2026-12-12
line: discovery
arm: path-alias
status: completed
result: "39205–08. Two cuts vs smooth one-cut Δ+.02576 [+.02227,+.02924] supplied, +.02038 [+.00376,+.03701] historical. Split 4,155/14,662 exact aliases but their firsts broke 22–22. On 160 matched alias pairs the isolated increment assigned .575."
topics: inverse, architecture, dev-panels, eval-protocol
code: scripts/discovery/path_alias.py, tests/test_discovery_path_alias.py
---

## 2026-12-12 · Do two-cut ions resolve the remaining equal-coverage confusions?

Search for ion-two-cut and path-reader found [physical K2 incidence](2026-12-12_discovery_ion-two-cut.md), [packing](2026-12-12_discovery_cleavage-two-pack.md) and the [path reader's forecasts](2026-12-12_discovery_path-reader.md). [39036](2026-12-12_discovery_context-spectra.md) found that measured reciprocal examples with identical single-cut descriptors remain assignable in 77% of complete bundles by the whole model. [38973](2026-12-12_discovery_context-grade.md) found little corresponding improvement on all the 14,662 such answers and rivals from localized atom context.

Keep both original menus, first-bridge 96-bit signatures and full assignment-equivalence witnesses locked. A pair separates by K2 coverage if the union of both sorts of second cuts adds a previously unsupported measured peak to exactly one drawing. Compare chain and ring opening coverage independently, separately checking products that already have a K1 explanation. Classify additions that only favor one side versus new peaks on both sides. Report, among exact bridge witnesses, how often K2 separates the answer, and claims on true candidates versus rival candidates. Condition on measured opportunity counts and oxygen vs nitrogen counts from the intact inventory to examine chemical shift across the two corpora. These use the answer only as a reporting stratum. Count identical K2 coverage separately from exact representation equivalence. No model outcomes in this first measurement.

Forecast 40–80% of supplied exact witnesses and 25–65% historical gain at least one distinguishing measured peak, more via rings than chains on the supplied formulas. Expect at least twice as many true-side-only new-peak decisions as rival-only on supplied, a smaller imbalance on historical and least on masked C3 generated products. Later, after fixed-issue grading, measure which subgroups gain from the registered K2 trial and whether distinct new coverage accounts for most top-one rescues against the paired reader. Retain strict and tied decisions separately. No model fitting, reserve or promotion.

CPU fixtures via cpujob two CPUs 3 GiB 33s, forecast 4–9 CPU-s (.0025 CPU-h), 1 GiB RSS vs imports 2s and .45 GiB. Production coverage counts through cpujob two CPUs 5 GiB 44s per role, estimate 11–18 CPU-s (.005 CPU-h), 3.5 GiB mapped RSS and .95 GiB anonymous vs 38938 6.78s and 2.57 GiB plus 1.42 GB of K2 event digests and direct sparse positions. Profile the first ordinal block before the remaining blocks. No new structure parsing or persistent arrays. Later signed post-grade read two CPUs 5 GiB 50s per role, estimate 14–21 CPU-s, 3.8 GiB mapped RSS, 1.2 GiB anonymous vs previous census plus .6s authenticated score tapes and paired comparisons.

### 2026-12-12 · 39122 fixtures and 39123–24 physical signatures

Six fixtures passed in 4.69s and .53 GiB anonymous. SHA e14eb1c6. Production receiver used 80,745 distinct slots, first 4,096 in .248s including specialization, all signatures .447s. 9.12 CPU-s and 2.77 GiB RSS (.75 GiB sampled anonymous). Historical 11,188 slots in .006s, 9.81 CPU-s and 2.39 GiB RSS (.98 anonymous). K2 releases a55b385a and 85d03d9f, measured set hashes abb9d5a1 and 48409a70, group hashes 095f14c2 and 12992b8d.

| K1 comparison | Pairs | Split by additional coverage | Only answer adds | Only rival adds | Both add distinct peaks |
|---|---:|---:|---:|---:|---:|
| Receiver same coverage | 70,096 | 48,615 | 12,894 | 11,794 | 23,927 |
| Receiver full aliases | 14,662 | 4,155 | 1,739 | 1,438 | 978 |
| Historical same coverage | 10,437 | 6,333 | 1,522 | 1,795 | 3,016 |
| Historical full aliases | 2,539 | 1,053 | 321 | 327 | 405 |
| Historical C3 full aliases | 1,014 | 462 | 141 | 129 | 192 |
| Historical np250 full aliases | 369 | 194 | 44 | 72 | 78 |

The supplied representation shift was larger than expected. Only 28.3% of full aliases gain a distinguishing peak. On historical 41.5%. For 4,153 of 4,155 supplied and 1,053 of 1,053 historical, only rings introduce the distinction. Another 693 supplied and 111 historical exchanges introduce a type difference without breaking the union. Including every typed channel even when a K1 explanation exists, coverage differs in 5,182 and 1,194 cases. Other assignments may still differ. The forecast that a unilateral new match favors the answer at least twofold failed. In 1,310 historical exact pairs with more oxygen atoms than nitrogen, 156 add a unique peak only on the answer side vs 186 on the rival side. Equal K2 opportunity counts apply to 14,598 and 2,497 pairs respectively. The issue extends beyond differing numbers of candidate products.

### 2026-12-12 · Comparisons after grading

As a separate diagnostic, compare coupled against [the smooth one-cut reader](2026-12-12_discovery_event-grade.md), 39092–93 immutable. Hold offsets fixed. Compare AUC, likelihood and first rescues on all matched coverage pairs and exact aliases, including newly split cases, ring and chain opportunities and cases with no new support difference. Predict coupled improves over smooth on supplied RR >.005 and split-exact AUC >.015, with little change on unresolved coverage and smaller or reversed effect in oxygen-rich historical observations. Keep source evidence separate from chemical strata. Tests of the added calculations reuse the fixture cap.

### 2026-12-12 · 39160 displacement fixtures

[Supplementary judge](../../scripts/discovery/path_alias_grade.py) SHA 9dbd9576. Seven fixtures passed in 4.04s, .49 GiB sampled anonymous. Load the two authenticated primary grades and 38849 control, reproduce their common orders and re-use one family resample for the eight fixed contrasts with coupled, including paired, environment, independent training and channel erasures. Count a first rescue only when the specific displaced leader was a rival in the named class. Restrict analytic coverage to the earlier 39123–24 partitions. Use per-owner half-credit comparisons within class, and keep counts of strictly switched pairs.

### 2026-12-12 · Before the matched direction check

Search for context-spectra found the [39036 reciprocal controls](2026-12-12_discovery_context-spectra.md). On supplied formulas only, use the same 1,738 measured isomer pairs and 510 complete acquisition matches. This is a check of whether the differential evidence comes from the measured owner, since static opportunities cancel from the sum of opposing margins. Among the 160 complete pairs with at least one full alias, predict greater than .60 assignment credit on coupled minus transfer alone and greater than .55 on the ring increment (coupled minus no-ring). Also contrast the observed-only effects with the ratio of correct assignments both ways, containing the static contribution that need not cancel within one menu. Keep the earlier ≤.0001 numerical tie band on incremental assignments. Split newly supported ions by repeated physical path across scans versus isolated observation, and by unilateral vs bilateral coverage. Use the same product polarity, local cut identities, directed mode, hydrogen shift, carrier and declared adduct for repetition. Repeated one-cut evidence discounting previously hurt [physical readers](2026-12-12_discovery_cleavage-audit.md). Here forecast that the repeated new path signal favors the true direction more often than singleton evidence. No reranking or conditioning of fitted decisions.

Two CPUs through cpujob, fixtures 3 GiB 33s, expected 4–7 CPU-s and .55 GiB anonymous vs 2s and .45 GiB imports. Production single 5 GiB 48s, expected 13–19 CPU-s, 3.2 GiB RSS, 1.2 GiB anonymous vs 39036 13.71s and 2.62 GiB. Reuse the verified scan protocol census without converting raw spectra or computing entropy again. Query K2 incidence only for the 6,952 reciprocal comparisons, profile the first 128 pairs, no new outputs on disk.

### 2026-12-12 · 39205 and 39206 coverage attribution

[39199–39200 grades](2026-12-12_discovery_event-grade.md) 4ac99217 and 57ac13a3. Run `python -m scripts.discovery.path_alias_grade ROLE GRADE_SHA256`. CPU 12.90 and 15.67s, peak RSS 2.87 and 2.46 GiB, .86 and 1.10 GiB anonymous. All common endpoints and leader turnover reproduced. Matched simultaneous 95% intervals among the eight fixed contrasts. Coupled minus environment on supplied formulas +.025756 [+.022271,+.029241], historical +.020381 [+.003757,+.037006]. Joint +.021616 [+.018321,+.024911] and +.008665 [−.013151,+.030480]. Historical transfer C3 +.02430, C2 natural product +.02669 and np250 +.00387. With public offsets +.01816, +.01484 and +.00268.

| One-cut witness and two-cut separation | Directed pairs | Owner AUC environment → coupled | Coupled minus environment interval | Conditional NLL |
|---|---:|---:|---:|---:|
| Supplied same coverage, newly split | 48,615 | .85923 → .87670 | +.01228 to +.02265 | .83241 → .74817 |
| Supplied full, newly split | 4,155 | .71279 → .72592 | −.00129 to +.02754 | .92189 → .90386 |
| Supplied full, still same | 10,507 | .65877 → .66163 | −.00306 to +.00878 | .98669 → .98498 |
| Historical same coverage, newly split | 6,333 | .67054 → .70911 | +.01634 to +.06080 | 2.41385 → 2.44613 |
| Historical full, newly split | 1,053 | .63350 → .64507 | −.02434 to +.04748 | 1.44348 → 1.47377 |
| Historical full, still same | 1,486 | .63739 → .63506 | −.02264 to +.01797 | 1.33095 → 1.32561 |

On supplied full witnesses newly split, owner AUC gained .01313, slightly below forecast. Among 1,739 with unilateral support on the true side, 76 strict reversals correct vs 19 wrong. Among 1,438 with unilateral support favoring the rival, 26 vs 63. Historical 16/14 vs 7/13. The oxygen-rich historical AUC forecast failed on the 659 newly split comparisons, +.02024 vs −.02355 on 290 with more nitrogen. The latter include 92 owners. Historical oxygen-rich conditional NLL increased 1.618→1.634.

On supplied 970 first rescues vs 387 losses, same one-cut peak coverage for the displaced rival 320/191, newly split among them 210/103. Full aliases account for 83/79 with 22/22 newly split. Historical 29/17, same coverage 10/6 with 7/2 newly split. Full aliases 1/4 with 1/1 newly split. Against the earlier paired reader, supplied 235/120 first changes involved new support among same-coverage comparisons, full aliases 27/27. Thus the main gain on supplied comes from discriminating candidates already distinguishable by one-cut features. Counting assignments newly available in isolation would overestimate the benefit on the closest isomers.

### 2026-12-12 · 39192 fixtures and 39208 reciprocal assignment

[Matched direction check](../../scripts/discovery/path_alias_direction.py) SHA 61ed6baa. Nine tests passed in 7.83s, peak .53 GiB anonymous. Run `python -m scripts.discovery.path_alias_direction RECEIVER_GRADE_SHA256`. Support counts hash b1c44ada, first 128 pairs .0036s, all requested incidence .0374s. 13.52 CPU-s and 2.65 GiB peak RSS, .89 GiB anonymous. 1,738 reciprocal pairs have four measured owner and drawing combinations each, giving 6,952 combinations in total. The opposing margins cancel purely static preference terms. A structure-specific rate multiplied by an owner-dependent reliability weight can survive this cancellation.

| Complete acquisition pairs | Count | Coupled assigned | Both correct | Coupled increment | Smooth one-cut increment | Ring increment | Chain increment |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 510 | .91176 | .67843 | .83725 | .77745 | .55392 | .76176 |
| Distinct one-cut coverage | 270 | 1.00000 | .98148 | .98889 | .98889 | .56667 | .88519 |
| Full aliases | 160 | .77500 | .26250 | .57500 | .48438 | .55625 | .57188 |
| Full, at least one new distinction | 37 | .83784 | .37838 | .62162 | .45946 | .64865 | .54054 |
| Full, still equal coverage | 123 | .75610 | .22764 | .56098 | .49187 | .52846 | .58130 |

Coupled and environment increments subtract the transfer margin. Ring and chain increments subtract the corresponding erasure at fixed weights. The .60 assignment forecast on 160 complete full aliases was high. Isolated ring met the .55 point forecast with four ties. The 130 examples with no family reuse yield .569 and .562 respectively. On the 367 full aliases sharing any acquisition protocol, .567 and .512. Shared full witnesses were substantially more identifiable via the earlier donor evidence (.698). Neither comparison establishes large-sample differences.

On all 1,020 complete directions, replicated unique K2 peak counts favored truth 394 times vs 207 against. For singleton peaks 282 vs 220. On the 320 complete exact directions only 38 showed replicated exclusive paths, 21 vs 17, and singleton counts were 15 vs 17. Across 794 exact directions with or without protocol match, replicated 42 vs 41, singleton 41 vs 42. Additional peaks are more informative overall when replicated. A blanket replica bonus is particularly poorly motivated among the exact aliases. These exposed comparisons involve no complete natural-product or GNPS matches and cannot establish the direction of a deployed effect.
