---
date: 2026-12-12
line: discovery
arm: observed-acquisition
status: completed
result: "39687/88. Raw products scan vs repeat .72235 vs .71921 on 1,438 prospective (+.00314 simultaneous 95% [−.00462,+.01090]), .47644 vs .48724 on 845 historical (−.01080 [−.02537,+.00377]). Historical singles account for eight net first-place losses across formulas."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_acquisition_grade.py
scratch: data/tmp/discovery_observed_event_20261212/acquisition_hazard_issue/
---

## 2026-12-12 · Does the scan-specific opportunity model separate raw competitors better?

Search for acquisition-hazard, observed-orbit and 38539 located the [trained reader](2026-12-12_discovery_acquisition-hazard.md), [39577 direct comparison](2026-12-12_discovery_observed-orbit.md) and [the FIT proposal dependency](2026-12-12_discovery_fit-prior-exposure.md). Score the frozen acquisition model `d340ca8593ba7db759a5245f8ed93b430b1427df42e3a02ec4e3751ef6970bfd` under the same full and products raw menus as 39577. No candidate, prior or family changes. This producer still inherits the earlier FIT sampler. Never open protected roles or test labels.

Before opening any labels, require repeat corrections bitwise identical to 39322 on all four supports. Recheck the paired, hazard and repeat grades. Primary products scan minus repeat, with scan minus bundle isolating response to assignment of peaks to acquisitions. Retain metadata, public and erased controls. Use the same 8,192 family draws and historical .85 member / .15 masked weighting. Require 34 standard contrasts plus metadata, bundle and public vs repeat under each policy, 40 simultaneous comparisons per role. Report all 1,438 prospective and 845 historical owners with every miss zero. Inspect single, multi, historical heavy550_notwin and source cells descriptively, including formula and structure NLL on retained answers only.

The parent forecast is .728 vs .719 prospective and .503 vs .487 weighted historical. My forecast before issuing is .722 prospective and .492 historical, with scan exceeding bundle by .002 prospective and .004 historical, multi-scan +.006 vs repeat and single within .003. Heavy .50 vs .490. The assigned-energy response should be most useful on multiple acquisitions. Collision energy inconsistency and sparse count regimes may limit transfer.

39577 is the real-path profile. Same two raw roles, two policies and frozen physical controls, six acquisition responses vs seven orbit responses. Use mlq priority 2 and gpuscope, 2 CPUs, 4 GiB host, 5 GiB VRAM and 35s limit. Forecast 14–24 GPU-s, .006 CPU-h, 3.3 GiB peak RSS, 2.5 GiB anonymous and 3.2 device against 39577's 13.75 CPU-s, 3.20 RSS and 2.18 anonymous, 1.74 reserved. Floor one physical assignment read and ~6s arithmetic plus ~6s imports and verification. Fixtures via cpujob two CPUs, 3 GiB and 28s limit, .002 CPU-h and .7 anonymous vs 2s / .45 GiB imports. Two independent grades via cpujob two CPUs 5 GiB 46s each, forecast .006 CPU-h and 3.1 GiB RSS / 1.6 anonymous per role vs 39598/99's 15.31–17.47 CPU-s, 2.99 GiB RSS and 1.40 anonymous, omitting the orbit count lookup.

### 2026-12-12 · Raw development scores and checks

[39666 signed corrections](../../data/tmp/discovery_observed_event_20261212/acquisition_hazard_issue/issue/receipt.json) `d2ff498b2a752f447edc2a9c761c5292dcad7a3b1a045222661be4137a9113e0`. Cold history full 3.61s, remaining cases 1.27/1.22/1.43s. 14.52 CPU-s, 3.27 GiB RSS, 2.29 anonymous, .943 device allocated and 1.77 reserved. Of 88,947 historical and 146,790 prospective common owner and structure pairs under different policy batching, scan, bundle, metadata and erased agree exactly. Public and repeat have maximum deviation .00000763, RMS ≤2.42e−8. The separate comparison to 39322 on identical supports passed bitwise across all four repeat tensors before either grade. 39685 passed four tests including one-bit corruption, restricted roles, 40 comparisons and assignment of first-place changes to formulas. .63 GiB anonymous.

[39687 history](../../data/tmp/discovery_observed_event_20261212/acquisition_hazard_issue/history_grade.json) `0af481a9` and [39688 prospective](../../data/tmp/discovery_observed_event_20261212/acquisition_hazard_issue/prospective_grade.json) `722d2c41` verify paired, hazard and repeat credit, original population, answer and family digests. Respectively 15.06/13.43 CPU-s, 3.04/3.00 GiB RSS, 1.34/1.42 anonymous. The file cache took total cgroup use to 4.75 GiB, inducing reclaim under the 5 GiB cap. 14,754,495 bytes retained including both grades.

|RR@25|Repeat|Metadata|Bundle|Scan|Public|Erased|
|---|---:|---:|---:|---:|---:|---:|
|Prospective full|.71507|.71414|.71380|.71888|.71220|.71372|
|Prospective products|.71921|.71808|.71836|.72235|.71888|.71894|
|Historical full, weighted|.48643|.48278|.48517|.48190|.48157|.46186|
|Historical products, weighted|.48724|.47948|.48056|.47644|.48235|.46550|
|Historical heavy550 products, 79|.48976|.52450|.52712|.50227|.54474|.43681|

Products scan minus bundle was +.00399 [−.00225,+.01023] prospective and −.00412 [−.01905,+.01080] historical. Full scan minus repeat was +.00381 [−.00465,+.01228] and −.00453 [−.01920,+.01015]. Full scan minus bundle was +.00508 [−.00186,+.01201] and −.00327 [−.01671,+.01018]. All intervals are simultaneous across the 40 contrasts in each role. The historical products decrease vs repeat has pointwise 95% [−.02013,−.00205], simultaneous [−.02537,+.00377]. No clear gain across populations. The 238 historical masked C3 answers are absent from both menus and all arms score zero there.

### 2026-12-12 · Where the rankings changed

Products only below, descriptive unweighted strata. A rescue moves the correct drawing into first place, a loss removes it. Across formulas counts the subset with a wrong formula in first place on the losing side.

|Group|n|Repeat|Bundle|Scan|Scan vs repeat rescues/losses|Across formulas|
|---|---:|---:|---:|---:|---:|---:|
|Prospective multi|1,228|.75515|.75533|.75922|17/13|1/1|
|Prospective single|210|.50901|.50216|.50675|4/4|1/1|
|Historical multi|620|.43490|.43145|.43049|5/11|2/2|
|Historical single|225|.34804|.33635|.32591|2/12|0/8|
|Historical np250|99|.63277|.60704|.59674|1/8|0/5|
|Historical C2 natural products|381|.49701|.49779|.48113|3/16|0/7|

On prospective multi, the 16 rescues and 10 losses vs bundle all occurred within a formula. The gain over bundle on the 700 Enveda-180 cases was +.00599, with 11 rescues and four losses, also entirely within formula. Other source deltas vs bundle were +.02575 for 38 Enveda NP examples, +.00018 for 400 GNPS and +.00163 for 300 MassBank. On historical multi, scan and bundle exchanged seven rescues for seven losses. Historical singles accounted for 10 of 16 net first-place losses vs repeat, including all eight net losses across formulas.

On retained answers, formula and within-formula structure NLL in nats split the effect. With repeat → bundle → scan, prospective (1,233) formula .1454 → .1515 → .1621 and structure .8161 → .8045 → .8090. Historical (519) formula .6995 → .6023 → .7208 and structure 1.8548 → 1.7281 → 1.7094. Heavy (70) formula 1.8323 → 1.1653 → 1.8195 and structure 1.8942 → 1.6292 → 1.5497. On heavy, scan lost three first places vs bundle, two across formulas, and rescued none. Improved probability for the correct structure conditional on formula can coexist with worse formula odds.

The historical forecast missed by −.01556. Separately fitting scan and bundle conflates assignment with parameter changes. They chose different top candidates even on 41 of 225 historical singles where assignment cannot vary. A cleaner follow-up would collapse the scan mixture to its per-owner mean under the same fitted weights, requiring unchanged singleton behavior, and score the effect separately on formula odds and conditional order. These are exposed development measurements with original FIT proposal dependence.
