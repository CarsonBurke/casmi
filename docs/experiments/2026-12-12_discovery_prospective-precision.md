---
date: 2026-12-12
line: discovery
arm: prospective-precision
status: completed
result: "400 visible. Fine product and loss separate 27/101 96-signature top-two ties vs 20/23 for shifted controls. At 16 matched-density probes Δ+.07779 vs null −.00041 in disagreement, no outcomes."
topics: architecture, inverse, eval-protocol
code: scripts/discovery/prospective_precision*.py
scratch: data/tmp/discovery_prospective_precision_20261212/
---

## 2026-12-12 · Is high precision a new source of identity distinctions?

Records searches for mass precision, tail inventory, residual and active ions found [39838 physical path ambiguity](2026-12-12_discovery_path-isotope.md), [39821 shared route inventory](2026-12-12_discovery_observed-tail-inventory.md), [39283/84 path mass](2026-12-12_discovery_observed-path-mass.md) and [39865 asymmetric selection](2026-12-12_discovery_prospective-contrast.md). They did not measure the sensitivity of 39303 visible competitive signatures to high-precision residuals. Implement a precision-sensitive test of [measured contrasts](../ideas/measured-contrast-probes.md) on exactly that same frozen 400 × 128 projection and unchanged scores. No outcomes, hidden roles, fitting, query-specific output changes, threshold optimization or promotion.

Use one common physical opportunity inventory. For each event of the original two families, evaluate ±5 ppm direct product residual, then also require complementary loss within 5 ppm of hypot(product, precursor), in Da. Use stored 10 μDa ticks and measured-minus-predicted residuals. Shift product and loss residuals oppositely by ±11.2334 mDa under exactly the same tolerance. All shifts must stay within the original broad candidate window for every precise direct match. Preserve scan, peak power, mode, carrier, isotope route, mass center for tolerance and all admission choices at the same original locations. Require both shifts to remain valid fragment observations, just as in 39806. Associate precision with the K1 and K2 event code separately. Record original and control counts, and a subset matched on local opportunity density. Require at least one candidate with broad support on each of the three endpoints and max−min broad support no more than max(1, 10% of max) candidates. This is a sensitivity population and can exclude strong contrasting marks. Real and shifted endpoints on the same occurrence have correlated errors.

Primary comparison over same-formula pairs tied at the broad original 96. Count new separations due to precision alone on those 96, the same precision on omitted eligible measurements, either, and the union with all broad observations. Also ask which broad full-observation ties can be separated. Report K1, K2, reciprocal recurrence and changed energy, no retained partner and singletons. Report all pairs and the same after-39151 weighting, especially top two and top 25. Control means average both directions, plus a sign-sensitive comparison. Compare the original to each shifted control conditional on the total number of opportunities. Paired 16-probe selection with each shift and a matched control–control selection. Use the same selector as 39865. Estimate signed disagreement each side induces, absolute ratio of control densities and whether disagreement supports the highest scoring or second candidate more often. No causal claims. Scores already use the original measurements, so positive disagreement at the top may reflect the existing scorer.

Predict fewer broad ties newly separated by retained precise marks than by omitted precise marks, at least 10 of the 101 same-formula top-two broad ties newly separable by omitted precision, and positive excess at least .01 of pair mass per selected mark at 16 after matching. Predict K2 responsible for at least half newly separable real pairs. Expect ≥25% of omitted broad distinctions survive at joint precision, and conditional on comparable density the two null signs to differ by <20% in supported candidate-occurrences. Failure of control balance limits interpretation.

The binary 39743 summary discarded correspondence to residuals and routes. Materialize the additional raw event tuples once on those same physical inventories and authenticate equality to 39743. Retain as measured input only for any future audit. CPUjob 3 CPUs 3 GiB 72s, 14–35 CPU-s .0098 CPU-h and ~1.1 GiB anonymous, 1.8 GiB mapped RSS vs 14s and .8 GiB in 39743. Precision comparisons CPUjob 2 CPUs 3 GiB 78s each, 8–42 CPU-s .0117 CPU-h, 1.1 GiB anonymous, 2 GiB RSS vs 6s signed access and ~1.1 GiB. Synthetic fixtures 1 CPU 2 GiB 28s, .003 CPU-h/.75 GiB vs .3 CPU-s/.15 GiB imports. Zero GPU.

## 2026-12-12 · New separations between preferred alternatives

39895 reproduces every 39743 bit before saving 2,289,352 and 20,399,496 added K1 and K2 paths, with residuals in 10 μDa ticks. 39920 passed three fixtures. 39925 checked all six 5 ppm projections. The minimum broad matching headroom at the given shifts is 6.76 mDa. Every eligible shifted precise hit also appears in its separately matched broad inventory. Include exactly 35,171 retained and 348,478 omitted marks admitting both shifts. Joint requires product and complementary loss. Direct requires only product.

Among 27,297 same-formula pairs with identical coarse incidence at every retained location, 4,449 are in the top 25 and 101 are the two leading candidates after 39151 (380 same-formula leading pairs). Post-path pair mass on these ties is 15.560, of which 15.359 lies within 25 and 10.221 on the two leading positions. All weighted values are products of softmax probabilities, summed over the same unordered pairs. The signs in the table shift product mass by ±11.2334 mDa while preserving the parent.

| Joint evidence | Real pairs | +shift | −shift | Real mass | Mean shifted mass | Real top two | Shifted top two |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retained | 2,405 | 1,253 | 804 | .563 | .323 | 6 | 1 / 3 |
| Omitted | 4,385 | 3,408 | 3,746 | 3.292 | 2.792 | 27 | 20 / 23 |
| Either | 5,474 | 4,055 | 4,073 | 3.361 | 2.903 | 28 | 20 / 24 |
| Omitted beyond precise retained | 3,069 | 2,802 | 3,269 | 2.798 | 2.579 | 22 | 19 / 21 |
| Either beyond broad full | 1,135 | 579 | 560 | .552 | .126 | 2 | 1 / 1 |
| Omitted K1 | 753 | 320 | 264 | .197 | .018 | 2 | 0 / 1 |
| Omitted K2 | 4,104 | 3,313 | 3,666 | 3.289 | 2.789 | 26 | 20 / 23 |
| Omitted energy repeat | 2,998 | 2,290 | 2,441 | 1.563 | 1.669 | 15 | 13 / 14 |
| Omitted without repeat | 2,530 | 1,843 | 2,067 | 2.245 | 1.411 | 16 | 13 / 12 |

K1 and K2, repeats and singletons can separate some of the same pairs. Recurrent here means the 39254 reciprocal measurement property of an individual occurrence, without requiring the same path on both occurrences. 2,839 repeat-driven distinctions have no retained partner. Among broad top-two ties, 92 have any eligible omitted marks. On those, 43 real omitted marks support only first place vs 49 only second. Nine owners show only first support vs eleven only second and five both directions. In five other mark-level disagreements both support an occurrence through differing path families. The sign of a support difference cannot be assumed correct.

Direct-only omitted precision separates 4,427 real vs 3,489/3,772 shifted, including the same 27 leading pairs. Conditional loss changes little here. Of the 8,378 pairs split by omitted broad measurements, 4,020 also split at joint precision, 2,209 with at least one common discriminating occurrence. The latter count is close to shifted 2,125/2,231. Some new precise evidence occurs at positions where both structures have broad support but at different residuals. Across broad and precise scopes, two additional top pairs separate beyond the original 44, so 55/101 remain identical through both comparisons.

## 2026-12-12 · Density and directional controls

At all eligible omitted positions there were 12,546,130 / 11,831,153 / 12,168,792 candidate-occurrences with broad support on measured / + / − sides. Within the registered density screen, 32,055 marks on 362 owners remain with counts 2,618,110 / 2,592,192 / 2,596,789. The same figures at joint precision are 1,084,934 / 708,402 / 632,217 overall and 319,033 / 102,537 / 92,554 on the matched positions. Both shifted fine count ratios meet the 20% tolerance. Strong asymmetry on retained marks (546,895 / 150,640 / 97,222) limits inference there.

Each adaptive selection chooses up to 16 probes per owner. Compare the average weighted same-formula pair disagreement per selected mark against each shift, averaging those two results. For the last columns select on the two shifts together. All statistics are owner means ± owner SE. The matched subset has high support density and a different composition. The available marks per owner vary.

| Population | Owners | Measured | Shifted | Difference | + versus − control |
|---|---:|---:|---:|---:|---:|
| Broad 39865, + only | 366 | | | −.00008 ± .00479 | −.00546 ± .00693 |
| Direct | 366 | .27676 | .16398 | +.11278 ± .00908 | +.02275 ± .00941 |
| Joint | 366 | .27572 | .16235 | +.11337 ± .00907 | +.02109 ± .00935 |
| Direct, matched | 362 | .12399 | .04643 | +.07756 ± .00696 | −.00008 ± .00456 |
| Joint, matched | 362 | .12328 | .04549 | +.07779 ± .00697 | −.00041 ± .00453 |

Both joint paired selections recover all 27 leading-pair splits with 3.275 / 3.250 of the 3.292 units of real pair mass from the omitted observations. On matched marks the available contrasts separate only seven such pairs vs six and three under the two shifts. A strong disagreement surplus on average does not imply discriminating the two most plausible alternatives correctly. Next test ranking consequences on released development menus only.

[Events](../../data/tmp/discovery_prospective_precision_20261212/events/receipt.json) 04dda633b4b0abbc72746c279edc4bf5d39146f8392fdef724021bcb16be2ca2. 39895 cost 15.60 CPU-s, .77 GiB anonymous, 1.45 GiB RSS. [Report](../../data/tmp/discovery_prospective_precision_20261212/receipt.json) ed002e1b9d73b80fb32babdb9ecbeca27a4af42c842c56737dc0fb040146c406. 39925 cost 6.75 CPU-s, .90 GiB anonymous, 1.63 GiB RSS. Total 209,870,459 bytes. No per-query grades or perturbations exported.
