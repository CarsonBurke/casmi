---
date: 2026-12-12
line: discovery
arm: observed-tail-contrast
status: completed
result: "39916 prospective. 71,451/402,498 omitted repeat components have a tight common path vs 52,074.5 shifted. Single-candidate assignments 9,248 vs 9,374. 34,335/196,310 tied same-formula pairs separate vs 18,632 shifted."
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_tail_contrast.py
scratch: data/tmp/discovery_observed_tail_contrast_20261212
---

## 2026-12-12 · Candidate-specific recurrence outside the original evidence

Searches for omitted-only, recurrent anchor, same route and ppm drift locate [39821](2026-12-12_discovery_observed-tail-inventory.md), [39760](2026-12-12_discovery_charge-calibration.md), [39833](2026-12-12_discovery_path-scan-context.md) and [the visible assay](2026-12-12_discovery_prospective-observation-loss.md). 83.09% of prospective omitted repeat pairs lack a retained matching path. Same-route incidence within the wide window is common even in a shifted-control pairing. Assess the strength and specificity of tight physical support on raw history and prospective, before any labels. No grades or model updates.

Use connected components of the measured 5ppm reciprocal pairs on compatible parent and adduct. Keep components with ≥2 distinct scans, no duplicate occurrence in the same scan, no retained mark anywhere in the component. On each active candidate require two directly linked observations share the same oriented fragment, isotope, H transfer and carrier. Count that component once. Compare broad, direct ≤5ppm, and direct with complementary residual ≤5ppm × hypot(parent, product), all in absolute Da after scale conversion. Direct plus complementary residual equals the parent residual, so this is an admissibility test and never two independent observations. Apply the same test to ±11.2334 mDa shifts of the whole cluster with opposite loss shifts. Unlike the earlier pairing null, it preserves all repeat opportunities and precursor masses. Repeat diagnostically after subtracting [the unlabelled scan drift](2026-12-12_discovery_charge-calibration.md) in the two deemed coordinates. The drift may include the measured responses themselves. The uncorrected joint contrast is primary.

Count candidate-specific singletons and exposure of tied same-formula identities. Measure pair resolution among ties in the retained 96 under broad and narrow support. Count hidden interactions which already have a retained broad route separately. Measure support opportunities against both matched displacements. Predict tight raw joint matches on 15–45% of omitted components, at least 2× the mean symmetric null. Predict <15% of same-formula binary ties will separate, and less than 20% of supported components will isolate exactly one candidate. Keep all raw positions and no reserve, test or protected owners.

Synthetic fixtures via 1 CPU, 2 GiB 49s, predict ~.004 CPU-h and .9 GiB RSS vs .4 GiB imported runtime plus JIT. Census using the 39821 aligned incidences and the signed drift projection under cpujob 2 CPUs 5 GiB 109s. Estimate .014 CPU-h 3.2 GiB RSS 1.7 GiB anonymous vs 16.99 CPU-s and 1.25 GiB anonymous for 39821 plus candidate component masks. Avoid dense event products and retain aggregate summaries only. No GPU.

### 2026-12-12 · Coherent mass displacement on intact recurrence components

[39916 aggregate](../../data/tmp/discovery_observed_tail_contrast_20261212/report.json), digest 9feca556. [Audit implementation](../../scripts/discovery/observed_tail_contrast_audit.py) traverses the 39332 aligned increments, signed ticks at 10 µDa and 39664 calibration parameters. The common route must also agree on product charge and any retained heavy isotope species. 6 history and 25 prospective omitted components containing duplicate marks in a single scan were excluded. Every corrected and shifted direct window fit within the broad signed incidence. For the tight joint test the symmetric null is the arithmetic mean of the two controls.

| Physical statistic | History | History null | Prospective | Prospective null |
|---|---:|---:|---:|---:|
| Eligible components | 52,758 | 52,758 | 402,498 | 402,498 |
| At least one supporting candidate | 12,438 | 8,747.5 | 71,451 | 52,074.5 |
| Exactly one, with alternatives | 1,611 | 1,606.5 | 9,248 | 9,374 |
| Two to five, with alternatives | 2,729 | 2,502.5 | 15,878 | 14,953 |
| Six or more, with alternatives | 8,025 | 4,612.5 | 46,060 | 27,628 |
| All candidates | 73 | 26 | 265 | 119.5 |
| Candidate-component memberships | 273,274 | 128,581 | 1,477,736 | 752,547.5 |

The 23.58% and 17.75% raw occurrence rates were in the predicted range. Component enrichment was 1.42× and 1.37×, below 2×. Membership enrichment was 2.13× and 1.96×. Six-or-more nonuniversal supports accounted for 92.5% and 95.1% of excess components. Singletons made up ~13% of supported components in both roles, but their absolute numbers matched the controls closely. Drift correction changed the tight positive counts to 12,479 and 71,773. Direct alone gave 12,630 and 72,727. No accuracy claim follows from these counts. A singleton may be decisive, but simple rarity does not distinguish it from an incidental assignment in aggregate.

| Same-formula candidate pairs | Pairs | Real splits | Null splits | Real rate | Null rate | Owner-mean excess ± SE |
|---|---:|---:|---:|---:|---:|---:|
| History, tied retained broad signatures | 197,404 | 22,230 | 12,381.5 | 11.26% | 6.27% | 3.46 ± .39 pp |
| History, tied retained tight signatures | 429,336 | 29,821 | 24,184.5 | 6.95% | 5.63% | 3.80 ± .44 pp |
| Prospective, tied retained broad signatures | 196,310 | 34,335 | 18,632 | 17.49% | 9.49% | 7.24 ± .44 pp |
| Prospective, tied retained tight signatures | 569,833 | 146,147 | 116,380.5 | 25.65% | 20.42% | 6.90 ± .40 pp |

Each retained bit says whether a given peak has any K1 or K2 assignment on the candidate. A split requires different support on at least one omitted recurrence component. These are ties in support, not necessarily equal prices. Prospective split rates exceeded the <15% prediction. Excluding every support already witnessed by a matching broad route among the retained ions still leaves 33,762 and 141,428 prospective splits. SE is descriptive across the 845 and 1,412 owners with comparable alternatives, without family adjustment.

The strongest candidate-specific contrast to investigate is whether a shared recurrent product follows from a coherent branch constrained by other responses. Pool acquisitions once per directed route and compare alternatives through their complementary and adjacent cuts. Pass the observed and two matched displacements through the same path scorer so a drawing with many possible accidental assignments pays a matched opportunity cost. On raw FIT, obtain acquisition offsets and the 96-mark map from 39839, preserve conditional carrier identities from 39793, and query signed K1 and K2 geometry only for the admissible component windows. Avoid repeating an absence integral per weak observation.

[39909](../../data/tmp/discovery_observed_tail_contrast_20261212/test.log) passed four physical fixtures in 9.02s including saturated ticks, symmetric shift, dropped components, chemical identity and paired tie resolution. [39916](../../data/tmp/discovery_observed_tail_contrast_20261212/issue.log) took 20.88 CPU-s, 3.67 GiB mapped RSS and 2.07 GiB anonymous. The ~.37 GiB anonymous excess includes the component × candidate uint16 matrices and masked support temporaries on the 402,498-component role. A streaming writer can bound this by a single owner batch.
