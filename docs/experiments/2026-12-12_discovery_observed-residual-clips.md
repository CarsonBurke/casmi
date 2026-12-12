---
date: 2026-12-12
line: discovery
arm: observed-residual-clips
status: completed
result: "40153. Every clipped K1 or K2 route had an unresolved parent across raw full and products. Products affected 21/1,407 prospective owners with any assigned route and 7/841 historical. Multiple clipped routes on .597% and .360% of supported slots."
topics: inverse, architecture, formula-adduct, dev-panels
code: scripts/discovery/observed_residual_clips.py
---

## 2026-12-12 · Censoring in raw precursor profiles

Searches for clipped, unresolved, bridge-channel and observed-two-channel found [38874/75](2026-12-12_discovery_bridge-channel.md), [39125/36](2026-12-12_discovery_observed-two-channel.md) and [40059/60](2026-12-12_discovery_observed-residual-background.md). Raw products clip 38,152 of 16,270,988 prospective and 116,599 of 15,864,650 historical routes. [39966](2026-12-12_discovery_residual-background.md) FIT has 1,109 clipped among 827,763,970. 38874/75 found no clipped event on a compatible declared carrier. Assess whether K2 and the current menus reveal a different cause.

Use only issued K1 and K2 raw exposure, both policies, both development roles. No grade access, test, calibration or training. Measure clipped individual product and loss ticks at either signed endpoint by unresolved carrier (low nibble of the virtual channel zero) and boundary count. Count owners and owner-candidate slots with any route, at least one and more than one clipped route. Also count multiple distinct affected candidate-peaks, since repeated paths often assign a single peak. Report owners with multiple distinct clipped acquisition peaks as a further denominator. Cross-check totals against the incidence audit. Predict ≥99% of clips only on the unresolved parent, loss side majority, no jointly clipped route, fewer than 5% of represented candidates but ≥3% of represented owners with multiple clipped routes.

CPU fixtures 2 CPUs 2 GiB cap 25s .002 CPU-h and .65 GiB anonymous vs imports .48 GiB. Single signed census cpujob 2 CPUs 3 GiB cap 35s, .004 CPU-h, 2.2 GiB mapped and 1.2 anonymous vs one physical projection at a time plus signed K2 reads, 63.5M routes × eight bytes. Expectations based on 40059/60 per-role grade RSS 2.90–2.95 GiB including direct receipts, menu and reference outputs and grades. This run omits prices, model outputs and all witnesses. Keep output in this record.

### 2026-12-12 · 40153 exposure census

Every clipped event occurred on an unresolved parent. No event had both product and loss clipped. Each count is local to one panel and policy. The policies overlap.

| Panel and policy | Unresolved routes | Clipped product | Clipped loss | K1 / K2 clipped | Resolved and clipped |
|---|---:|---:|---:|---:|---:|
| Prospective products | 73,725 | 19,273 | 18,879 | 3,173 / 34,979 | 0 / 16,197,263 |
| Prospective full | 79,356 | 18,800 | 18,228 | 3,044 / 33,984 | 0 / 15,794,942 |
| History products | 125,392 | 53,609 | 62,990 | 5,138 / 111,461 | 0 / 15,739,258 |
| History full | 142,994 | 53,823 | 62,442 | 5,201 / 111,064 | 0 / 15,359,001 |

On products 51.75% and 92.99% of unresolved routes have a rail, respectively. Loss is the more frequent endpoint only in history. A supported owner or owner-candidate slot has at least one K1 or K2 event. Multiple events can explain a single observed peak, so count distinct affected peak addresses separately. All affected owners have multiple affected assignments and multiple distinct affected peaks somewhere among their candidates.

| Panel and policy | Affected / supported owners | Supported slots | Any clip | >1 clipped event | >1 clipped peak |
|---|---:|---:|---:|---:|---:|
| Prospective products | 21 / 1,407 (1.493%) | 179,056 | 1,265 | 1,069 (.597%) | 949 (.530%) |
| Prospective full | 20 / 1,407 (1.421%) | 178,788 | 1,218 | 1,061 (.593%) | 919 (.514%) |
| History products | 7 / 841 (.832%) | 106,333 | 383 | 383 (.360%) | 383 (.360%) |
| History full | 5 / 840 (.595%) | 106,316 | 378 | 378 (.356%) | 378 (.356%) |

The ≥3% owner forecast failed. Just 509/107,842 and 332/60,324 supported owner-peak addresses on products have any clipped assignment. A valid parent and an incompatible parent can be proposed for the same measurement across different candidates. An intervention restricted strictly to censored terms can directly alter the ordering for at most the affected owners at fixed weights and menus. It could also influence other owners after retraining. This census says nothing about labels, the merits of the original carrier interpretation, or censoring on FIT.

40151 two fixtures passed, .54 GiB anonymous. The test has both rails, repeated paths and the same observed peak in multiple virtual profiles of one owner. 40153 computed all four views in 8.52 CPU-s, including 5.30 in scope, 1.88 GiB RSS and 1.04 anonymous. All four signed route totals and censor counts matched 40059/60 exactly. No output arrays retained.
