---
date: 2026-12-12
line: discovery
arm: analog-counterfactual
status: running
result: unknown
topics: analogs, generation, writer, inverse, architecture
code: scripts/discovery/analog_memory_counterfactual.py
scratch: data/tmp/discovery_analog_raw_20261212/counterfactual/
---

## 2026-12-12 · Identify displaced atoms without requiring a recorded parent spectrum

Records search novel-parent, counterfactual cut, edit position, virtual parent and prior attachment found [39289](2026-12-12_discovery_novel-parent.md), [39244](2026-12-12_discovery_analog-placement.md) and [attachment placement](2026-12-11_discovery_attachment-rank.md). No exact archived counterfactual cut experiment surfaced. Measured donors resolve .766 pair accuracy on 34 literal edits. Almost every parent lacks such a measurement. Replace the unobserved parent spectrum with all native bridge products and each cut's allowed shifts, then require each actual observed peak to vote once across these possibilities.

Condition on all 57,938 signed raw owner-parent-displacement requests (845 historical then 1,438 prospective), 774,758 distinct parent products. Use physical atom masks of their 52,248 source graphs via the shared K1 inventory. A new graph with a localized change leaves a descendant bridge's two atom inventories unchanged except for the side absorbing the shift. Enumerate both possibilities, select the compatible variant at the proposed endpoints, and reverse the affected-side interpretation as matched control. Explicitly handle deletion, insertion, bond-order changes and ring closure. Ignore products present solely via a new cut lacking a parent counterpart. Match across the same carrier and isotope profile as the issued physical model. Calibrate shared precursor and product drift. Compare strongest qualified assignments per peak, square-root intensity, within-request contrasts and orientation-reversed controls. Collapsing symmetry should change few scores. Use the same support for every proposal and verify outcome-blind before sibling novel-parent examines actual gains.

Predict .15–.50 of nontrivial requests with position-sensitive evidence before calibration, .02–.15 with peak support differing by at least .05 of total eligible square-root intensity. A carrier-unresolved mass should receive no direct evidence rather than using clipped drift. Recommend a fixed eight-logit weight times the within-request centered match vs the same reversed control. I predict matched orientation adds .02–.10 conditional pair accuracy and .002–.015 writer-only RR over the reversal, unsafe to claim general score until tested. Parent availability and source bias remain limitations.

CPU only. First prepare indexed parent inventory from [the original signed measurements](2026-12-12_discovery_analog-raw.md), K1 overlays and missing projected physical prefix rows, preserving native atom order. Profile from 39289 about 10s for compressed catalogue extraction plus signed projections and K1. Forecast .015 CPU-h, 3.8 GiB RSS, 2.1 GiB anonymous vs .004 CPU-h, .8 GiB imports and signed physical tables plus ≈32 MiB target assignment. 4 CPUs 6 GiB 88s. Unit tests forecast .002 CPU-h 1 GiB RSS vs .0005 CPU-h and .4 GiB imports, 1 CPU 3 GiB 41s. Before full score issuance measure the path on 128 owners per role and compare warm results. 3 CPUs 4 GiB 60s, .007 CPU-h, 2.2 GiB RSS, 1.3 GiB anonymous forecast vs .002 CPU-h, .7 GiB inputs. No access to outcomes in the issuer.
