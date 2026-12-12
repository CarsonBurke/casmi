---
date: 2026-12-11
line: board
arm: panel-opportunity
status: completed
result: "Seven synthetic tests passed. Expected RR@25 extrema agree with 36 answer vectors × 15 stratum assignments within 2e−14. Opposite ±.5 gains cancel exactly. No panel grades."
topics: eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/panel_opportunity.py
---

## 2026-12-11 · How much can the issued rankings change RR@25?

Search found the [prospective protocol](../reports/prospective-refit-2026-12-11.md), [panel feasibility](2026-12-11_board_panel-feasibility.md) and earlier [Direct rank limits](2026-12-11_v34_prior-limits.md). No matching prospective label-free joint bound appeared. Only synthetic fixtures here. No data or labels, no GPU, no scoring models, no stored outputs or permission to judge or promote.

For each opaque owner use all distinct issued keys and one miss. Give each possible answer its expected RR at 25 under Direct, treatment and both cleared-prior versions, including the tolerance around that answer's score. Subtract each matched Direct value before taking extremes. Other comparisons use a shared answer across scores and both absence weights .15 and .39. Include interaction, average improvement and arbitrary signed linear contrasts. Unknown role membership is constrained only by the number of absences. With the count fixed, optimize each role per owner and partition the differences between roles at the required count. An independent private grader can also supply a boolean stratum mask. These are exact algebraic limits given the allowed hypothetical answers and roles. No claim about likely answers or retrieval quality.

Predict agreement to 2e−14 with exhaustive hypothetical answers graded by `casmi.metric.grouped_rr` and enumeration of all role masks on tiny cases. Include tolerance boundaries, ties through 25, a wide slate, empty owners and unsupported fallbacks. A reversed two-key pair should give ±.5 in each individual condition while opposite directions give exactly zero in their average. Unchanged selections with identical metric ties must give zero movement. Verify labels are never requested. One targeted synthetic CPUjob, plus an integration fixture under the same cap if the issue producer lands separately. Per job 1 CPU, 2G, 24s, expected 1–5 CPU-s (.0014 CPU-h) and .55 GiB RSS, floor .6 CPU-s and .16 GiB for imports, comparison and enumeration. Zero GPU-s.

### 2026-12-11 · Signed synthetic handoff

[Arithmetic](../../scripts/discovery/panel_opportunity.py) passed six [fixtures](../../tests/test_discovery_panel_opportunity.py) on 37691. The complete synthetic suite on 37704 passed seven, including the [signed issuer](2026-12-11_board_panel-issue.md) with an empty owner, a nonempty fallback and two moving owners. Both a wrong external digest and a substituted treatment failed before any private join. Runtime .466 CPU-s, .195 GiB process peak RSS, below the anticipated import cost. The queue sampled .01 GB in each short job, missing the process peak. Zero GPU.

The tiny six-owner reference enumerated 36 possible complete answer vectors across 15 possible pairs of absent owners. All predeclared endpoint comparisons and one arbitrary signed contrast agreed within 2e−14. Slot credits matched `grouped_rr(keys=...)` exactly, including asymmetric and nontransitive near ties and .02 expected RR for a two-way tie starting at 25. Opposite two-key exchanges gave ±.5 in each prior, exactly zero jointly. An all-tied 20,000-key synthetic menu used linear workspace. The implementation sorts the two incumbent rankings and their matching exchanges, then searches both ends of each hypothetical key's tie interval with `casmi.metric.place`. Each exchange reuses the matching Direct score multiset.

Use `python -m scripts.discovery.panel_opportunity ISSUE_ROOT ISSUE_SHA256 --n-absent 262` only with a separately authorized, authenticated prospective issue. The public output contains aggregates only. The [private judge](2026-12-11_board_panel-grade.md) instead calls `get_bounds(issue, issue_sha=pin)` before its private join, checks every observed movement and can call `aggregate(absent)` in original owner order. For an arbitrary linear contrast, coefficient rows specify absence weights .15 and .39, columns specify Direct, treatment, cleared Direct and cleared treatment. Each extremum shares one answer and role per owner across every coefficient.

The bounds allow each owner to take its own best or worst offered key or a miss independently. Real outcomes also obey family, chemistry and cross-owner target uniqueness restrictions. If owners could choose the same optimizing key, these limits may be conservative for that stricter domain. The summary counts keys repeated across owners. This work used synthetic menus only, with no roster or outcome reads and no decision on promotion.
