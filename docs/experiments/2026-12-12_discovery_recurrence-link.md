---
date: 2026-12-12
line: discovery
arm: recurrence-link
status: completed
result: "40474 raw products. A retained K2 endpoint alone reaches 55.8% and 52.8% of measured supports. It differs for 3.0% and 5.6% of paired retained-footprint ties. Identical charge routes differ sharply by displacement."
topics: inverse, architecture, dev-panels
code: scripts/discovery/recurrence_link.py
scratch: data/tmp/discovery_recurrence_link_20261212
---

## 2026-12-12 · Are retained ion posteriors available on recurrent endpoints?

Searches for retained posterior, omitted recurrent endpoints and path inheritance found [39833](2026-12-12_discovery_path-scan-context.md), [39916](2026-12-12_discovery_observed-tail-contrast.md), [fragment lineage](2026-12-12_discovery_fragment-lineage.md), [40170](2026-12-12_discovery_recurrence-routes.md) and [40259](2026-12-12_discovery_recurrence-batch.md). No ungraded direction-aware K2 posterior overlap census found. The [location model](2026-12-12_discovery_recurrence-contrast.md) uses query-independent first_pair(state) and ring embeddings as the shared chemistry. An alternative mechanism is conditioned on actually observed support for either endpoint, including the complement, with competition at each measured retained ion.

Measure all raw historical 845 and prospective 1,438 products on 40170 and 39332 in original candidate order. Retained direct and complement residuals must pass their 5 ppm joint windows. Count each recurrent candidate-component-displacement once via its 40259 bucket. Check either orientation of a common endpoint and the same directed route. Check chemical identity after H, actual product adduction and retained isotope. Separately count candidate pairs supporting the same window and same formula split by endpoint coverage. Restrict further to pairs tied in their entire retained 96 binary K1 and K2 support for a conservative conditional comparison. The unit for those reads is a pair and component, so dense menus weigh more. No grades, test or protected panels.

Primary prediction. More than half of prospective measured supports will share a retained endpoint, at least 25% with K2 but no K1 endpoint. Common topology accounts for <40% of positive minus symmetric controls. Less than 5% are exact charge-route duplicates. On pairs of the same formula supporting the same component-window, at least 2% of the held-binary ties will differ in their K2 endpoint support. Evidence that K2 messages have scope to discriminate cannot establish which candidate is correct.

CPU only. Synthetic orientation, H, exact route and alias fixtures 1 CPU 2 GiB 53s, .004 CPU-h and .8 GiB anonymous vs .5 GiB imports. Full 2 CPUs 4 GiB 77s .009 CPU-h, ~2.8 GiB RSS 1.7 GiB anonymous vs 40275 and 40395 openings of ~8 CPU-s and 1 GiB anonymous, linear ~5.8M recurrent route reads, <60M retained incidences, 3.5M integer keys. Reuse exact signed masks and precomputed group addresses. No new per-structure derivation.

### 2026-12-12 · 40474 directed contacts

[40466](../../data/tmp/discovery_recurrence_link_20261212/link-test.log) passed all three fixture groups. [40474](../../data/tmp/discovery_recurrence_link_20261212/links.json) digest acc2dacb. Exact reproduction of all distinct measured and displaced candidate supports. 11.65 CPU-s, 2.28 GiB mapped RSS and 1.54 GiB anonymous. Each table row shows measured, positive, negative and measured minus mean control. Rows overlap. The strongest new input would be a directed K2 posterior message. Over half of measured supports have a retained K2 contact and no retained K1 endpoint. Restricting to a different directed path still leaves 38.8% historical and 38.4% prospective.

| Raw product metric | History 845 | Prospective 1,438 |
|---|---:|---:|
| Distinct measured candidate-component supports | 273,274 | 1,477,736 |
| Any retained endpoint | 82.0% | 74.9% |
| Either K1 endpoint | 26.2% | 22.0% |
| Either K2 endpoint | 79.6% | 71.5% |
| K2 and no K1 endpoint | 55.8% | 52.8% |
| Same complete directed cut topology | 27.5% | 22.3% |
| Same topology share of measured minus mean control | 30.3% | 24.7% |
| Same charge and H route | .31% | .63% |
| Same charge and H route among displaced supports | 9.0% | 6.0% |

Conditional on the same formula and support for the same measured component, either K2 endpoint coverage differs in 1,192,843/6,984,953 and 7,979,485/33,807,139 paired comparisons. Restrict to pairs with identical retained 96 K1 and K2 binary signatures and these become 5,031/167,543 and 58,764/1,042,973. Same charge path splits neither restricted set. A simpler same-directed K2 contact splits 4,565 and 52,609 restricted pairs. No answer or ranking access. These are available distinctions before learning direction and strength. The much higher exact duplicate incidence for displaced controls may reflect exclusion of every retained anchor from the original recurrent component. Assess that selection before letting a model learn it.
