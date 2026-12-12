---
date: 2026-12-12
line: discovery
arm: recurrence-link
status: running
result: unknown
topics: inverse, architecture, dev-panels
code: scripts/discovery/recurrence_link.py
scratch: data/tmp/discovery_recurrence_link_20261212
---

## 2026-12-12 · Are retained ion posteriors available on recurrent endpoints?

Searches for retained posterior, omitted recurrent endpoints and path inheritance found [39833](2026-12-12_discovery_path-scan-context.md), [39916](2026-12-12_discovery_observed-tail-contrast.md), [fragment lineage](2026-12-12_discovery_fragment-lineage.md), [40170](2026-12-12_discovery_recurrence-routes.md) and [40259](2026-12-12_discovery_recurrence-batch.md). No ungraded direction-aware K2 posterior overlap census found. The [location model](2026-12-12_discovery_recurrence-contrast.md) uses query-independent first_pair(state) and ring embeddings as the shared chemistry. An alternative mechanism is conditioned on actually observed support for either endpoint, including the complement, with competition at each measured retained ion.

Measure all raw historical 845 and prospective 1,438 products on 40170 and 39332 in original candidate order. Retained direct and complement residuals must pass their 5 ppm joint windows. Count each recurrent candidate-component-displacement once via its 40259 bucket. Check either orientation of a common endpoint and the same directed route. Check chemical identity after H, actual product adduction and retained isotope. Separately count candidate pairs supporting the same window and same formula split by endpoint coverage. Restrict further to pairs tied in their entire retained 96 binary K1 and K2 support for a conservative conditional comparison. The unit for those reads is a pair and component, so dense menus weigh more. No grades, test or protected panels.

Primary prediction. More than half of prospective measured supports will share a retained endpoint, at least 25% with K2 but no K1 endpoint. Common topology accounts for <40% of positive minus symmetric controls. Less than 5% are exact charge-route duplicates. On pairs of the same formula supporting the same component-window, at least 2% of the held-binary ties will differ in their K2 endpoint support. Evidence that K2 messages have scope to discriminate cannot establish which candidate is correct.

CPU only. Synthetic orientation, H, exact route and alias fixtures 1 CPU 2 GiB 53s, .004 CPU-h and .8 GiB anonymous vs .5 GiB imports. Full 2 CPUs 4 GiB 77s .009 CPU-h, ~2.8 GiB RSS 1.7 GiB anonymous vs 40275 and 40395 openings of ~8 CPU-s and 1 GiB anonymous, linear ~5.8M recurrent route reads, <60M retained incidences, 3.5M integer keys. Reuse exact signed masks and precomputed group addresses. No new per-structure derivation.
