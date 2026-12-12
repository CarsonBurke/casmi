---
date: 2026-12-12
line: discovery
arm: conditional-precision-grade
status: planned
result: unknown
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct
code: scripts/discovery/event_grade.py, scripts/discovery/conditional_precision_grade.py
scratch: data/tmp/discovery_event_grade_20261212/conditional_precision/
---

## 2026-12-12 · Does the learned power improve confidence in the correct direction?

Search for conditional-precision, scan-mean and cross-formula-grade located [training design](2026-12-12_discovery_conditional-precision.md), [40119/20 controls](2026-12-12_discovery_scan-mean-grade.md) and [39933 inventory counts](2026-12-12_discovery_cross-formula-grade.md). Reuse [event grade](../../scripts/discovery/event_grade.py) on supplied 18,038 and historical 845. Primary stability−quality. Compare shared and separate powers, stability with powers erased and with the formula power substituted. Fixed outside odds and identical additive chemical increments for both offset sets. The supplied path applies one conditional power to each complete menu. Receiver has one formula per query. Historical has 759 heterogeneous menus. Applying a single within-formula power there is a restricted diagnostic. The full two-level exposure policy has a separate evaluation.

Predict supplied joint .784 vs .782008 for 39963 quality. Aim to determine whether confidence explains changes relative to the frozen untempered branch or training changed the ordering. Subtract frozen transfer offsets and remove common per-owner shifts. Confirm stability and exchanged increments are positive multiples of erased on informative menus. Recover each power without labels by projection. Only after validating this relationship, test the signed conditional NLL derivative at the erased prediction along the observed change. Predict more than half of nonzero derivatives point toward stability, weaker agreement on historical mixed menus. Distinguish changes due to retraining vs power alone. No fitted post-hoc multipliers or new candidate scores, no protected data.

Per-role cpujob 2 CPUs 4 GiB 53s primary. Estimate 14–21 CPU-s, 3.1 GiB RSS, 1.25 anonymous vs 40014/16 15.29/14.13 CPU-s 2.92/2.41 GiB RSS 1.14/1.02 anonymous plus two arms. Supplement 2 CPUs 4 GiB cap 39s per role, 11–16 CPU-s 2.6 GiB RSS 1.1 anonymous vs 40148/49 11–12s and 1.69/2.46 RSS. Single-file fixtures 2 CPUs 3 GiB 25s, 5–7 CPU-s .6 GiB anonymous vs 40147. No GPU work or new persistent arrays.
