---
date: 2026-12-12
line: discovery
arm: physical-centers-grade
status: running
result: unknown
topics: architecture, inverse, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/physical_centers_grade.py
scratch: data/tmp/discovery_event_grade_20261212/physical_centers/
---

## 2026-12-12 · Can a physical measurement objective improve the order of plausible structures?

Records searches physical-centers and residual-background located the [measurement objective](2026-12-12_discovery_physical-centers.md), [40266](2026-12-12_discovery_precision-mechanism.md) and [40269/70, 40328/29](2026-12-12_discovery_precision-path-grade.md). Prior scan conditioning improved RR, while moving locations and widths together cost .00303 nat historical vs zeroed, with opposite trends by drift. No direct sorted logit decomposition appeared in records searches.

Use [event grade](../../scripts/discovery/event_grade.py), both sealed [physical_centers_issue](../../scripts/discovery/physical_centers_issue.py) tapes. Primary physical−width. Repeat the previous five readers on exactly the same supplied 18,038 and historical 845, checking 40243 controls. Historical RR .85 members and .15 masked C3. Estimate |physical−calibrated| <.002 supplied and ≥.005 nat physical−width benefit in the high drift group. I expect most high drift benefit through improved score spacing. Test the same per-owner RMS displacement strata as 40328/29. Contrast stationary (no displacement), unit width, and removal of both at fixed physical weights.

For retained answers, exact conditional NLL is the loss read at the answer rank on a sorted logit curve. Split the observed change into movement of the rank on each fixed curve and change of the curve at each fixed rank. Average the two orders of evaluation. Use the average of occupied positions in ties. Reconcile to the signed log-loss difference after removing outside risk. Split fitted displacement and width responses by the same four-state averaging. Include actual RR and equal-coverage pair AUC to check whether better confidence corresponds to more reliable discrimination. No tuning or new ranking policy. No protected or raw roles.

Each primary 2 CPUs 4 GiB 56s, 14–22 CPU-s 3.2 GiB RSS 1.4 anonymous vs 40269/70 14.54/13.40 CPU-s 3.08/2.45 RSS 1.33/1.09 anonymous. Supplement 2 CPUs 4 GiB 50s, 12–20 CPU-s 2.8 GiB RSS 1.3 anonymous vs 40264/65 ~12s and 2.41 RSS, 1.05 anonymous plus five curve sorts over ≤2.25M offers. Per-file fixture 2 CPUs 3 GiB 25s ~5–8s .6 anonymous vs 40326. No GPU or new persistent arrays.

### 2026-12-12 · 40383 attribution checks

[Three fixtures](../../tests/test_discovery_physical_centers_grade.py) passed in 6.28s, .49 GiB anonymous. [The diagnostic](../../scripts/discovery/physical_centers_grade.py) sorts six score curves per retained answer, including the 40243 parent and both marginal interventions. Exact logit equality determines the tie used for decomposing likelihood. The RR and first-choice protocol remains unchanged. A pure permutation at fixed scores contributes only to order, an unchanged answer position only to spacing, and an additive shift contributes to neither. Sorting keeps every supported offer. No candidate scores are issued from the diagnostic. Spacing measures changes in the shape of the conditional distribution and can include better separation of rivals, so its interpretation extends beyond a common temperature correction.
