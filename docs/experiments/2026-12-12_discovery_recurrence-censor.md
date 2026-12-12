---
date: 2026-12-12
line: discovery
arm: recurrence-censor
status: completed
result: "40519. Retained anchor conflicts in .00 and .005% measured vs 7.97 and 5.47% shifted supports. Censoring all windows together preserves 97.90 and 98.26% of measured incidence on raw history and prospective."
topics: inverse, architecture, dev-panels
code: scripts/discovery/recurrence_censor.py
scratch: data/tmp/discovery_recurrence_censor_20261212
---

## 2026-12-12 · Did the control windows enter a retained product?

The displaced and retained-anchor record search found [40474](2026-12-12_discovery_recurrence-link.md), [40395](2026-12-12_discovery_recurrence-grid.md) and [39916](2026-12-12_discovery_observed-tail-contrast.md). Restricting to omitted components removes marks with a retained partner near zero, while a displaced mark can return to this region. The low prevalence of an exact retained charge route in the center may therefore be induced by measurement selection. Test this mechanism using only the signed ungraded observation and support columns.

For each [40170](2026-12-12_discovery_recurrence-routes.md) component active in any window, ask if any measured member, shifted by that window's displacement, overlaps a retained measurement. Primary eligibility approximates direct retained anchoring by a mutual 5 ppm residual on the same adduct, precursor-compatible within 10 ppm, another acquisition. Also inspect a same-adduct 5 ppm comparison allowing same scan. Separately inspect any same-polarity retained peak allowing 5 ppm or 10 ppm plus 20 µDa for combined fragment tolerance and tick quantization. Remove the entire component across all candidates and all three arms when any displacement has a collision. A possible direct contact is a conservative approximation to the original graph rule. The check omits unique-neighbor competition and transitive links. The same-polarity comparison deliberately includes cross-adduct opportunities.

Predict at least 5% shifted supports collide with compatible retained observations, below 1% measured, and >75% of positive-minus-mean-control candidate support remains under symmetric exclusion. Check both raw products roles. No target or decision information. Reuse all existing per-scan and component columns. CPU 1 CPU 2 GiB 45s synthetic fixtures ~.003 CPU-h, .7 GiB anonymous vs torch import .5. Both exposed roles 2 CPUs 4 GiB 55s, .005 CPU-h, 2.1 GiB RSS 1.3 anonymous vs 40275 ~7 CPU-s and 1 GiB anonymous, 112M mass comparisons in compiled loops, 137 MB signed physical and tail lookups. No GPU.

### 2026-12-12 · 40519 symmetric eligibility

[40514](../../data/tmp/discovery_recurrence_censor_20261212/censor-test.log) passed two fixtures. [40519](../../data/tmp/discovery_recurrence_censor_20261212/censor.json) digest 338aacea, 8.35 CPU-s, 1.88 GiB mapped and 1.08 GiB anonymous. For historical 845 and prospective 1,438, the primary anchor check counts 0/273,274 and 72/1,477,736 measured supports. The positive window counts 8,772/133,950 and 38,657/780,524, the negative 11,720/123,212 and 43,693/724,571. Pooled shifted rates 7.97% and 5.47%. The surviving 72 measurements are compatible with a direct contact that does not form a unique reciprocal pair. The earlier claim is limited to eligibility, without observing network behavior.

Remove all three windows of every candidate for 1,261 and 5,100 components with any such conflict. Measured candidate-component supports preserved 267,540/273,274 and 1,452,078/1,477,736. Measured minus mean-control candidate support rises from 144,693 and 725,188.5 to 150,956.5 and 745,924.5 despite smaller support. Including same-scan contacts yields 150,885 and 745,903.5. Same polarity 5 ppm yields 150,377.5 and 737,360.5. Expanded 10 ppm plus 20 µDa yields 149,500.5 and 733,219 while retaining 95.04% and 95.73% measured. None of these are ranking gains. Only the first rule is primary.

Future comparisons can gather one eligibility flag per component from the original 40170 axis. A three-way OR across windows precedes event aggregation, preserving every candidate's assignment opportunity equally. For a stronger comparison also reconstruct reciprocal-neighbor uniqueness at all shifted coordinates and use integer-tick displacements per [40395](2026-12-12_discovery_recurrence-grid.md). Keep the original result scoped to its asymmetric selection.
