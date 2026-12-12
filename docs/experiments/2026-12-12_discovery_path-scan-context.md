---
date: 2026-12-12
line: discovery
arm: path-scan-context
status: running
result: unknown
topics: inverse, architecture, speed
code: src/casmi/inverse/scan_context.py, scripts/discovery/path_scan_issue.py, scripts/discovery/path_scan_table.py
scratch: data/tmp/discovery_path_scan_20261212/
---

## 2026-12-12 · Retain conditional support from every admitted acquisition

Search for repeat, ppm drift, writer-input, observed-tail-power and recurrence-spectra found [39684](2026-12-12_discovery_raw-measurement-loss.md) with 12,753/145,876 same-mode repeat pairs visible in the 96 retained slots on visible 400. [39254](2026-12-12_discovery_observed-ion-tail.md) already published physical occurrence addresses for receiver and both raw roles. [38364](2026-12-12_discovery_recurrence-spectra.md) added repeated sparse inputs with a fixed dose and lost .012970 supplied TRAIN. [39705](2026-12-12_discovery_observed-tail-power.md) added all peaks as unit-dose events and lost .25725 on exposed prospective. [33712](2026-12-06_c1_matcher-v6.md) used relative spectrum shifts for library matching. [39313](2026-12-12_discovery_yield-grade.md) reads [16 coincidence features](../../src/casmi/inverse/yield_reader.py) on the retained 96 only. Here additional measurements condition existing events for the same molecule. All 96 peak slots, physical hypotheses, exposure and cost of path enumeration stay fixed.

Implement a 48-channel per-anchor statistical projection of all admitted measurements. Preserve ragged addresses to original observations and explicit omissions. The projection itself is lossy. Estimate between-scan mDa intercept and ppm slope from reciprocal matches, removing the anchor's own correspondence before using the fit. Preserve separate raw and calibrated recurrence, measured power, opportunity, CE, clutter, same-precursor, loss, opposite polarity, complement, two isotope directions and omitted support. No answers, rankings, protected cohorts or candidate-specific features. Test held-out shift recovery, missing modes, self exclusion, neutral alignment, omitted-only evidence, padding, permutations, finite values and BF16 round-to-nearest. Predict calibrated residuals below uncorrected residuals in synthetic coherent shifts and small or no real aggregate change. Expect more than 20% of retained receiver slots to have local omitted recurrence evidence and more than 50% of multi-scan receiver owners to include omitted-only matches. Coverage alone cannot predict score.

CPU-only. Unit tests via cpujob 2 CPUs 3 GiB 41s, .004 CPU-h and 1.2 GiB RSS / .8 GiB anonymous vs .45 GiB imports and a cold Numba compile of at least several CPU-s. Profile the signed real path on an initial owner block via cpujob 2 CPUs 4 GiB 49s, expected 10–25 CPU-s (.007 CPU-h), 3.4 GiB mapped and 1.4 GiB anonymous vs .5 GiB imports and 3–5 CPU-s authenticating source trust, reading the FIT and receiver observations and binding occurrence addresses. Full traversal [69,648,363 FIT peaks](2026-12-12_discovery_rel-ions.md) and 17,351,851 receiver peaks in one authenticated pass, raw roles independently. Predict .02–.04 CPU-h at 4 CPUs, 4–5 GiB cap vs ~7 CPU-s/3 GiB mapped floor for the measured sources, one linear scan of every acquisition and pairwise sorted alignment. Update from the profile before issuance.
