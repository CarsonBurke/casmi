---
date: 2026-12-12
line: discovery
arm: selection-sample
status: completed
result: "39360→39436 direct-vetoed 6,542 of 65,536 intact nominal-mass pairs retained. O4+ N0 27.35% vs 4.13%, 100 exact-formula pairs, public diagnostic only."
topics: catalogue-prior, np-chemistry, data-sources
code: scripts/discovery/selection_sample.py
scratch: data/tmp/discovery_selection_sample_20261212/
---

## 2026-12-12 · Matched public chemistry

Records lookup on np-likeness, selection, density ratio, shelf-audit, origin-density, biosynthesis and prior shift found [fixed shelf](2026-11-28_ideate-prior_fixed-shelf.md), [exposure shift](2026-12-12_discovery_observed-anatomy.md), [formula prior](../ideas/formula-local-prior.md), [prior pretraining](../ideas/structure-prior-pretraining.md), [origin density](2026-12-11_discovery_origin-density.md) and [39283/84](2026-12-12_discovery_observed-path-mass.md). Raw NP-likeness on a popularity-calibrated historical order, spectrum-selected classes and formula-local reweighting did not resolve selection. The current inverse pays +1.68 per log unit of PubChem synonyms but −.32 per log unit of papers and −.18/−.19 on source organisms. It learned these relationships from 70,902 FIT acquisitions with just 175 oxygen-rich nitrogen-free owners. On the independent K2 policy 14 archived firsts flipped to the wrong formula relative to the single-cut condition. Six were singleton competitors. Spectral opportunity normalization alone cannot model source occurrence.

[Source population selection](../ideas/source-population-selection.md) gives chemistry a chance before considering candidate metadata. Stage one draws one candidate per sampled public structure from each of two distinct populations. Case = COCONUT or LOTUS, control = public non-NP structure, same nominal neutral mass, random without replacement within each pool. Use only physical representatives with no radical. A global masked catalogue denial covers the historical withheld addresses and all aliases identified by the normal policy. Select at most 65,536 independent pairs before an opaque family guard. No supervised outcomes. Independent custodian returns only disallowed positions. The H2 authority does not extend to all out-of-library identities. No protected comparisons, submission, or claim of independence from H2. Stage-two chemistry learning requires a separate locked record.

Expect 405–455k positive available rows and 65,536 matched pairs before the guard. Assume 19–35k intact pairs remain after hard denials against all open-library identity, scaffold, skeleton and Morgan contacts. Forecast oxygen at least four, no nitrogen on >25% of remaining NP structures and >5% of controls. A difference less than five percentage points would narrow the available contrast. Verify each selected SID unique and within representative prefix, no masked rows or redundant role, exact nominal mass pairing, no metadata accesses in downstream prediction. Fixtures and release estimated .004 CPU-h, minimum .001 CPU-h from import, 2 GB source read and linear draw. Expected 1.1 GiB anon and 2.4 GiB mapped, .4 GiB anon floor. Use 2 CPU / 4 GiB via cpujob. No GPU. Custody costs reported separately.

### 2026-12-12 · Public axis for exclusion

39358 two fixtures passed. [39360](../../data/tmp/discovery_selection_sample_20261212/axis/receipt.json) yielded 457,666 COCONUT or LOTUS candidates and 89,932,231 controls before sampling. All in the positive pool have at least one mass match. Exactly 65,536 disjoint pairs at 1,299 nominal masses, 861 identical formulas. No historical physical or curated overlap. No exceptional secondary alias was drawn. N-free ≥4 oxygen 26,141 (39.89%) vs 4,253 (6.49%). The census omitted radical rows by design. Receipt 340874e5. 6.10 CPU-s, 2.41 GiB mapped, .79 anonymous. No learning authorized from this unfiltered axis.

### 2026-12-12 · Opaque direct eligibility

[39436](../../data/tmp/discovery_prospective_selection_guard_20261212/receipt.json) direct veto 141c3d7b retains 44,346 positions and only 6,542 intact pairs, well below the 19–35k forecast. Missing canonical alias coverage alone denied 42,845 addresses. 9,049 distinct formulas, 100 same-composition pairs. O≥4 with N=0 remains 1,789 (27.35%) vs 270 (4.13%), nitrogen present for 4,061 vs 5,984. Guard excludes direct contact with all open-library and historical cohorts through visible aliases, heavy skeleton, nonempty scaffold and Morgan ≥.65. It has no independent scope for out-of-library protected roles or indirectly connected analogues. The accepted diagnostic records only aggregate chemically matched differences on already exposed comparison populations. No downstream training set or model is released.
