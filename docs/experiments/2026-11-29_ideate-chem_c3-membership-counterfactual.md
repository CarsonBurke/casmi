---
date: 2026-11-29
line: ideate-chem
arm: c3-membership-counterfactual
status: planned
result: unknown
---

## 2026-11-29: c3-membership-counterfactual (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction before reading masked feature values or replay scores

W1 v2 removes true catalogue drawings before edit/guided
generation and withholds own spectra. Predict at least 95%
of reached C3 truth rows have zero PubChem popularity and
unset catalogue flags in the deployed ranker's inputs (P=.85).
Expect the ranker to benefit from restoring those inputs, but
stock writer rows have no LightGBM input. Predict 30–90 of
376 old in-list losses resolve to rank 1 and .008–.020 of
nominal board RR is explained by the mask (P=.60). Fewer
than 30 resolutions or less than .008 nominal credit falsifies
that sized prediction. Freeze rows, spectra and fitted weights.
Restore direct catalogue metadata from the served snapshot by
candidate standard identity, and report unsupported aliases.
Recompute query/formula-relative features; replay the signed
ranker and the deterministic writer placement using archived
likelihoods. Exact masked control parity and available writer
reads are prerequisites for an exact issued claim. Report any
conditional replay separately. Do not restore the excluded
truth's own spectra in this structure-only counterfactual.

Compute floor is reading memberships and touched query
slates plus prediction by five shipped boosters. Budget
roughly 60–180 CPU-s and <1.5 GiB anon with bounded batches,
two CPUs and a 3 GiB admission cap. No H2, GPU or fitting.

[Exact location baseline](2026-11-29_ideate-chem_c3-issued-location-census.md) ·
[Unmasked membership certificate](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)
