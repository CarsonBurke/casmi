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

### What the two class labels mean

The v2 W1 harness drops matching true rows from the DB/library
candidate output immediately after `build_candidates`. It also
applies C3 truth-aware exclusions to edit and guided seeds,
and applies the shared held-library and per-query analog
exclusions. The pool merges give newly created rows zero
popularity and false membership flags, with no fresh
catalogue annotation lookup. The frozen feature compiler
uses the raw flags and log counts, combined prior gaps
and percentiles, and formula-level aggregates. Writer-only
rows do not pass through either LightGBM stage. Slot fill
uses membership on listed rows, with a separate written
hypothesis branch.

The repository's archived account quotes the host C3
definition as “not in PubChem.” The mirrored description
defines C1 by public spectral references and allows
PubChem or COCONUT structures without those references in
C2. The hidden truth roster, class prevalence, catalogue
snapshot details and membership in other catalogues are
unverified. The board's probe-based .20–.27 pertains to
our snapshot and the submitted masks. PubChem-known truths
that lack only reference spectra can carry their true
structure priors on the board and belong to C2 under
that description.

[Archived host definition](2026-11-09_legacy_e180-c3-is-a-simulated-deletion-the-hidden-no-db-class-is.md) ·
[Board probe assumptions](2026-11-20_kaggle_board-probes-for-the-hidden-population-cpu-only.md) ·
[Indexed competition-description mirror](https://www.kaggle.com/code/evgendvorkin/enveda-casmi-2026/input?scriptVersionId=350922451)

### Native Stage 2 result and downstream replay gate

Of 853 signed Stage-2 truth drawings on 640 owners, the
stock inputs have one PubChem flag, one COCONUT flag, zero
LOTUS flags, and zero library flags or direct library scores.
Each PubChem count field is positive on just one row.
The served table would supply 682 PubChem flags, 507 positive
literature counts and 663 positive synonym counts by exact
standard identity. It supplies 687 catalogue annotation
witnesses overall. Among the 376 issued losses, the native
slate reaches 163 owners with 198 truth drawings. The
annotation join covers 170 drawings on 162 owners.

On all affected archived Stage-2 slates, masked booster
predictions reproduce the signed values bit for bit.
Restoration changes top-1 counts from 39 to 104 of 162
(70 entries, five exits), and native RR from .47568 to
.76406. The median restored truth score moves by +1.57129.
This is a Stage-2 diagnostic. Exact issuance still has C2
fusion, insertion and slot fill. The other 214 issued
losses include 213 stock writer truths and one graph truth
without an exact standard annotation witness.

Job 30410 used 16.37 CPU-s and .31 GiB anon
(2.69 GiB including cache). The first queued launch was
cancelled before start when static inspection found the
historical environment lacked the modern receipt module.
The downstream masked fixture reproduces the literal list.
Replay the 162 covered native slates using stock writer
reads and draws. If the top formula changes, retain the
archived formula only for the conditional result. Compare
exact independent-owner changes and joint-cohort RNG
coverage separately. A full changed-cohort run would
require fresh writer reads where coverage fails.

Downstream cost floor is two passes over about 80,000
shortlist rows, plus reads of the signed ranking archives.
Based on the archived worker and signed owner fixture,
expect up to 240 CPU-s, about 160 s wall including source
verification and subprocess starts, and 1.2–1.5 GiB anon.
Reserve two CPUs, 2.5 GiB and a 240 s runtime limit.
