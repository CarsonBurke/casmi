---
date: 2026-12-11
line: discovery
arm: refit-model-catalogue
status: running
result: unknown
topics: inverse, retrieval-recall, eval-protocol, metric-key, shortcut-leakage
code: scripts/discovery/refit_model_catalogue*.py, tests/test_discovery_refit_model_catalogue.py
scratch: data/tmp/discovery_refit_model_catalogue_20261211
---

## 2026-12-11: refit-model-catalogue (discovery)

### 2026-12-11 · Before any catalogue grades or contact with the answer ledger

[37947](2026-12-11_discovery_refit-model.md) established a large difference on a bank
with one answer per query. Its primary .95938 versus .92407 used a median of five
possible keys and supplied the formula. Its closest Tanimoto stratum was much
less decisive. [37965](2026-12-11_discovery_refit-catalogue.md) counted a median
of 2,948 catalogue representatives for those same input formulas. The [older isomer
assay](2026-11-22_omnirow_verifier-information.md) inserted the target, capped rivals
and saw a large drop in incremental evidence on close cases. [37922](2026-12-11_discovery_refit-structure.md)
established the 9,216 physical bit inputs and owner order. No previous open
catalogue comparison found for this teacher.

The primary comparison is frozen joint minus bits, equally weighted expected
RR@25 over **all 18,038 TRAIN fold 0 owners**. Same family closure, enrollment,
measured spectra and training plan as 37947. Keep both 37936 networks and all
their parameters fixed. Use the externally supplied exact count vector to
choose a candidate group, never as a model feature. Require every one of the
20,785,817 unique isomer representatives in 8,352 groups. Score all 88,171,434
query-candidate pairs. Never add a missing answer. No surrogate standard-key
matches, cap on competitors, optimized cutoffs, private data, other evaluation
panel or reserved 992. Register the score tape before opening answers.

Forecast .88 key coverage, .24 joint vs .17 bits RR@25 overall, .54 joint
recall@25 conditional on coverage. Assign .75 probability to a positive primary
change. Expect at least half of represented answers to face a different indexed
structure with Morgan radius-two Tanimoto ≥.65. Expect joint under .20 RR in
the largest groups (≥10,000 keys). The nearest-candidate strata use the catalogue
representative as drawn for the key. Thresholds .65 and .80. Report a cold
query swap within each role-0 formula with at least two owners, preserving all
misses. Rotate by the original lexical TRAIN keys as in 37947. Include the
random-tie baseline and the subset with catalogue support. Use the same expected
tie rule and paired family-cluster intervals conditional on both fits.

The training ledger is positive-only. This role tests catalogue ordering with
known formula and coverage failures. It cannot test formula inference, query
generation, distribution transfer, unknown compounds outside the database, or a
deployment policy. Acquisition artifacts can contribute. Treat the interval as
descriptive after inspecting the earlier probe and sharing candidate banks.

### Compute declaration

Use the [catalogue projection](2026-12-11_discovery_refit-catalogue.md) once per
consumer. Profile genuine measured query projection and representative contiguous
catalogue windows. No answers, predictions or quality read on the profile. Then
freeze the score tape for a separate grade. Use mlq and gpuscope with two CPUs,
4G host and 7G VRAM, no more than 90 GPU-s combined. A distinct formula tile needs
one candidate tower encoding shared across its receivers and both models. The first
layer alone takes 98 TFLOP in total. The 23.94 GB packed read and >3 TB of working
device traffic impose a further floor. Profile forecast 5–13 s, ~2 GiB RSS and
4 GiB VRAM, floor ~3 s / 1.2 GiB host / 2 GiB device for loads and queries.
Full pass forecast 20–62 s and .0173 CPU-h, ~2.8 GiB RSS, 5 GiB VRAM,
minimum ~8 s for startup, streaming and dense scoring with the fixed FP32 rank
precision. Update from profile before admission.

Synthetic tests via cpujob 2 CPUs 3G 34s each, expected 2–7 CPU-s, .6 GiB
RSS, floor 1.5 CPU-s / .4 GiB. CPU-only reduction of fixed predictions via
cpujob 2 CPUs 4G, estimated 8–45 CPU-s, .0125 CPU-h, 1.8 GiB RSS, floor ~4 s
and .8 GiB for streamed paired counts, compact orders and bit operations.
Keep signed aggregate and retrieval proof. Release large transient derivatives
only after all readers finish. Catalogue preparation is budgeted separately.
