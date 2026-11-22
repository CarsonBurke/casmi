---
date: 2026-11-20
line: legacy
arm: d15-where-the-full-510-roster-loses-exact-keys
status: legacy
result: full .510 roster lacks 151 of 2,750 keys (.089127 judge mass): 138 C3 absent by protocol (.084210), 13 C2 (5 cut before roster, 2 mass-window, 6 absent from index); W1 shortlist cut outweighs retrieval
topics: c3-absent-truth, shortlist, retrieval-recall
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 17032 at b2b89c7b
---
### D15 · Where the full .510 roster loses exact keys (2026-11-20)

From the 2,750 signed native queries, the full .510 order lacks 151 keys
(5.49% by count, .089127 native judge mass). Joined the exact indexed
competition key, archived masked raw retrieval, W1 expanded pool, and
physical W1/c2 release rows. The evaluation's C3 catalogue is deliberately masked.
All C3 misses are absent under that protocol. Current membership is
recorded as a counterfactual audit and cannot route a C3 query to the
catalogue. Using its unmasked exact key in a generator or guide would
leak the deleted answer. Hidden catalogue absence remains unidentified.

| Source | C1/C2 retrieved, cut before roster | C1/C2 indexed, mass-window miss | C1/C2 absent from usable index | C3 absent by protocol | W1 first formula right / wrong / unavailable |
|---|---:|---:|---:|---:|---:|
| pub | 1 | 2 | 5 | 86 | 72 / 21 / 1 |
| np | 0 | 0 | 0 | 1 | 1 / 0 / 0 |
| e180 | 4 | 0 | 1 | 51 | 40 / 16 / 0 |
| Total | 5 | 2 | 6 | 138 | 113 / 37 / 1 |
| Native judge mass | .002895 | .000578 | .001444 | .084210 | |

All 13 C1/C2 misses are C2. Within the 138 C3 misses, the unmasked
index contains 133 keys and lacks five. These membership facts leave
all 138 in the C3 writer population. For writer comparisons the primary
offline slice is C3 with truth-to-nearest-library Tanimoto < .7. It
contains 524 queries, with 96 full .510 misses and .080998 missing
native mass. Similarity is an evaluation label for stratification.
The protocol regrouping read only the existing ledgers, taking .029
scoped CPU-s, .239 GiB process RSS and .070 GiB anonymous.

All 150 archived retrieval masses put the labelled truth within 4.255 ppm.
One empty bag (pub C2, indexed absent) has no observed mass-window status.
The deterministic reconstruction differed from 44 of the 150 archived
masses by more than 1e-8 Da (maximum .001381 Da). It is retained only as
an estimate for the empty bag. The two indexed, nonretrieved keys are
pub C2. Both indexed aliases have one fewer H than the charged truth and
fall at −2,275 and −2,044 ppm. An exhaustive same-skeleton check across
the current index found exactly one matching row per key, all candidate
keys resolved. Both true acquisition masses were within 2.16 ppm and
both W1 first formulas differed from truth. This isolates a catalogue
representation mismatch on those pairs rather than a generally narrow
precursor window.

All five raw retrieved truths survived into the expanded W1 pool before
falling outside the full .510 roster. The only one with positive native
weight was pub, with .002895 total mass. Thirteen C3 truths were recovered
in the generated W1 pool and still missed the roster. The c2 archive
contained 12 of the C3 misses, six met the eligibility cut and zero met
the actual 50-write admission cut. The native E180 sample contributes
zero to the reported judge measure. Zero cases were unresolved on the
90.82M-row usable index. The 11 negative certificates cover the six
unindexed C2 misses and five C3 misses, and pertain to that usable index.
The build excludes unsupported database structures.

The first ledger took 9.78 scoped CPU-s, 1.119 GiB RSS and .657 GiB
anonymous. The corrected warm ledger took 6.24 CPU-s, 1.408 GiB RSS and
.626 GiB anonymous. The alias check used 5.73 scoped CPU-s, .761 GiB RSS
and .526 GiB anonymous. These reads used zero GPU-s.

Within the eligible positive-weight misses in this audit, the W1
shortlist cut accounts for more native weight than indexed retrieval
errors. The simulated C3 material is much larger and cannot set the
hidden reach budget. Hold further denovo work for macro allocation.
[Predictions](data/tmp/roster_misses_20261120/PREDICTIONS.md) ·
[Protocol source and formula cells](data/tmp/roster_misses_20261120/protocol_by_source.tsv) ·
[Unmasked membership audit](data/tmp/roster_misses_20261120/by_source.tsv) ·
[Scope receipt](data/tmp/roster_misses_20261120/receipt.json) ·
[All-alias mass witnesses](data/tmp/roster_misses_20261120/alias_mass_check.parquet).

