---
date: 2026-11-25
line: iso-rag
arm: e2e-library-topology
status: completed
result: "The native E2E reader verified 351,632 signed W1 candidates with 46 usable MCS pairs, 113 qualified shifted ions and 921 full-scan exact scores. Ranking lift remains unmeasured."
topics: library-matching, analogs, shortcut-leakage, eval-protocol
code: scripts/iso_rag/topology_sidecar.py
scratch: data/tmp/iso_rag_20261125/e2e-library-topology
---

## 2026-11-25

Bind the E2E trunk's native fragment atom marginals to the guarded W1
donor slots. Reuse signed R25 W1 geometry and compare invariant
ion overlap with the MCS core and displaced ion overlap with
modified atoms. A displaced ion must have a compatible physical
alignment and candidate–donor neutral formula mass. Treat peaks with
both invariant and displaced evidence as ambiguous. Preserve separate
exact cosine pooled over every admitted scan of the fixed R4 exact owners.

Predict reconstruction of the 47 previously mapped, peak-aligned pairs
from the 132 signed DiffSpec witnesses and 921 measured candidate-level
full-scan cosine rows. Require exact parent manifest, native drawings,
donor acquisitions and arrays. Validate row and slot projection, candidate
padding, fit-purpose rejection and initialized score/ABSENT parity.
The W1 inputs are retrospective diagnostics. Use no W1 labels in the
CPU assembly and fit no coefficient. The ranking comparisons motivating
this wiring are in the [ion localization record](2026-11-25_iso-rag_diffspecnet-w1-ab.md)
and [full-scan C1 replay](2026-11-25_iso-rag_e2e-full-scan-c1.md).

Read and hash one 613 MiB parent (reflink staging), its bound graph
and spectrum receipts, and fewer than 100 MiB companion arrays.
Recompute at most 47 one-second MCS searches. Analytic minimum
approximately 5 CPU-s for hashing and decoding and the 47 native
pair mappings. Forecast 15–90 CPU-s, 0.9–2 GiB anon (minimum
0.5 GiB for imported runtime and scratch), two slots, 4G cap,
480 s job limit and zero GPU.


### Native reader result

CPU 26379 rebuilt and reopened a companion over 2,750 signed
W1 bags, 351,632 candidate rows, and 215,948 indexed peak rows.
The parent retains 25 donors and four aligned peak slots. Of
47 reconstructed witness pairs, 46 had a definite core. The
first build admitted one empty core and the reader rejected it.
The rebuild abstained on that pair and certified 113 same-carrier
shift matches in the active slots. The full-scan comparator loaded
921 measured rows from the unchanged exact-owner prefix.

The producer used 1.13 CPU-s with .795 GiB peak anonymous
memory in the scoped build. The companion is 51 MiB. CPU 26377
passed 74 runtime and producer tests. CPU 26381 passed 106 tests
including the broader IsoFormer suite, with CUDA hidden so the CPU
optimizer test stays on the CPU. With learned weights at zero, scores and the ABSENT logit match the legacy path bitwise
on the fixture. With a nonzero exact coefficient, the candidate
residual changes while the ABSENT logit stays fixed. The
normalized absent probability still changes with the candidate
denominator and needs held calibration.

The localizer reads posterior atom-count fractions. It uses
the trunk's detached membership tensor and learns its readout
weights. Joint all-core and any-modified fragment events are
available in the separate sparse CPU diagnostic. The signed W1
companion is evaluation-only. Exercise ranking and true
permutation on independent packs before assigning promotion credit.
[Signed companion manifest](../../data/tmp/iso_rag_20261125/e2e-library-topology/w1-r25/topology/manifest.json)
