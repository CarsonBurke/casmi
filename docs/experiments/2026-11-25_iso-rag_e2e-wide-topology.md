---
date: 2026-11-25
line: iso-rag
arm: e2e-wide-topology
status: completed
result: "Label-free W1 R25 pilot verifies 597 measured MCS pairs on 507 of 8,192 nominees and 18,538 ion alignments across all 25 donor slots. Ranking lift remains unmeasured."
topics: library-matching, analogs, shortcut-leakage, eval-protocol
code: scripts/iso_rag/topology_wide.py
scratch: data/tmp/iso_rag_20261125/e2e-wide-topology
---

## 2026-11-25

Test whether sparse native peak and site evidence can cover physically
guarded R25 donor slots without an exact-edit certificate. The fixed
one-edit diagnostic reached 66 of 12,416 candidate slots. The first
native companion loaded 46 definite-core MCS pairs in the aligned
prefix. [Fixed comparison](2026-11-25_iso-rag_diffspecnet-w1-ab.md)
[Native prefix](2026-11-25_iso-rag_e2e-library-topology.md)

Choose 64 evenly spaced signed W1 bag IDs by integer midpoint strata.
Probe at most 12 candidate–donor pairs per bag and two donors per
candidate using signed measured donor presence, positive Flash entropy,
Morgan Tanimoto at least .45, native graph validity and literal
non-own-key identity. First consider the best qualifying pairs by
physical rank, with rotation across bags for rank coverage. Fill from
descending Flash entropy to the fourth power times Tanimoto. Run
at most 768 one-second MCS calls without retries. Use zero truth
labels or exact-edit predicates for admission.

Align each distinct selected physical donor only once per independent
query acquisition. Sign direct and compatible shifted peak weights at
native query peak coordinates and the signed donor slot. Abstain
when both plausible alignments reach the same ion. Require matching
dehydration state for a neutral shift, and match a candidate's formula
delta to the measured neutral mass in the model. Retain the same C1
full-scan comparator. Verify sparse reopen, physical tail slot and peak
projection, exact score parity, zero initialization, and fit exclusion.

Predict greater candidate and physical donor-slot coverage than the
earlier scout, with usable topology in at least 12 distinct tail slots.
Measure verified candidates, pair and peak counts, and wall and host
cost. The scope is diagnostic. Use no learned ranking or W1 tuning.

The analytic minimum is one graph parse per touched drawing, one
MCS search per distinct tested structure pair, one spectral alignment
per distinct selected physical scan pair, and one streaming pass
over roughly 3.24 GiB of signed packed and reference coordinates.
Cap the physical work at 12,288 scan pairs. Upper bound 768 seconds of serial MCS timeout and 100 seconds
for signed I/O and physical alignments under the 890-second hard limit.
Forecast 15–250 CPU-s and 1.1–2.3 GiB anonymous memory (minimum
0.5 GiB for imports and numeric projection), two CPU slots and 4G
cap, zero GPU. The pilot packs length-indexed sparse rows rather
than dense candidate-by-25-by-peak arrays.


### Signed W1 result

CPU 26389 sampled 64 W1 bags with 8,192 nominees. The broad
filter admitted 20,066 pairs on 3,131 nominees. With the fixed
budget, 637 pairs on 546 nominees reached MCS. The mapper certified
598 pairs with a definite core. One had no usable physical peak
match and was omitted. The sparse pack retained 597 measured pairs
on 507 nominees (6.19% of the sampled slate).

All 25 physical slots had at least one retained pair and measured
ion. The 21 tail slots contributed 379 pairs and 12,991 of 18,538
ion alignments. Across the full width, 3,765 alignments were
carrier-corrected shifts. All 921 full-scan C1 scores and their
coverage mask are byte-identical to the previous pack.

The signed companion uses 2.6 MiB. The build took 46 s within
its scope, 45.47 CPU-s and .90 GiB peak anonymous memory. CPU
26385 reached publication and failed on a NumPy integer in the
report. The corrected manifest was serialized and reopened in
26389. Native projection gathers at most two certified site slots
per candidate. CPU 26390 passed 112 tests, including parity between
the R4 and sparse tail readouts at matching physical evidence.

This pilot measures feature coverage on label-free W1 strata.
The earlier exact-edit comparison used a different cohort.
The W1 sidecar is diagnostic and the native fit path rejects it.
The next ranking read needs independent fit and held companions
plus a matched true-spectrum and permuted-spectrum comparison.
[Signed wide companion](../../data/tmp/iso_rag_20261125/e2e-wide-topology/w1-r25/topology/manifest.json)
