---
date: 2026-11-28
line: ideate-reach
arm: cross-carrier-coverage
status: completed
result: "Same-domain and same-polarity precursor-matched carrier pairs qualify for at most 15/193 z_np V5 misses (all proton/sodium) and 36/416 historical W1 C3 parent misses. At .30 conditional RR the z_np board bound is +.0044–.0060 before copy and acquisition filtering."
topics: formula-adduct, c3-absent-truth, forward-model, generation
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Prediction before acquisition census

Biosynthetic tailoring, exact fragment anchors and secondary ordering cannot provide
broad z_np support. Changing precursor carriers can act like an experimental
perturbation: if a product ion shifts with the carrier, its neutral subgraph may stay
constant while its charge site is exposed. The [C1 cross-adduct
record](2026-11-24_iso-rag_c1-cross-adduct-opportunity.md) uses a library reference,
and the [carrier grammar](../ideas/carrier-chemistry-forward.md) expands single-scan
support. This proposal seeks identifiability from at least two measured carriers of
the same unknown molecule before synthesis, without a reference structure.

Use frozen corpus scan ordinals in the [lead physics
tape](2026-11-28_lead_ceiling-audit.md). Count a possible qualifying bag if two
known singly charged monomer adducts with distinct elemental shifts have the same
polarity and domain, and agree in measured neutral precursor mass within 10 ppm.
Also report all polarity/domain matches before mass gating and the count including
different polarities. Preserve scanless bags. This is a generous upper bound:
copy closure and closer acquisition matching can only remove opportunities.
Do not access external peaks or use multiple acquisitions of a test identity in
training. No chemistry prediction follows from the counts.

Predict fewer than 20 of 193 z_np misses qualify and a higher rate in the W1 OOF
C3 parent misses. Kill a mandatory same-query carrier comparison as a +.01 lever
if its perfect-rank upper bound is below +.01 at .27 weight, or its ceiling at
.30 conditional RR is below +.01. This does not test a single-adduct generator or
the usefulness of carrier-aware physics across molecules. Forecast 2–8 CPU-s,
floor 1 for the projected columns and per-bag pairs, under .65 GiB anon.
Zero GPU and no fits.

### Measured upper bound

| Panel | Multiple scans | Distinct adduct, any domain/polarity | Same domain and polarity | Also within 10 ppm neutral mass |
| --- | ---: | ---: | ---: | ---: |
| z_np, n=204 | 52 | 24 | 17 | 17 |
| z_np V5 misses, n=193 | 48 | 22 | 15 | 15 |
| W1 C3 parent misses, n=416 | 323 | 119 | 38 | 36 |

Every mass-compatible pair has a same-library witness. All 15 z_np miss bags have
a proton/sodium pair, as do 25 of the 36 qualifying W1 misses. Both pre-registered
directions hold. Copy closure, energy and precursor-isolation filters may reduce
these numbers. The 15 z_np keys imply board ceilings of +.0147–.0199 at rank one and
+.0044–.0060 at .30 conditional RR. The latter fails the standalone +.01 gate.
For W1, 36/739 from the C3 accounting denominator times .39 × .30 gives +.0057.
These are alternate accounting scenarios. The source data establish opportunity,
and no candidate keys or ranks changed. [Receipt](../../data/tmp/ideate_reach_20261128/cross-carrier-coverage.json)
