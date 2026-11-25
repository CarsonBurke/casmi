---
date: 2026-11-25
line: iso-rag
arm: diffspecnet
status: planned
result: "Prototype passes 24 focused CPU tests, including charge-compatible MCS embeddings and finite gated gradients. Held ranking is pending."
topics: library-matching, analogs, metric-key, editsearch-guided, eval-protocol
code: src/casmi/analog_ctx/diffspec.py
---

## 2026-11-25

The v4 flagship passes true permutation and improves common W1
no-exact-donor MRR@25 by .0524 over v3, with only +.0053 on the
40 NP C2 bags in that slice. The red-team audit points to a new
signal in where fragment ions preserve or cross a candidate–donor
edit. The earlier WL-mapped hard fragment comparison lost .025
tie-adjusted pair accuracy on 101 covered NP500 pairs. The earlier
site proposer also tied its graph-only arm on a 611-pair measured
training set. To test a distinct signal, retain competing
cleavages and their posterior mass. Give ambiguous graph embeddings,
ambiguous peak alignments and unmatched ions an abstention path.
[Flagship](2026-11-25_iso-rag_v4-flash-flagship.md)
[Hard-map control](2026-11-24_analog-ctx_mapped-fragments.md)
[Red-team scope](../history/redteam-clean-sheet-2026-11-25.md)
[ModiFinder](https://pmc.ncbi.nlm.nih.gov/articles/PMC11540723/)

### Prototype

The first contract has three independent parts.

1. Certify a single supported tailoring operation or neutral switch
   using signed formula delta, a structural shortlist, sanitized
   drawing and corrected metric key. Retain the donor atom indices
   for the witnessed operation. Identity-level reachability needs
   no candidate atom permutation. Mapping a generated product onto a
   native fragment mask requires separately verified drawn topology.
2. Search a bounded, charge- and bond-sensitive maximum common
   substructure on the two exact drawings. Keep only atoms with a
   stable role across the admitted embeddings. Propagate attachment
   boundaries to both sides. An unassigned atom stays unknown.
3. For each sparse candidate–donor ion, pool probability over the
   full fragment masks contained in the stable core and over masks
   touching a definite edit. Keep direct and shifted support and
   conflict separate. Marginal atom occupancy cannot represent
   these joint events. The deterministic segment reducer propagates
   gradients to the fragment posterior. Masked or contradictory
   alignments contribute zero evidence.

Prediction for the fixtures is exact edit/key handling, invariance
under atom renumbering with the masks transformed to the matching
native order, correct atom 63/64 packing, and expected gradients
through the sparse support. The fixture suite uses zero GPU.
No ranking or throughput claim follows from these fixtures.

### Native evidence and experiment

Use the v4 signed copy-guarded R25 roster and the frozen incumbent
slates. Reuse the native fragment masks and graph layout. Deduplicate
by exact drawn graph pair for the correspondence and by donor draw
and signed formula delta for the route menu. Run the exact route
index first. Bound MCS work to unresolved supported graph pairs
at the next candidate–donor evidence tier. Treat timeout as missing.
Cache certificates with the drawn row generation, fragment layout,
graph-search policy and version. A candidate/donor metric key alone
cannot key atom masks.

Use sparse native keys for query scan and retained peak, candidate
row, formula row, isotope and ion column. Bind the physical donor
scan and the cleaned donor peak coordinate before forming fragment
alternatives. Formula-level responsibilities distribute over native
cleavage alternatives and a null. Include signed partial fragment
deltas. A nonzero local shift can occur when whole-molecule delta is
zero. Preserve support where a partial shift is the only measured
match. The current multi-alignment features cover the whole
precursor delta and measured neutral loss. Separate carrier
retention from structure-delta hypotheses.

First compare exact-route evidence, formula-only transfer, soft
localization and typed-map scrambling on the same physical pairs.
Match their candidates, donor acquisitions, intensity information
and capacity. Preserve query mass and acquisition regime in the
spectrum-permuted control and recompute spectral pair matches on
both sides. Test localization conditional on exact reachable and
on unresolved edit status. Fit only on independently guarded
corpus pairs. Preserve family, corrected key, series and physical
copy separation through fit, selection and calibration. Read
copy-qualified W1 NP nonmember and no-exact-donor C2 first, then
NP500, H1 and held-native. Require the .11 true-permutation ceiling,
at least +.04 on disjoint W1 and +.06 on W1 NP nonmembers under a
matched v4 baseline. Pair localization accuracy and donor coverage explain
where the rank test has support. Register measured pair counts,
MCS work and CPU/accelerator bounds before opening a panel job.

Keep the full-scan C1 comparator in the existing authorized exact
path. Pool compatible independent scans by acquisition and collapse
duplicate copies before aggregation. Use a fixed reference ledger
and compare full coverage to R4 truncation with the same candidate
and query scans. Raw reference availability is not a spectral
feature.

The separate open dense retriever can feed the same reference
interface. Train from admissible measured scans, with family and
copy holdouts applied before pair sampling. Use a bounded peak
Transformer conditioned on mass and collision energy, and supervise
continuous structural closeness alongside the 8,192-bit fingerprint
objective. Sample close structural and hard spectral negatives
without materializing the quadratic pair matrix. Compare retrieval
on the same guarded donor release at fixed donor count and same
candidate slate. The prototype introduces no reference store,
new retrieval weights or C1 runtime change.

### Prototype verification

CPU 26324 exposed two fixture assumptions. One target has two
supported one-edit witnesses, and the first neutral-switch
fixture always involved atom zero. The revised fixtures preserve
both exact routes and include a switch with no atom-zero operand.
The independent review found that an emitted MCS SMARTS can
omit the search's formal-charge constraint, and that multiplying
a pooled nonfinite padding value by zero can leak it. Restrict
embedding comparisons to shared charge profiles and apply ion
eligibility before the sparse reduction. CPU 26329 passed 24
focused tests, including the charged ambiguity, the atom-word
boundary, ineligible NaN/Inf padding and empty-input backward.
It peaked at 0.46 GiB anon with zero GPU. No held rankings were
scored and the native reader has not adopted the prototype.

### E2E atom-marginal interface

The fast hook in `casmi.isoformer.library_topology` projects the
trunk's native fragment-to-atom marginals onto guarded donor site
masks in one batched contraction. Its inputs are
`membership[B,K,P,A]`, signed `mcs_core[B,K,R,2]` and
`mcs_modified[B,K,R,2]` words, and `mcs_valid[B,K,R]`. Heavy
atom bit a indexes membership token a+1. Slot zero is global.
The helper returns two `[B,K,P,R]` expected atom fractions.
Use the aligned donor width for this hook until tail peak alignments
are signed. Mask literal self-key matches and inadmissible donors
before projection. Unresolved atoms remain in the denominator.

This is a marginal feature. The exact probability of an ion
remaining wholly inside the core or containing any edit site is a
joint event and belongs to the sparse fragment path. The current
E2E membership producer detaches its kinetic posterior. The helper
preserves gradient to its input when that input carries gradient.
The proposed topology fields remain optional and the signed producer
and native trunk wiring are pending. Three focused CPU tests checked
the atom-word boundary, invalid pairs, null peaks, empty donors and
the gradient. Lint and records passed.
