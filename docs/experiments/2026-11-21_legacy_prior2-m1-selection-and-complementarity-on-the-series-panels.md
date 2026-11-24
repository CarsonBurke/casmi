---
date: 2026-11-21
line: legacy
arm: prior2-m1-selection-and-complementarity-on-the-series-panels
status: completed
result: NP-series dev (1,488): popularity .397, NP-first .455, strict inverse .508; oracle selector gain +.205 [.188,.222]; annotated .592 vs unannotated .173 NP-first; Enveda-series prior .006 vs inverse .838
topics: popularity, catalogue-prior, dev-panels, np-chemistry
moved_from: ABLATIONS.md line 29599 at b2b89c7b
---
## 2026-11-21 · prior2 M1 · Selection and complementarity on the series panels

**Registration.** Pair the existing static prior and strict inverse on the
frozen development roles of bench's NP and Enveda leave-series-out panels.
Each panel bag has one target identity (C2). Both reads condition on the
truth formula and use the full known catalogue bucket. Use all development
bags and separately the nominal precursor-window subset. Confirm the archives'
identity and candidate-pool contracts before interpreting paired results.
The prior arms have no fit. The inverse uses the strict HELD_EXCLUDE
whole-source-v2 checkpoint. Keep confirmation scores sealed. No generated
candidates or full-chain comparisons enter this read.

Predict NP-first RR .42–.51 on NP and <.02 on Enveda. Predict ≥.25 NP RR
separation between annotated and unannotated truths. Part of that gap
should shrink after stratifying by catalogue size. Predict that the optimistic
selector which takes the better of inverse and NP-first on each bag beats
inverse by .12–.23 on NP and <.01 on Enveda. This bounds complementarity
for selection between those two orders. It says nothing about the achievable
gain of a fused order or whether a selector can identify its wins without
the answer. Preserve the prior-only top-one rescues and the inverse-only
top-one wins. Check inverse score extraction against bench's published
.50795 NP and .83776 Enveda dev figures. Older prior and inverse results
in the record anchor these ranges. The newly registered reads are the
paired wins, selector and size sensitivity.

CPU only. Minimum is one projection of the signed role ledger, prior,
query and inverse-rank payloads and a small grouped aggregation. Expect
under 4 CPU-s with no more than 200 MiB read, a working data minimum of
about 15 MiB for the projected buffers and peak anon below .25 GiB with
the Python and Polars runtime. Use a 512 MiB idle CPU scope with no swap.

**Result.** The archived counts agree for each arm and the join verifies
the development truth metric keys and catalogue representatives. The prior
uses expected ties. The published inverse archive breaks score ties by
isomer row, so the selector pairs the archived orders under those two
conventions. Intervals resample the signed family clusters.

| Single-truth C2 scope | Bags | Popularity RR@25 | NP-first RR@25 | Strict inverse RR@25 | Selector gain over inverse |
|---|---:|---:|---:|---:|---:|
| NP-series dev, full truth-formula catalogue | 1,488 | .397 | .455 | .508 | +.205 [.188, .222] |
| NP-series dev, in precursor window | 1,439 | .393 | .451 | .511 | +.203 [.187, .220] |
| NP-series dev, annotated truths | 1,002 | .470 | .592 | .427 | +.279 [.258, .302] |
| NP-series dev, unannotated truths | 486 | .246 | .173 | .675 | +.052 [.037, .068] |
| Enveda-series dev, all in window | 1,550 | .006 | .006 | .838 | .000 |

On NP the respective orders put the truth first on 325 and 361 bags
where the other does not. Of the 325 prior-only top-one cases, 296 are
annotated. Switching from popularity to NP-first gains .122 on annotated
truths and costs .074 on unannotated truths. The annotation gap in
NP-first RR is .419 overall, .215 at ≤100 catalogue keys, .481 at
101–500, and .415 above 500. The wider strata do not support the
prediction that catalogue size generally shrinks the gap. Those
intervals are broad roster-size strata. The panel also selects
measured compounds with positive RDKit NP score and distinct scaffolds,
so the contrasts are descriptive. They measure two potentially useful
orderings on selected data. They cannot identify a deployment gain.

Bench's archive reports .475 NP-first over all 2,000 NP-series bags,
compared with .455 on this fixed dev role. The historical bench-v3 NP C2
numbers have a different candidate pool, membership selection and truth
multiplicity. On its matched 113 bags, bench reports clean inverse .259
on known keys and .089 on all keys. The .508 above describes the
series-panel truth-formula bucket. It is not a board proxy.

The original read used 1.37 CPU-s, .094 GiB peak anon, .203 GiB process
RSS and 45.2 MB physical reads, with zero GPU work. A replay with
additional cross-manifest checks reproduced every cell exactly. The signed inputs total
about 6 MB compressed. The process I/O counter includes the runtime
and filesystem reads outside those payloads. Two setup attempts stopped
on an archive ID dtype mismatch and an extra bootstrap grouping column
before reporting scores. The reproduced read is in
`data/tmp/prior2_20261121/series_start.json`.
[Reader](scripts/prior2/series_start.py)

**Design for the learned prior.** Start with regularised, source-specific
formula-conditional choice models that share a small structural term.
Build two features with different supervision:

1. Plant occurrence from terrestrial-plant structure reports in the
   allowed LOTUS and COCONUT data. Keep land-plant lineage and reference
   identifiers, deduplicate shared papers, and exclude ambiguous host
   assignments. Normalize taxa before weighting reports. Learn from formula-matched
   structures using cache-backed Ertl and structural features, with
   a regularized linear Morgan component for broad chemistry that can
   generalize outside annotated families. Separate source effects from
   the shared structure term. A public occurrence count can enter a
   source-independent fit only if its records are disjoint from that
   fold's target channel. Evaluate the structure term with annotation
   hidden to check that it can transfer to unannotated candidates.
2. Public measurement ascertainment from distinct measured owners in
   allowed independent spectral collections. Collapse mirrored
   acquisitions and weight owners within collection without reflecting
   repeated scans. Learn how plant chemistry and independent occurrence,
   PubChem presence, literature and patent metadata shift the distribution
   of measured compounds. Hold out whole collection groups when checking
   calibration. Library membership from the response collection or any
   copy is an outcome, not a predictor.

Each head estimates the probability of a recorded case within a candidate
formula bucket for a specified source population. Catalogue controls
define the denominator of a conditional choice likelihood. Unlabelled
controls may be analytes in another population. Aggregate repeated
formula/source likelihood terms so each distinct candidate is featurized
once and scored once per source bucket. Use exact grouped normalizers
where feasible and inclusion-corrected control sampling otherwise, then
verify calibration with full normalizers on held donor-source buckets.
Use formula-weighted conditional log loss against uniform and fixed-prior
controls, and top-one reliability by source and roster size.
Independent case sources, shared metadata and calibration receipts keep
plant-reporting popularity and spectral-standard selection traceable.
The target plant-extract sampling process, including extract abundance,
detection and the absent mass, is unobserved. Ship the two finite score
features and their support indicators with source-specific calibration.
An unknown source mixture remains a sensitivity parameter.

**Guard and ranker comparison.** Start from bench's signed guarded donors
and candidate binding. Apply CLEAN_SERIES and its separate Enveda Zenodo
key/formula embargo to every fit, feature donor and calibrator, using
metric keys and held families. Before adding catalogue-only targets or
controls, carry the bench CandidateGuard identity/core checks outside the
measured roster and extend the direct Morgan-family veto to those rows.
Fail the admission audit if either label can contain a held identity
or family. Any learned feature consumed by a training ranker is generated
out of fold by family, with the donor spectrum features also out of fold.
Static metadata observed at inference can describe a held candidate, as
long as it does not disclose the outcome being predicted.

Fit four W1-style models with identical folds, capacity, evidence,
route provenance and rows. Compare evidence and provenance alone,
with today's prior features, with prior2, and with both. Assign
membership, popularity, their list aggregates and ranks, and
prior-derived guidance to the old prior arm. Keep route availability
common and disclose the provenance it carries. Run the first paired
read with the already scored strict inverse. Add guarded forward
evidence when it is available on the same donors and panel rows.
Read on the full catalogue and, once strict generated rows and OOF
donor scores exist, on the identical complete served union. Measure
generated-only and known truths separately. Keep the evidence cut fixed
for replacement and report any later cut change as a separate read.

**Predictions for the next milestone.** On single-truth NP-series dev,
expect prior2 standalone to beat the static popularity score (.397) and
land within .025 of NP-first (.455). The likelihood of a reported
compound should improve within held donor sources, even if its ranker
utility is small. Expect +.01 to +.04 RR@25 over guarded evidence and
provenance alone and −.01 to +.02 versus replacing today's prior
block. Expect a change within .01 on Enveda once the readout sees
evidence. The strongest test of transfer is incremental gain on
unannotated truths and on broad within-membership and literature
strata. Include an Ertl-only comparator for the panel selection rule
and all-bag and in-window NP denominators. If pooled gain
disappears there, credit population ascertainment and retain it as
an explicit, separate feature. Promote a replacement only if it
improves held donor calibration and has a positive paired NP dev
effect against the old block with no material Enveda or unannotated
NP regression. Freeze the decision before opening confirmation.
Do not infer a private-board population weight from these panels.

Next count the unique donor identities, independent source records,
guard losses, distinct candidate/formula rows and existing cache hits
before pricing a fit. The minimum is one narrow projection over the
signed donor/catalogue stores and indexed lookup of held identities and
families. Fit and score on CPU using bounded input projections. Any
persistent feature table belongs in the shared data registry. There is
no GPU dependency for this design.

