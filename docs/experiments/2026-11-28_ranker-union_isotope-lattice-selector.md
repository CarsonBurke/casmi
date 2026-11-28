---
date: 2026-11-28
line: ranker-union
arm: isotope-lattice-selector
status: planned
result: unknown
topics: formula-adduct, retrieval-recall, forward-model, training-recipe, eval-protocol, speed
parent: 2026-11-28_ranker-union_formula-picker.md
scratch: data/tmp/ranker_union_20261128/isotope-lattice-selector/
---

## 2026-11-28: isotope-lattice-selector (ranker-union)

Predict a formula directly from observed acquisitions. Enumerate the
registered native composition index within 20 ppm of each plausible
adduct's neutral mass. Use recorded valid adducts and bounded common
adducts of the recorded polarity when the adduct is missing. Across
each query, deduplicate formulas and preserve every candidate through
scoring. Include measured precursor isotope residuals where observed,
and count each product peak once when the Physics-v6 formula lattice
can explain its mass. Retain a top-two or top-three output from
the same menu. The legacy shortlist has no role in fitting.

Reuse the v6 residue-index matcher and native carrier and isotope
geometry. Group compatible formula hypotheses by element support.
Search their shared envelope once, then intersect the exact matched
fragment counts with each original count box. Require parity with
the existing single-formula matcher. Fit a small supervised ranker
on the signed V4 family/copy routes. Score each fold from an
excluded-fold fit and reserve independent selection owners. Fit a
full V4 model for the held reads. H2 stays sealed.

The previous stock picker on raw W1 reached .8202/.9060 and on H1
.6948/.9221 at one/three. Predict that the new evidence improves
at least one of those top-three reads by .015 on the comparable
window. The baseline targets are .939 W1 and .974 H1 for legacy
top one. Predict that top three can approach H1 but that top one
will remain lower on both. W1 raw physical precursor and exact
archived neutral-mass replay are separate. The archive supplies a
frozen context for pairing and uses a simulated precursor policy
on part of W1. Report menu reach, top one, top three, and paired
family intervals on the complete 1,713 W1 and 154 H1 denominators.

Measure exact held feature preparation first. Earlier monoisotope
H1 took 18.2 CPU-s for 16,297 formulas. The native lattice scan on
known formulas took 9.79 CPU-s for 9,848 acquisitions with additional
controls. Exact envelope sharing should reduce the per-hypothesis
cost. Predict 15–160 CPU-s on H1 (3 CPU-s feature/I/O floor), two
CPUs, 2.5 GiB host, and 180 wall seconds. W1 raw and archived-mass
contexts share the same measurement store. Predict 30–260 CPU-s per
W1 context (6 CPU-s floor), two CPUs, 2.5 GiB and 240 wall seconds.
Estimate all-V4 cost from that physical work before queueing full
feature tapes and fits. No GPU work for the first extraction.

[Previous raw picker](2026-11-28_ranker-union_formula-picker.md) ·
[Native lattice audit](2026-11-28_specworld_physics-v6-ceiling.md).

### 2026-11-28 · Match the held precursor context

Project the same frozen W1 pool query masses that the legacy
formula archive used. The pool has a constant mass per query
for 1,712 of the 1,713 signed owners. Retain the unmatched owner
with an empty matched menu. Build an independent raw context on
all owners. Both keep the exact 4,282 signed W1 scans. H1 keeps
the 154 measured owners and 1,997 scans. No target enters the
projected window data. Expect 3–15 CPU-s from one 1.245 GB
receipt check and projected read, with a 1–2 CPU-s floor,
.6–1.0 GiB anon, two CPUs, 1.5 GiB and 45 wall seconds.

CPU 29020 verified both W1 lanes have byte-identical physical
scan ordinals and found 1,060 different neutral window centers.
The projection took 1.293 CPU-s and .572 GiB anonymous.

Price complete V4 extraction with a label-free profiling sample
across mass and acquisition-count strata from the signed fold
roster. Measure actual formula rows and physical geometry with
the production scorer and count matches without exporting training
features. Use 300–1,000 physical query bags, preserve stratum
weights for extrapolation, and report fixed costs separately
from scoring. Expect 8–110 CPU-s with around 3 CPU-s minimum for
metadata and residue-index reads, under 1.25 GiB anonymous, two
CPUs, a 2.5 GiB cap and 150 wall seconds. Full-V4 work awaits
the observed profile. This profile supplies no fit or accuracy
evidence.

CPU 29021 measured 34.97 CPU-s at .675 GiB anonymous for 154 H1
queries, 1,997 scans and 16,611 distinct formula rows, with 206,815
admitted formula/adduct/acquisition observations. On the 600 V4
owners, CPU 29022 measured 32.28 scoring CPU-s for 40,290 rows from
1,679 scans and 113,993 admitted observations. Peak anonymous was
.723 GiB. The projected full V4 cost is 12,935 CPU-s for about
16.14M rows and 45.67M observations with the serial reader.

Compare the exact same V4 600-owner stratum sample once with one
worker and once with four. Reuse shared read-only peak/index maps
and one bounded lattice cache per worker. Verify feature bytes
match in publication order. Price 60–110 CPU-s total, with an
8.1 s ideal four-worker wall floor and 12–27 s expected four-worker
scoring wall. Allow .9–1.3 GiB anonymous, four CPUs, 2.5 GiB host
and 150 seconds. Formula matching retains the same response law.

### 2026-11-28 · Full routed extraction and fit budget

CPU 29024 reproduced the exact feature digest at one and four
workers. The scored sample took 30.33 wall seconds and 30.26
CPU-s at one worker, and 12.49 wall seconds and 43.79 CPU-s at
four, with .89 GiB peak anonymous. Project about 17,546 CPU-s
for all four production roles. The observed serial scorer
projects about 12,125 CPU-s of identical work, or 3,031
aggregate wall seconds at perfect scaling on four CPUs.
Expect 1,240–1,320 seconds per production role before output
and variation. Allow 2,100 seconds and 2.5 GiB per four-worker
job, with about .7 GiB of resident maps and runtime fixed
state before worker scratch and output chunks. The 134-owner
selection role uses one CPU, 1.5 GiB and 90 seconds, with
about 8 scored CPU-s projected and roughly .6 GiB fixed state.

Train one stock model and four excluded-fold models on the
same signed tape. The stock fit consumes about 16.1M rows
and each complement about 12.1M. Twelve float32 columns
account for about .72 GiB and .54 GiB respectively, before
groups and learned histograms. Budget 200–700 CPU-s per fit
for parquet materialization, binning and bounded histogram
passes, with an estimated 100–300 CPU-s floor for binning
and the measured selection-plateau hypothesis. Expect
2.6–3.7 GiB anonymous for stock and 2.1–3.2 GiB for a fold.
Allow four CPUs, 5 GiB and 360 wall seconds each. Expect the
held replay and paired bootstrap to cost 2–30 CPU-s per panel,
with roughly 1 CPU-s input/aggregation floor and .6 GiB
expected anonymous (two CPUs, 1.5 GiB and 90 seconds). OOF
aggregation processes the complete four folds in one pass.
Budget 10–70 CPU-s, floor about 6 CPU-s for signed inputs and
key joins, around 1.5 GiB expected anonymous (two CPUs,
3 GiB and 150 seconds). This phase uses no GPU work.

Re-extract H1 on the production implementation and check the
first H1 profile's feature bytes. The earlier profile preceded
parallel publication and fallback-adduct corrections. Expect
30–45 CPU-s, about 3 CPU-s of fixed work, roughly .7 GiB anonymous,
one CPU with a 1.5 GiB cap and 90 wall seconds.

### 2026-11-28 · Sealed held features

H1 production replay CPU 29043 exactly matched the original
features and query Parquet bytes. It took 40.25 CPU-s at .672
GiB anonymous and retained 16611 formula rows across 154 owners.
The raw W1 tape (CPU 29025) retained 164601 rows and 1711
nonempty menus, using 143.17 CPU-s and .967 GiB anonymous.
The archived-mass W1 tape (CPU 29027) retained 155839 rows
and 1712 nonempty menus, using 165.10 CPU-s and 1.040 GiB
anonymous. Owner 910 has no archived center and remains in the
denominator. The signed selection tape (CPU 29032) retains all
134 owners, with 12790 rows, 21.62 CPU-s and .981 GiB anonymous.
The full production tapes are jobs 29028–29031, complement and
stock fits 29033–29037, held reads 29038–29040, and the OOF read
29041. The 32 focused tests passed in CPU job 29042.
