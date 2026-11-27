---
date: 2026-11-26
line: codex-subspec-np
arm: product-ion
status: completed
result: "Product-ion MS2 finds exact cores on 9/49 heavy H1, 13/166 heavy NP500 and 3/180 missed z_np (one single-cut split); fixed fusion gives no overall lift and K64 table_perm .10080 sits at the .10099 uniform-slot floor."
topics: retrieval-recall, np-chemistry, library-matching, metric-key, eval-protocol
scratch: data/tmp/codex_subspec_np_20261126
---

## 2026-11-26 · Product-ion anchors and measured cores

The [earlier decode study](2026-11-12_legacy_decode-design-spectrum-read-parts-assembly-for-non-database.md)
observed an annotated core ion on .11 of its strict test and .64
for the O-glycoside aglycone controls. This study starts with observed
product ions, searches measured reference spectra and validates the
retrieved exact structures. [Rodríguez et al.](https://doi.org/10.1021/acs.analchem.3c00957)
found substantial aglycone product-ion conservation on confirmed
glycoside pairs. Direct glycoside-to-aglycone equivalence remains a
hypothesis under the present acquisitions, especially outside
O-glycosides. A single MS2 scan can mix several fragment pathways.

Freeze the series- and copy-closed V4 measured fit donor archive.
Bind its 3,406-key outer witness and subtract all registered metric
keys, copy scans and additional exact panel truth keys. Exclude
synthetic Enveda spectra, invalid polarity/adducts and non-single
ions. Search each signed panel bag's first up to nine acquisitions.
Use 12 observed products above 120 Da with at least 14 Da parent
loss, adding up to three observed common-loss candidates. Select
finite high-resolution reference spectra within 15 ppm and in the
same polarity. Deduplicate hits by exact metric identity.

Score one-to-one m/z matches within max(.002 Da,20 ppm), with both
intensity vectors in square-root weight. Remove the matched product
anchor and reference precursor from their respective lower-mass
ladders. Rank by cosine times the square root of reference matched
TIC, attenuate matches with fewer than five ions, and lightly favor
intense anchors. Require three matched ions, cosine at least .35
and reference matched TIC at least .45. Freeze a mass-only control
on the identical anchor and reference windows. Validate top 1 and
5 against the independent truth drawing with an exact proper
stereo-free substructure of at least 10 heavy atoms. Stratify
H1 and NP500 by 550 Da and by absent/low-similarity conventional
analog where the signed score supports it. Keep all denominators.
Read all 204 z_np truths, especially the 180 missed by the v4
single prompt. A proper exact match and a nonempty, connected
single-cut complement with matching adduct-corrected loss are the
bonus decomposition criteria. Report observed shared/shifted peak
pairs separately as localization support.

Score the archived candidates against the top five fixed hits.
Primary score is best supported exact containment with compatible
mass of the nonnegative elemental difference. Use 20 ppm on the
two parent/product masses with an 8 mDa floor. Also report exact
containment without requiring compatible mass. In each declared
K128 panel replay each archived baseline and an untuned fusion
tag using z(baseline) + .5 × primary inside each query. Apply
the independent historical right and permuted K64 nominations on
all 500 NP500 queries, including unsupported truths. Report
score support and uniform-order RR so a sparse or flat foreign
score cannot establish specificity by itself.

Predict a positive spectral margin over the mass-only top-five
control, H1 heavy exact-core reach around .10–.25 and missed z_np
around .05–.15. A strong discovery signal requires a +.05 top-five
margin on heavy H1 or missed z_np. Predict +.00–.02 fusion lift
on heavy H1, smaller NP500 lift, and permutation MRR at or below
.10. Advance an issued ranking rule only with a positive paired
fusion read and the permutation cap. A one-cut witness measures
a feasible core-plus-residue split. Its rate does not establish
exact forward assembly or linkage identification.

The analytic minimum is one signed measured precursor projection,
one polarity/mass lookup per product anchor, exact matching only
inside the returned windows, and structure checks only for rows
whose elements can contain a top-five hit. No model fit, new
chemistry store, GPU or training labels. Estimate .03 CPU-h
for the index and short-window comparisons and .04–.11 CPU-h
for graph cache activation, checks and readout. Plan 1.6–2.5 GiB
peak anon above a .8 GiB floor, four CPU threads and 3.8 GiB
cap. Allow 420 wall-s including cold Numba compilation, receipt
checks and shared-host I/O.

### 2026-11-26 · Positive donor population correction

CPU 27181 passed three numerical fixtures. CPU 27182 stopped
at donor admission after 19 seconds, before retrieval. Its roster
contains 262,318 stored members, including 21,918 with empty
physical scan lists. The signed positive inventory counts the
240,400 members with actual scans. Use the same positive-owner
projection as the Engine A fold builder. Keep all source, owner,
metric-key and copy overlap assertions. Retain the initial cap
and predictions for the otherwise identical retry.

### 2026-11-26 · Recorded polarity admission

CPU 27184 stopped before retrieval because the signed source
metadata includes rows whose recorded mode disagrees with the
adduct's charge. Mirror the existing Omni donor-tape rule and
exclude those acquisitions on both sides. Require the raw donor
adduct and the packed adduct vocabulary to agree exactly. Keep
the work, budget and ranking predictions for the corrected run.

### 2026-11-26 · Frozen read and decision

CPU 27187 completed all five lanes in 88 wall-s and 39.6 CPU-s.
Peak anon was 1.16 GiB, resident 1.22 GiB and total cgroup memory
with file cache 3.62 GiB under the 3.81 GiB cap. It admitted 791,738
measured scans from 73,378 owners after the original 3,406-key
series/copy closure and the panel identity check on 858 distinct
truth keys. The embargo covered 77,019 metric keys and 477,600
physical copy scans. Admitted overlaps were zero. The positive
archive contained 830,980 measured scans before scan-level screens.
Fifty otherwise eligible scans had conflicting recorded polarity
and adduct charge. The search read 3,558 eligible physical query
scans and compared 1,289,303 donor spectra across 22,302 nonempty
windows from 35,638 product anchors. All 48,802 requested drawings
had usable cached graph rows. The label-free hits and source
bindings were written before exact graph comparisons.
[Retrieval receipt](../../data/tmp/codex_subspec_np_20261126/read/retrieval.json) ·
[Full read and usage](../../data/tmp/codex_subspec_np_20261126/read/report.json).

Counts below are queries, including queries with no returned hit.
The top-one and top-five columns count exact proper contained
drawings with at least 10 heavy atoms. Single-cut requires a
connected complement and adduct-corrected elemental loss agreement.
All spectral top-five exact matches on the right panels agreed in
loss mass. Intervals resample query families.

| Panel | n | Spectral top 1 | Spectral top 5 | Mass-only top 5 | Top-five gain, 95% CI | Single-cut |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| H1 K128 | 154 | 4 | 17 | 21 | −.026 [−.089, +.037] | 10 |
| H1 ≥550 Da | 49 | 3 | 9 | 11 | −.041 [−.160, +.087] | 6 |
| H1 Tani <.3 | 72 | 1 | 2 | 5 | −.042 [−.122, +.014] | 2 |
| H1 ≥550 Da and Tani <.3 | 13 | 1 | 1 | 2 | −.077 [−.250, .000] | 1 |
| NP500 | 500 | 14 | 24 | 13 | +.022 [+.004, +.040] | 16 |
| NP500 ≥550 Da | 166 | 7 | 13 | 5 | +.048 [+.012, +.090] | 10 |
| NP500 Tani <.3 | 239 | 4 | 4 | 3 | +.004 [−.016, +.025] | 2 |
| NP500 ≥550 Da and Tani <.3 | 84 | 1 | 1 | 1 | .000 [−.036, +.036] | 0 |
| z_np | 204 | 4 | 5 | 4 | +.005 [−.015, +.025] | 3 |
| z_np never sampled | 180 | 2 | 3 | 1 | +.011 [−.011, +.033] | 1 |
| z_np never sampled and Tani <.3 | 95 | 0 | 0 | 0 | .000 [.000, .000] | 0 |

The H1 panel has 49 bags at the requested 550 Da cutoff. The
NP500 no-precursor-donor query produced no exact hit. Low-Tanimoto
counts use the maximum truth similarity to the ordinary top-four
v4 measured analogs. The 180 z_np misses are from the original
512-draw single-prompt v4 release. One of them had a correct
single-cut core-plus-residue witness (.56%). One other missed z_np
query had two or more distinct observed shifted partner peaks.
H1 and NP500 each had one exact, mass-compatible hit with at least
two shifted partners. These coincidences give little localization
evidence under the registered rule. Lower MS2 peaks can originate
from multiple precursors along a fragmentation pathway, and this
read supplies no direct product-ion isolation.

All scores below use MRR@25 with expected tie order on normalized
metric keys. The standalone score is compared with uniform ordering
on the same candidate set. The three fusion columns show archived
baseline → fixed core-mass fusion.

| Panel | Core-mass MRR | Uniform MRR | E2E v7 | Forward-v3 LL | H1 stage2 |
| --- | ---: | ---: | --- | --- | --- |
| H1 K128 | .02320 | .02441 | .21063 → .20987 | .15428 → .15369 | .50158 → .50158 |
| H1 ≥550 Da | .02291 | .02438 | .14974 → .14974 | .04530 → .04530 | .55074 → .55074 |
| NP500 K128 | .11821 | .11189 | .63407 → .63346 | .55990 → .55634 | |
| NP500 K128 ≥550 Da | .25276 | .24530 | .62973 → .62843 | .60630 → .60684 | |
| NP500 K128 Tani <.3 | .11916 | .11620 | .54291 → .54216 | .47607 → .46950 | |
| NP500 right K64 | .13412 | .12782 | .62536 → .62264 | .56177 → .55777 | |
| NP500 table_perm K64 | .10080 | .10099 | .09609 → .09609 | .08679 → .08700 | |

The H1 release +2q comparator stayed .47249 overall and .51043
on ≥550 Da. NP500 heavy Forward-v3 was the only reported heavy
positive fusion, +.00053 [−.00701, +.00909]. On NP500 K128 the core
score supported 91/500 candidate sets and 24/500 truths, leaving
67 sets where a rival received evidence and the truth received
none. H1 had 31 sets with evidence and 14 supported truths.
A correct recovered core can also be shared by same-formula
rivals. These limits explain how the small exact-discovery signal
can coexist with a weak rank feature.

The standalone historical table_perm limit of .100 was narrowly
missed. The mass condition activated in 2/500 swapped bags and
supported zero swapped truths. Core-only perm was .10037 with 37
active bags. The .10099 uniform order on that roster accounts for
the proximity to the cap. The E2E v7 fusion retained .09609 perm
and still lost on the right table. The preregistered discovery
margin on heavy H1 or missed z_np did not clear +.05. Do not
advance this retrieval or fusion rule as a coverage rescue. Heavy
NP500 shows measurable sub-spectrum conservation, concentrated
in queries with a closer conventional analog. Exact drawings
and observed anchors constrain this falsifier to covered cores
and measured products.

### 2026-11-26 · Final cache geometry fixture

Recheck the three numerical fixtures and add an aromatic conjugate
fixture to ensure a cached drawn core keeps one attachment and
the expected hexose residual. Expect four passing tests. The
work is four small in-memory fixtures plus imports; estimate
under 15 CPU-s and .7 GiB peak anon, with a 1.2 GiB cap and one
thread. The campaign receipts and scoring rule stay fixed.

CPU 27190 passed all four tests in 5.78 seconds of pytest time.
The capped job took 10 wall-s and peaked at .53 GiB anon.
