---
date: 2026-11-25
line: c3-iterate
arm: neighbor-distance
status: completed
result: "At K8 across available lanes, certified ≤2-edit reach is 39/204 z_np, 54/534 z_other and 264/470 masked W1. Single-bridge assembly adds 2, 0 and 35 respectively. At matched K4 historical W1 DB reaches 235/470 within two edits versus 73 spectral and 43 Spec2FP."
topics: c3-absent-truth, retrieval-recall, generation, editsearch-guided, np-chemistry, metric-key, eval-protocol
code: scripts/editsearch/c3_neighbor.py
scratch: data/tmp/c3_neighbor_20261125/
---

## 2026-11-25 · Structural distance of archived C3 database and spectral neighbors

The [exact tailoring read](2026-11-24_c3-search_exact-tailoring-audit.md) found certified one/two-edit support from
same-formula catalogue PMI neighbors for 26/35 z_np and 28/51 z_other truths at K=8. Unrestricted library analogs
supported 3/8 and 0/6 respectively. The [shift-site read](2026-11-25_c3-iterate_shift-motif-site.md) found no new
exact keys through the single-port motif menu. The [W1 recovery audit](2026-11-24_iso-unified_w1-recovery.md)
identified 470 specifically simulated C3 native misses with a hidden exact same-formula catalogue hit. For this
read W1 is a historical simulation, z_np and z_other are series-guarded clean-z, and their counts stay separate.

### Freeze then label

Use all 204 z_np, 534 z_other and the 470 queries with `catalogue_same_formula_historical_pool_no_hit` in the
signed W1 recovery report. The clean-z lanes are archived same-formula catalogue PMI, v2 Spec2FP over
physical same-formula catalogue candidates, and unrestricted/delta-compatible guarded hybrid entropy library
neighbors. Pack-injected benchmark drawings are outside the physical catalogue lane. Do not reintroduce the
four quarantined clean-z acquisitions to read archived scores. W1 uses served candidate formula hypotheses
for the archived W1 and Spec2FP DB reranks and its signed candidate-blind Iso-RAG donors. Own metric keys and
other held-out identities and prohibited reference acquisitions are unavailable as parents. The C3 guards and
W1 source guards apply within their recorded domains. Preserve every query denominator including missing and
short retrieval lists. Seal membership and original rank before reading truth drawings. The comparison asks how
close archived seeds are in each acquisition regime. The clean-z DB has a supplied formula advantage. W1 has
historical candidate-pool and fold exposure. Keep both caveats explicit. The archived Spec2FP scores are
conditional reranks. No signed independent native DreaMS structure retrieval exists for these panels.

### Readouts

Use the best among the archived top 1, 4 and 8 by each structural endpoint separately. Primary headline includes
K=4 for the common cap and K=8 for the wider archived sources. Use connected atom-maximum MCS on canonicalized
stereo-free heavy-atom drawings, exact element and bond order with ring-to-ring matches and complete rings.
Report both truth coverage and atom Jaccard. Retain a timed-out witness as a lower bound and cap its upper bound
by shared element counts. Report exact nonempty labeled Murcko matches and labeled same-fragment BRICS matches
of at least three heavy atoms from a native all-BRICS-bonds cut. Count changed mapped bonds and connected
unmatched components using one completed MCS embedding. These operation counts are heuristics for a local edit
menu. Confirm mechanically reachable one-/two-step products with the existing exact tailoring/switch audit.
Three operation cases have no exact three-step certificate in this run. Also test exact rooted two-parent bridge
assembly per lane and its union at K=8. This last oracle checks whether the two sides of a true single-bond bridge
exist on distinct allowed parents and can reassemble to the competition key. It does not test fragment localization,
multicut assembly or nomination ranking. Compute paired within-query DB–spectral differences on common support.

### Predictions and compute

Predict at K=8 that same-formula DB seeds will exceed unrestricted spectral analog coverage by .10–.25 median
truth-heavy-atom fraction on clean-z and have at least twice the exact two-edit witnesses. Predict W1 DB advantage
of .05–.20 MCS fraction and substantial variation by annotated W1 source pool. Predict fewer than 10% exact
single-bridge assembly witnesses on each clean-z cell. Stack decisions in order of binding shortages. Many high-MCS
neighbors plus few exact edit witnesses favor a learned conditioned rewrite over a wider fixed grammar. A strong
exact edit census supports fixing beam nomination. Fragment assembly only merits an isolated follow-up if it adds
verified support beyond the best single-parent edit paths. These structural results alone cannot establish achieved
writer recall or relative accuracy of new retrieval systems.

The stage projects archived scores and physical keys, verifies receipts and looks up only its retained catalogue
indices and donor bindings. Budget 20–110 CPU-s (floor 12) and 1.8 GiB peak anon (floor .6) with two CPUs,
cap 3.5 GiB. The distance read compares at most 38,656 donor–query slots before drawing deduplication and uses
one MCS per distinct pair, one capped search second per pair, one checked one/two-edit menu intersection per
eligible pair and one reused bridge graph per unique donor. Floor .12 CPU-h and expected .25–.90 CPU-h at four
cores. Expect 1.3–2.4 GiB peak anon (floor .9), cap 3.5 GiB. Use an 18-minute admitted read allowing the
predicted timeout tail, with pair-level cancellation counts and scope accounting. No GPU inference or training.

### 2026-11-25 · Frozen W1 authority correction before labels

Stage job `25668` stopped before writing a slate. The copy audit signs the native W1 roster `eval.json`, while the
Iso-RAG input separately signs native scorer `evidence.json`. Validate those relationships against their respective
roles instead of comparing the two digests. Preserve original spectral ranks when applying an additional W1 exact-key
veto, and verify the W1 label authorities against the stage receipt. For each contrast with censored MCS pairs report
paired median lower and upper gaps. A zero-atom MCS has no mapped edit-count witness. Show the W1 source-pool strata
and count which exact bridge assemblies add support outside the full single-parent two-edit union. All changes are
fixed before any successful slate or truth read. The unchanged archival and CPU budgets still apply to the retry.

Retry `25677` confirmed the native W1 acquisition and copy authority and stopped at the catalogue roster digest.
The Spec2FP pack binds a different physical shortlist export than the legacy listing path. Load and verify the
export the original pack builder used. Check the clean-z parents against the signed W1 outer key embargo as well
as the signed C3 embargo. The stage still reads no held truth drawings. Use the same predeclared retry budget.

Stage `25690` sealed the joint input before opening any truth drawings. The observed same-formula PMI archive
has eligible lists for 199/204 z_np and 518/534 z_other. Physical Spec2FP lists cover 114 and 370 respectively.
The two W1 DB rankings share 129,822 eligible physical possibilities over the 469 nonquarantined queries.
Each emits 3,749 metric-distinct top-eight rows. W1 spectral coverage is 468/470 with 1,830 signed rank slots
and 33 additional exact-key vetoes. The historical panel's source cohorts are 335 Enveda-180, 134 public and
one NP. Job `25690` used 4.70 CPU-s in the staging scope at 1.34 GiB peak anon. The archive joins used cached
scores and returned far fewer drawings than any production full-catalogue lookup. [Sealed stage](../../data/tmp/c3_neighbor_20261125/slates/slates.json).

### 2026-11-25 · Structural read

Top-four results use the full panel denominator for scaffold, BRICS and edit counts. MCS and Jaccard are
conditional medians of the best neighbor among issued rows. The MCS interval reflects cancellation bounds.
Edit witness columns are counts for exactly one and at most two verified steps. The mapped ≤3 column is
based on a single completed MCS mapping and has no path certificate.

| Panel | Lane | Coverage | MCS truth fraction | Atom Jaccard | Murcko | BRICS | Mapped ≤3 | Verified 1 / ≤2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| z_np | DB PMI | 199/204 | .360–.393 | .220–.244 | 19 | 74 | 113 | 20 / 27 |
| z_np | DB Spec2FP | 114/204 | .302–.307 | .178–.182 | 5 | 14 | 54 | 0 / 0 |
| z_np | Spectral | 203/204 | .320–.348 | .212–.229 | 18 | 65 | 139 | 3 / 8 |
| z_np | Spectral delta | 194/204 | .374–.410 | .247–.285 | 20 | 70 | 118 | 0 / 5 |
| z_other | DB PMI | 518/534 | .346–.347 | .209–.210 | 44 | 294 | 347 | 24 / 41 |
| z_other | DB Spec2FP | 370/534 | .250 | .143 | 8 | 65 | 220 | 0 / 0 |
| z_other | Spectral | 534/534 | .346 | .243 | 27 | 281 | 414 | 0 / 6 |
| z_other | Spectral delta | 487/534 | .308 | .200 | 15 | 240 | 338 | 0 / 5 |
| W1 C3 | Historical DB | 469/470 | .609–.611 | .438–.440 | 106 | 359 | 411 | 153 / 235 |
| W1 C3 | DB Spec2FP | 469/470 | .321–.333 | .194 | 25 | 166 | 362 | 22 / 43 |
| W1 C3 | Spectral | 468/470 | .591–.595 | .441–.444 | 84 | 351 | 412 | 43 / 73 |

On clean-z the same-formula DB PMI lists buy a sizable exact edit advantage with only a small paired MCS
difference. At K=8 the paired median MCS fraction gain versus unrestricted spectral donors is [.000, .039]
on 199 z_np queries and [.000, .000] on 518 z_other queries. The paired Jaccard difference is [−.023, +.004]
and [−.029, −.028], respectively. At the same cap, PMI gives 31/204 and 51/534 exact two-edit witnesses,
versus 8/204 and 6/534 for unrestricted spectral donors. On common support PMI rescues 29 and 48 such queries
while losing six and three respectively. Spec2FP loses to the spectral oracle on paired median MCS even after
accounting for cancellations: [−.072, −.036] on the 114 z_np and −.115 on the 370 z_other. Its K=8 exact edit
support is 2/204 and 0/534. These are conditional reranks over the physical catalogue bucket the archived
reader saw. Their coverage and composition differ from the PMI archive.

On masked W1, the two database arms rank a common physical shortlist across the served formulas. At K=4
historical W1 and spectral donors have paired median MCS and Jaccard gaps of zero, but historical W1 adds 174
exclusive two-edit cases and loses 12 on the 468 common queries. A top-four candidate has the truth formula
in 432/470 historical-DB queries, 333/470 Spec2FP queries and 72/470 spectral queries. The historical exact
edit advantage holds within public material (70/134 versus 15/134) and Enveda-180 (164/335 versus 58/335).
These gains measure a search opportunity on the historical W1 score and catalogue-masking policy. W1's fit,
retrieval exposure and scoring priors differ from the strict spectral reader and from genuinely absent clean-z.

| Full panel | Any lane exact ≤2 at K4 | Any lane exact ≤2 at K8 | Any lane exact 1 at K8 | K8 bridge assembly | Additional bridge cases beyond ≤2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| z_np (204) | 33 | 39 | 25 | 2 | 2 |
| z_other (534) | 44 | 54 | 28 | 16 | 0 |
| W1 C3 (470) | 252 | 264 | 175 | 160 | 35 |

K8 unions use all available slots for each lane. W1 has four spectral slots. Two-edit support before pruning
is 19.1%, 10.1% and 56.2%, with exact bridge unions increasing it to 20.1%, 10.1% and 63.6%. On clean-z,
only 41/204 and 41/534 have an observed strict MCS covering at least 80% of truth atoms at the wider cap.
The element bounds on canceled searches allow at most 76/204 and 44/534 at that threshold. Shared BRICS
fragments therefore offer partial evidence despite sparse support for the tested exact assembly. A small
mapped operation count alone gives a poor reach forecast. For example, 339/534 z_other queries are within
two mapped operations of a spectral donor's first MCS embedding, while only 6/534 have a certified path
within two legal edits. Additional exact third-step reach and other assembly grammars remain open.

These data support a matched nomination/verification run for beam recovery on the W1-like verified subset.
For genuine C3, the ceiling priority is to find better structural parents and test a writer conditioned on
both DB and measured analogs. Current Spec2FP ranks are a weak supply source. Blind raw-precursor catalogue
search and analog-fingerprint retrieval over the same mass windows can separate supply from the supplied-formula
advantage in this audit. Retain the fixed beam as a measured auxiliary. A single-bridge assembly lane has small
incremental clean-z support under the observed parents. No claimed gain in live output or ranking was inferred
from these oracle witnesses.

Job `25694` processed 28,940 lane rows and 28,152 distinct bag/key pairs, with 363 canceled MCS searches across
lane rows. The run used 1,331.8 CPU-s, 2.25 GiB peak anonymous memory and zero GPU. The [final receipt](../../data/tmp/c3_neighbor_20261125/read/read.json)
includes K=1/4/8 metrics, paired contrasts, W1 strata and assembly witnesses. The [per-pair table](../../data/tmp/c3_neighbor_20261125/read/pairs.parquet)
and [bridge witness table](../../data/tmp/c3_neighbor_20261125/read/assemblies.parquet) hold the exact endpoints
for the across-lane union. Seventeen focused tests and the records check passed.
