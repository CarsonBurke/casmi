---
date: 2026-11-21
line: legacy
arm: prior2-donor-and-support-census-registration
status: completed
result: prior2 donor prior: NP-series RR@25 popularity .397, NP-first .455, plant .193, measurement .127; bench v3 NP known .836/.848/.112/.085 (popularity/NP-first/plant/measurement); plant NLL -.495 nat vs uniform but top-choice weak
topics: catalogue-prior, popularity, np-chemistry
parent: 2026-11-21 · prior2 M1 · Selection and complementarity on the series panels
moved_from: ABLATIONS.md line 29831 at b2b89c7b
---
### Prior2 donor and support census registration

Read raw LOTUS land-plant records and the signed roster-v2 measured
training register before constructing model controls. LOTUS is the
strict occurrence target because it links a specific organism and
reference to a structure. COCONUT puts organisms and DOIs in separate
lists, so it cannot supply the same supervision without inventing
links. Require a land-plant lineage, an identified taxon and an
identified reference. Collapse DOI and Wikidata aliases with witnessed
links, then deduplicate records. Report how this changes counts and
formula coverage. Count measurement cases by source and formula on
the signed train roster, using the existing copy ledger and a
consistent source assignment for mirror components. Exclude sources
on unresolved or disallowed provenance. Distinguish preliminary
catalogue support and guard-role losses from the later exact
identity/scaffold/Morgan veto on all admitted training choices.

Predict 70k–210k distinct qualifying LOTUS standard keys, at least
50k with a formula supported by the catalogue, and many more
unrepresented structures in the measured corpus than the overlap
between its public and plant-report cases. Predict the guard will
remove more than 5% of the plant records that match a measured
owner. Formula overlap does not imply candidate or cohort overlap.
The census will count per-source unique identities, admissible
source–identity pairs, raw distinct formula groups and role-mask
eligible formula-candidate counts. Counts before the family veto
are an upper bound on model support.

Minimum work is one narrow gzip projection, passes over signed
roster and mirror metadata and indexed catalogue count lookups.
No graph parsing or new model training in this census. Forecast
25–100 CPU-s, at most 1.4 GiB peak anon including input joins, and
up to 1.3 GB physical reads, with zero GPU. Cap at 2 GiB, no swap,
and two Polars threads inside an idle unnamed agents.slice scope.

For model reads, report NP and Enveda series, strict bench-v3 NP C2
and pub C2. Use canonical annotation as COCONUT or LOTUS membership
anywhere on the known aliases of the metric truth, and keep publication
obscurity separate. The historical NP-first versus prior board probe
implies about .78 annotated among C1/C2 under its old transport
assumptions (conditional 90% range .57–1). The later np_head masks
the predicted head and rows_not_pubchem measures absent-PubChem
credit. Neither identifies C2 annotation. Report paired C2 deltas
at annotated fractions .40, .60, .78 and .90, both observed
strata and any break-even fraction. Vary the NP/pub proxy composition
separately and expose unsupported cells. The .119 prior probe anchors
obscurity under its model. Scaling to total RR uses a separate C2
share .55 [.38, .69] and is a scenario only.

Freeze referenced-rival membership at the best non-truth metric
key under a common guarded baseline. Require an independent,
guard-eligible reference before calling the rival referenced.
Report added head promotion, reference-stratified paired RR,
and the within-group contrast between evidence + old and evidence
+ old + ascertainment. The ascertainment feature specification
excludes any library membership, counts, reference availability,
similarity or copy-group information at inference. Acquisition
metadata and mirrors are target construction only.

**Donor census result.** The LOTUS release contains 709,740 records.
The land-plant class and taxon/reference filter admits 533,298 linked
rows and 439,583 unique structure–taxon–reference reports on
94,779 standard keys. Of those, 93,244 keys have an indexed formula
in 15,700 groups. This verifies formula coverage. Exact catalogue
identity support and held-family losses remain to be measured.
Of 8,111 LOTUS keys with a measured-corpus alias witness, 2,607
(32%) map to a CLEAN_SERIES-vetoed owner. This is a lower-bound
census of the broader exclusion and usefully large relative to the
prediction. Most LOTUS keys have no measured owner witness.

On the signed roster-v2 training register, the usable catalogue
MassBank and RIKEN source labels go from 5,455 and 6,913 unique keys
to 4,346 and 5,745 respectively after dropping groups with a
cross-source or cross-identity copy. Enveda-180 changes from
165,201 to 165,196. Use MassBank and RIKEN as separate direct
ascertainment populations and leave the synthetic Enveda distribution
out of their fit. Copy closure here uses the archived mirror rule,
which cannot certify every processed copy. Require identity/family
separation when holding out MassBank or RIKEN for calibration.

Across the three source supports and LOTUS formulas, there are
38,271 groups and 40.82M nonradical catalogue representatives
before the additional training-family veto. Median group width is
279, with p90 2,730 and p99 11,727. The formula widths and sparse
positive counts rule out materialising a list per source report.
Deduplicate formula/candidate features and use equal-probability
sampled choice sets for fitting. Read complete formula buckets for
calibration by source and roster width.

The completed run used 14.16 CPU-s, .91 GiB peak anon, 1.34 GiB
process RSS and 1.11 GB physical reads, with no GPU. An initial
land-plant selector missed LOTUS's Streptophyta convention. The
follow-up projection hit its memory cap. The final code streams the
gzip input with bounded batches, requires a land-plant class within
Streptophyta, and computes the membership mask once before aggregation.
[Builder](scripts/prior2/census.py) ·
[Receipt](data/tmp/prior2_20261121/donors-v1/census.json)

**Positive admission registration.** Map each eligible LOTUS key
and formula to its actual catalogue representative, without inserting
absent keys. Guard both LOTUS and measurement positives using the
signed role mask and the full identity/scaffold and direct Morgan
screen intended for negative controls. Use all bench-v3 evaluation
truths as additional family anchors. Include whole-source reference
drawings and veto measured held keys even outside the catalogue.
Cross-check lookup by verifying type/shape and a per-stage
ledger. Predict 80k–93k LOTUS keys with a catalogue mapping and
a 15–35% veto on matched LOTUS keys. Expect measured source
attrition to be smaller because the roster already guards series.
The minimum is indexed standard-key/formula mapping, packed Morgan
reads for the eligible positives/anchors, and cached scaffold
queries, computing any cache misses only once. Catalogue arrays
and caches dominate physical I/O. Price 90–430 CPU-s, peak anon
.9–2.1 GiB, physical reads ≤5 GB, zero GPU. Use a 3 GiB idle
agents.slice scope with at most four workers and no swap.

**Fit and calibration registration.** Use source-specific conditional
logits on shared Morgan features. Keep this first fit structure-only
to isolate chemical generalisation and to prevent any measurement
availability shortcut. Hold all RIKEN outcomes and publications in a
deterministic 10% reference-ID partition out of the shared fit. Exclude
their physical identities and families from both task heads' positives
and controls. Fit plant occurrence on the remaining LOTUS reports,
giving each publication total weight one, and the measurement head on
independent MassBank keys. Hold the synthetic Enveda source aside.

For each surviving formula, generate a uniformly ordered sequence of
eligible representatives. Keep the first 17 and take the first 16
excluding the case. A set with fewer independent rivals uses all that
remain. Reusing the draw across cases of a formula preserves the
uniform sampled conditional likelihood for each case. The index
applies the same strict guard to every draw and evaluates each
distinct representative once per pass.

For each held source take up to 24 cases from each of the four
predeclared formula-width strata (≤100, 101–500, 501–2,500, >2,500).
Use inverse selection fractions for calibration, full guarded
formula alternatives, and two formula-disjoint calibration folds.
Read conditional log loss vs uniform and source-weighted RR@25.
Publish production temperatures from the whole held donor set only
after the cross-calibrated read. Predict both heads improve uniform
held-source log loss, with the plant head improving at least .20 nat
and MassBank→RIKEN at least .05 nat. The score remains a proxy for
public reporting or source ascertainment. It gives no private
population prevalence.

Admission cost is dominated by cached geometry lookups and the
subset of previously uncached multicyle drawings. Use the positive
admission's actual per-row price to tighten the estimate before
launching. The conservative work bound is about 1M distinct rows
across drawn controls and full held buckets. Minimum is their
packed bits, exact guard searches and absent scaffold-cache rows.
Forecast 240–1,400 CPU-s for the choice build, ≤2.3 GiB anon plus
shared file cache, and at most four workers. Use a 3.5 GiB idle
ceiling with no swap. A fitting pass walks about 16 alternatives
per case and a single sparse feature matrix, with no data
materialisation beyond the requested candidate union. Forecast
30–240 CPU-s and <1.5 GiB anon for both heads, full calibration and
final writes. No GPU work. Reprice after the exact row census.

**Positive admission result.** Of the 93,244 LOTUS standard keys
with indexed formulas, the exact key/formula projection yields
92,350 distinct catalogue representatives. After the outer guard,
58,238 remain (36.9% removed). MassBank retains 2,890 of 4,346
and RIKEN 3,597 of 5,745. Across the union of physical representatives
the first exclusion comes from roles (5,809), skeleton or unresolved
identity (1,871), exact Morgan family or unresolved fingerprint
(10,139), and specific multicycle core (18,090). Alias drawings
inherit the strictest decision for their metric representative.
The guard uses the signed series, WFSR/Tübingen, bench-v3 and
Zenodo embargo witnesses. The additional bench-v3 and Zenodo
anchors are part of the prior's guard recipe.

The exact run took 50.55 CPU-s, .67 GiB peak anon, 2.09 GiB
process RSS and 14.04 GB physical reads. CPU and anonymous memory
were below forecast. Physical reads exceeded the 5 GB forecast. Sparse, synchronous faults across the compressed isomer arrays
dominated elapsed work. Use bounded concurrent preadv of coalesced
packed-fingerprint extents for choice builds and scoring, within the
same agents.slice limits. The fit build's planned physical ceiling
is 28 GB across input verification, packed reads, strings and cache
lookups. Its CPU and anon ceilings remain as registered above.
One failed admission found zero packed fingerprints for held
structures outside the isomer representation. Those held fingerprints
now use the existing shared Morgan cache. Candidate drawings with a
missing guard witness fail closed.

[Admission builder](scripts/prior2/admit.py) ·
[Receipt](data/tmp/prior2_20261121/admitted-v1/admission.json).

The first choice build reached a rejection-only tail. Its last
filter tried to infer a SMILES column from an empty frame and stopped.
That path now returns the already determined vetoes directly. A
minimum draw batch of eight avoids one-at-a-time rescans for the
last available rivals while preserving uniform order.

**Choice-set result and fit price.** The full source holdout and
its family exclusion leave 26,817 trainable LOTUS choice sets
from 54,081 initial fit-side cases and 1,154 MassBank sets from
2,890. A total of 13,144 distinct held donor anchors define this
inner guard across both heads. We tested 289,683 training controls.
The complete held panels cover 399,503 physical representatives
before the outer guard, yielding all 96 requested choice sets
per source. The concurrent reader build used 87.13 CPU-s, .93 GiB
peak anon and 11.83 GB read. Installing explicit niceness in the
scope gave nice 11. Earlier unnamed scopes inherited the agent
shell's negative niceness despite CPUWeight=idle.

The fit has at most 475,507 physical alternatives before
deduplicating the fit matrix (27,971 × 17) and below 399,503
distinct candidates for held reads. The lower bound is two
one-time sparse projections and two sparse products per
objective evaluation for each head. Retain 30–240 CPU-s and
1.5 GiB anon as the priced optimizer and calibration range.
The array projection is also bounded by one extent pass per
candidate union, with 18 GB physical reads covering both phases.
Use 2.5 GiB maximum, nice ≥0, and zero GPU.

**Fit result.** The CPU fit converged in 76 L-BFGS iterations
on 159,815 distinct candidates and 7.38M binary features. The
plant head's complete, held-publication conditional NLL is 5.545
versus 6.040 for uniform (−.495 nat), and MassBank→RIKEN is 6.080
versus 6.281 (−.201 nat). These are formula-fold-out temperature
reads on 96 held cases per source. The numerical thresholds pass.
The final donor scales are .675 and .401. Held source-weighted
RR@25 is .067 and .061. Plant top-choice confidence averages
.068 against .012 expected-tie accuracy, and measurement .039
against .017. Positive conditional log-loss gains do not imply
good top-choice reliability or hidden-panel ranking.

Training and complete held calibration used 17.24 CPU-s, .368
GiB peak anon, .567 GiB process RSS and 1.19 GB physical reads.
The warm array projection and shared sparse fit were cheaper
than forecast. Zero GPU.
[Fit](scripts/prior2/train.py) ·
[Receipt](data/tmp/prior2_20261121/model-v1/fit.json).

**Standalone panel registration.** Read both heads separately
against raw popularity and NP-first. On series dev use the
complete known truth-formula catalogue, both NP precursor-window
denominators, and no confirmation scores. On bench v3 use strict
NP C2 on the matched incumbent-supported eval_v2g truth-formula
slice and pub C2 on the official full truth-formula eval_v2g
slice until a signed matching guarded spectral archive is available.
Compare known-only and all rows, marking any unscored truth.
Keep the official one-canonical-truth definition. Stratify all
arms by annotation and popularity. Report board-share sensitivity
where both annotation cells have support. For NP, freeze its
strongest wrong key under the matched strict inverse in each
scope and count whether each prior prefers it to the truth, by
presence of a usable independent reference. The frozen usable
reference mask is a reference-availability witness, without a
claim of energy or adduct compatibility.

Predict the plant head leads the measurement head on NP-series
and lands .32–.47 standalone, with any gain over NP-first more
likely on the unannotated stratum. Predict both lose to direct
popularity on bench v3 given the source-selection advantage.
Expect a larger all-row penalty for the learned structural heads
than for static metadata. Predict the structural measurement
head prefers the best wrong key at least as often when that
rival has a retained reference, even though no availability
metadata enters that head. This last read measures score association. Harm inside the ranker requires its own paired comparison.

Series minimum is one pass over the known packed rows plus
the signed narrow priors. Price 12–90 CPU-s, <.8 GiB anon and
<4 GB physical reads in a 1.5 GiB scope. Bench-v3 CPU price
60–1,200 CPU-s depending on metric-key and Morgan cache misses,
<2.7 GiB anon, and <35 GB physical reads. Its minimum is a
narrow eval_v2g projection, indexed canonical keys, and two
scores per unique packed or cached sparse candidate. Resolve
uncached drawings using the existing shared caches once.
Both jobs use at most four workers, configured nice ≥0, and
zero GPU.

**Series standalone result.** Single canonical truth, C2 dev,
complete known truth-formula catalogue, guard applied to all fit
inputs. RR@25 uses expected ties. The static arms use the archived
best drawing for each metric identity. The learned arm scores
the registered representative of each identity.

| NP-series scope | n | Popularity | NP-first | Plant | Measurement |
|---|---:|---:|---:|---:|---:|
| All | 1,488 | .397 | .455 | .193 | .127 |
| In precursor window | 1,439 | .393 | .451 | .190 | .126 |
| Annotated | 1,002 | .470 | .592 | .223 | .132 |
| Unannotated | 486 | .246 | .173 | .131 | .117 |
| Obscure annotated | 180 | .187 | .431 | .339 | .231 |
| Obscure unannotated | 325 | .069 | .066 | .141 | .114 |

Obscure means static PubChem popularity <1.5, the first
registered edge. In-window obscure unannotated n=322 scores
.065/.062/.137/.110 in the same order. The plant-vs-measurement
ordering prediction holds and the plant headline misses its
forecast. Both learned heads lose standalone on the pooled and
both annotation-only strata. On obscure unannotated truths
the plant head beats both static scores by .072–.075. This
sensitivity matches the hypothesis that structural shape helps
where direct annotation and popularity give weak signal. It does
not establish a ranker gain or explain whether the plant target
improves on Ertl alone.

Using the NP-series strata as a stress proxy, C2-conditional
plant-minus-NP-first deltas are −.172/−.238/−.297/−.336 at
annotated shares .40/.60/.78/.90. Measurement's corresponding
deltas are −.217/−.298/−.371/−.420. Even the obscure-only
plant comparison breaks even near .45 annotated and becomes
negative by .60. These are fixed-roster standalone scenarios,
without a private-board population or transfer claim. A
wholesale standalone replacement fails this check. The
next integration comparison needs to retain population-context
features and read the interaction on obscure and referenced-rival
queries before choosing whether either score is useful.

Enveda series dev all 1,550 are in window and unannotated.
The scores are .0058/.0057/.0078/.0070. The read used 7.92
CPU-s, .56 GiB peak anon and 1.19 GB physical reads, zero GPU.
[Series reader](scripts/prior2/read_prior.py) ·
[Receipt](data/tmp/prior2_20261121/model-v1/series.json).

The first bench-v3 reader hit its hard 3.5 GiB cap after 33.49
CPU-s while collecting the full pub roster. The replacement
projects verified physical NP rows and parquet statistics-selected
pub ranges in 24-query batches, resolves uncovered metric keys
once across the projection, and retains only per-query scores
after each batch. The 592 pool row groups' qid boundaries make
the projection selective. Expect <1.5 GiB anon, under 600 MiB
temporary parquet output, and unchanged RR endpoints. The
physical ceiling stays at 35 GB. Use the same idle slice,
niceness and worker cap, with zero GPU.

The calibration family veto defines each held donor family from
its registered catalogue representative. It checks all physical
aliases of fit-side representatives against that held family.
It does not establish additional near-relative closure around
every alternative held drawing. The outer panel exclusion uses
the signed held spectra/library/source witnesses plus the
canonical series and bench-v3 owners.

The narrowed projection revealed 773 of 779 pub C2 queries
with retained truth-formula rows, with three of the 773 having
zero labelled truth rows. Stop the old reader before it drops or
rejects those nine bags. Reuse its prepared 8.43M physical rows
and the shared key fill. The stopped phase used 721 CPU-s, chiefly
about 49k missing metric keys. The resumed run includes all 779
queries and counts absent or unscored truth as zero. For NP add
the canonical maximum-CID drawing read, using signed physical
ordinal for ties, after the as-issued scoring. Pool each score
over a reference rival's aliases independently before comparing
the frozen best wrong key to the truth. Report finite pair counts.
Retain physical-ordinal score sidecars for the eventual W1 ablation.

The remainder has the same candidate prediction and adds one
static CID projection for NP and the small truth-context lookup.
Price 150–480 CPU-s depending on Morgan count, <1.5 GiB anon,
and <25 GB physical reads. Its minimum is one packed or existing
CSR pass over each candidate slice, plus actual cache misses.
Keep the 3 GiB cap, nice 11 and zero GPU.

Stop the first resumed scoring path after 45.13 CPU-s because
per-query-batch sparse fingerprint lookups had already charged
16.63 GB by the third NP batch. The corpus itself had not grown.
The repeated lookups walked much of the same compressed records.
Keep the 24-query metric batches and resolve the fingerprint
union once. Use a bounded DuckDB literal-index projection, then
read distinct existing sparse rows in cache order and catalogue
fingerprints in packed row order. Attach numeric scores by
ordinal. Price 70–260 CPU-s plus actual uncached Morgan rows,
peak anon below 1.8 GiB, and <22 GB physical reads. This replaces
the pending reader. Candidate lists, protocol and weights stay fixed.

**Bench-v3 standalone result.** Strict HELD_EXCLUDE for the
learned heads. Truth formula supplied, as-issued expected ties
at the canonical metric key unless a row says canonical drawing.
The 113 NP bags use bench's incumbent-supported rows. Pub uses
the complete truth-formula slice and retains all 779 bags in
the denominator. Six pub bags have no rows and three additional
bags have rows without a truth. Every admitted truth had both
learned scores.

| Bench-v3 C2 scope | n | Popularity | NP-first | Plant | Measurement |
|---|---:|---:|---:|---:|---:|
| NP known | 113 | .836 | .848 | .112 | .085 |
| NP all | 113 | .836 | .848 | .028 | .028 |
| NP known, canonical drawing | 113 | .802 | .814 | .083 | .061 |
| NP all, canonical drawing | 113 | .802 | .814 | .014 | .020 |
| Pub known | 779 | .383 | .492 | .102 | .086 |
| Pub all | 779 | .383 | .492 | .005 | .013 |

All 113 NP truth identities are annotated and none falls below
the preregistered 1.5 popularity edge. On pub, 772 are annotated
and seven have unresolved annotation context, with no supported
unannotated cell. The 140 obscure annotated pub bags read
.068/.334/.125/.082 on known keys and .068/.334/.007/.005
on all rows in table order. The plant signal there beats
popularity on known keys. Membership retains a much larger
advantage, and general chemistry similarity is badly diluted
on the expanded roster. No annotation-share weighting is
identified from either bench-v3 source. The NP-series mixture
above is a sensitivity comparison and no public-board MRR
is inferred.

NP's 67 bags with multiple labelled drawings each have just
one metric truth. Its canonical drawing is chosen by maximum
PubChem CID count and minimum physical ordinal without reading
scores. The canonical comparison reduces each prior's RR but
preserves the main ordering on known keys. Pub likewise has
no multiple-metric-truth bag, with 144 multi-drawing cases.

**Referenced-rival check.** Select the strongest distinct wrong
metric key with the strict NP inverse and pool each head
independently across that key's eligible drawings. On known
rows the strongest wrong key has a usable reference on 9/113
bags. The public-measurement head prefers the wrong key on 2/9
of those versus 31/104 elsewhere. The plant figures are 4/9
and 27/104. All-row sample support is just two referenced
cases (measurement and plant 1/2 each). Canonical known has
six referenced cases. The registered direction for the
measurement head misses on known rows. Counts are too small
to establish protection or harm, and this diagnostic does not
measure interaction inside a refitted ranker. Pub had no
matching guarded inverse release.

**Cost and handoff.** The completed global projection handled
8,425,796 physical candidates, 1,768,869 distinct catalogue
representatives and 5,434,041 distinct sparse Morgan structures.
Every requested Morgan fingerprint was already cached. It
used 68.59 CPU-s, 2.32 GiB peak anon versus the 1.8 GiB price,
7.84 GB reads and 2.18 GB writes, zero GPU. The global
literal join and sparse score projection use temporary disk
working sets and avoid the earlier repeated reads. The signed
139 MB per-ordinal sidecars preserve both utilities for later
four-arm W1 fusion. That comparison still needs an
independent guarded W1 donor fit and a matching pub C2
spectral score release. The existing bench donor freeze
contains bench-v3 evaluation truths. It needs disjoint or
explicitly family-cross-fitted donor use before it can train
these comparisons.

[Bench-v3 reader](scripts/prior2/legacy_read.py) ·
[Receipt and score hashes](data/tmp/prior2_20261121/model-v1/legacy.json).

All 38 published score partitions passed byte-level signature
and row-count checks. The global projection gave identical
ordinal utilities on the NP partitions completed by the
earlier restarted reader. The bench base spectral release is now
published as an overlapping donor archive. It covers 61 NP and
635 pub C2 donor bags and still falls short of an independent
all-query C2 evaluation release.

