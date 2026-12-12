# Candidate scorer development bench

The ready-to-use pack is `data/bench/v3`. It compares candidate scorers on
the historical rosters with paired query bootstrap. The MassBank and
Enveda slices in `data/bench/fresh/v1` are secondary reads. The primary
development reads use a full-peak Enveda timsTOF panel and a separate
natural-product-like panel. Both memberships are frozen.
The proposed [scaffold-fold evidence plan](bench-crossfit.md) prices
reusable out-of-fold training inputs for all four scorer families.

## Read a scorer

Run from the checkout with its `src` on `PYTHONPATH`.

    python -m casmi.bench /absolute/data/bench/v3 my_scorer:score --out /absolute/report

`score(bag)` returns one score per supplied candidate. Use NaN for an
unscored row. `bag.candidates` holds physical-row pointers, competition
keys, formula and incumbent values. `bag.scans` holds ordered acquisition
metadata. `bag.peaks` gives the corresponding release m/z and intensity
lists at float64 precision, with the original order and every peak. The
training and development data use the same reader.

Keeping the raw peaks lets a new scorer learn from them under its own
input and training design. For the existing c2 scorer, the matched
full-peak graft changed native judge RR by +.001 and C2 RR by −.00016.
The earlier 512-update listwise c2 continuation tested one training
recipe with training lists that allowed a structure-only solution. The
comparison with the release also changed the peak quota
from 118 to 64, which accounts for most of the observed regression.
[Matched peak graft](../data/tmp/physics_20261119/c2_peak_graft/input_raw/placement/per_query.parquet) ·
[Listwise quota and precision control](history/c2rank-discriminative-2026-11-20/quota_precision.json)

`--checkpoint PATH` calls a loader with `(path, bench)` to construct the
scorer. `--batch` uses a scorer taking `(bench, roster)` that returns one
score per full packed row. This supports reading `bench.graphs()` once and
batching across bags. The benchmark's analytic ridge example measures the
whole loop, including fitting. Queue it with mlq and use the default CUDA
allocator settings.

    python -m casmi.bench.example /absolute/data/bench/v3 --out /absolute/report

The default `predicted` roster projects all compared methods onto W1's
top inferred formula. `--roster all` retains all hypotheses and reproduces
the exact archived .510 issue order. `--roster truth` supplies the known
formula for a conditional diagnostic. Use its scores separately from
formula inference. Run `python -m casmi.bench.read_cache PACK` once after a
fresh pack build to enable the cached key grouping and graph dimensions.

Bench-v3 reports by pool and class, with an additional truth NP-membership
breakdown in each cell. The `np_member` flag means at least one standard
IK14 recorded for the measured truth owner has COCONUT or LOTUS provenance.
The flag is fixed independently of candidate retrieval and model scores.
The canonical reader keeps each query's flag in its output and records the
sidecar digest in the result. Custom v3 readers can attach the same flag
with `casmi.bench.membership.read(data, queries)` on exact `qid`, `mol_id`
and `truth_key`. For a new data installation, publish the sidecar once
with `python -m casmi.bench.membership DATA`.
[Membership binding](../data/bench/v3/np-membership-v1/binding.json)

For same-roster .510 comparisons, pin the archived issued order in
`release_order.parquet`. The builder verifies its frozen SHA-256 and
records it in the pack binding. Readers require that binding, and both
formula modes project the same order. Pipefast reported that two legacy
.510 reruns changed the issued lists for 3 of 40 queries. Exact ties were sensitive to GPU reduction
order, and inverse means moved by about 1e−5. A canonical tie-break release
can be evaluated against this archive as a separate comparison.
[Archived issue order](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/release_order.parquet) ·
[Pack binding](../data/bench/v3/binding.json)

The five comparators use guided W1 stage one, W1 stage two, conditional
c2 q, same-formula W1+2q, and the archived final order. W1 stage one is a
123-feature LightGBM LambdaRank model using inverse-model scores, catalogue
popularity and membership, NP-likeness, library and analogue similarity,
and formula statistics. Stage two uses 141 features, including 18
forward-model features. The bench projects each archived score onto the
active roster. q is the native teacher-forced sum. `score_sid` points to
its drawing and `sid` to the issued drawing. Some scoring drawings
had a different competition identity. `drawing_id` joins its existing c2 and
F0 side tables. `pool_row` joins the physical W1 pool or rank table.
An absent row pointer is −1. Known unissuable rows remain in the pack and
are excluded from scorer comparisons. The evaluator uses expected
`casmi.metric.grouped_rr` at rank 25. Empty lists, missing truths and
unscored truths get zero. The bootstrap preserves source/class counts and
uses the same query draws for the scorer and every incumbent.

## What the current roster measures

Development packs 2,750 archived bags, their W1 top-500 rows and actual
admitted c2 write rows. It supports replacement and fusion from the
shortlist onward. Testing the cut or replacing stage one needs the wider
roster. In the archived H1 loss decomposition, nine truths fell outside
the top 500 and went unrecovered, accounting for .058 RR of the loss from
perfect ranking. The corresponding historical C2 term was .004.
The full pre-stage-one C2 W1-formula pool has 12.1M rows. A representative
1/64 literal-spelling cache audit estimated 8.29M missing metric keys and
5.66M missing graphs. The measured eight-worker path now prices the
missing-key service at about 15 CPU-hours. See [Full-roster key pricing](#full-roster-key-pricing).

TRAIN has 8,345 bags drawn from the signed C2 source, identity, mirror and
formula exclusions, plus the prospective and outer panel formula and key
embargoes. Its registered catalogue issuer takes up to 96 candidates
per supplied formula from the signed denovo prior, ranking on public
catalogue membership and deterministic identity order. Recall is part of
that retrieval rule. A labelled truth enters the list only if nominated.
Its known-formula retrieval is a training control with a different list
distribution from the development archive. The train pack has no W1
or c2 predictions on these exact candidate lists. Use `Bench.training_mask("fit")`
to select the fit role. For a source-disjoint prospective variant, pass
`excluded_libs=("massbank",)` for MassBank or `("enveda-180",)` for Enveda.
The mask drops the whole bag whenever an ordered acquisition comes from
the named source. The two masks retain 6,548 and 3,691 fit bags.
Unregistered re-deposits remain outside the signed identity and scan exclusions.

To rebuild, run `scripts.bench.panel` with `--out DATA/bench/fresh/v1` and
`casmi.bench.build` with `--out DATA/bench/v3`, both with `--data DATA`.
Pass both prospective Parquets as separate `--embargo` arguments to the
pack builder. Then build the read cache.

## Transfer decision

H1 is a retired CASMI 2022 archive. Its stage-one/stage-two/W1+2q/final
physical-order RR was .368/.385/.386/.370. Archived historical C2 was
.733/.788/.813/.811. These are observed differences across collections.
Development decisions use both clean arms and show their acquisition
and chemistry results separately. The board decomposition estimates
catalogue-present RR at .56 [.48, .63] with tied deficits or
.62 [.48, .81] with separate deficits. The public/NP split remains
unidentified. Follow the population posterior recorded in the shared
brief at 6f944a8.
[Archived transfer analysis](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/RESULT.md) ·
[Leaderboard decomposition](macro-2026-11-20.md)

The clean standalone inverse reaches
.50795 RR@25 on all 1,488 NP development bags and .51116 on the
1,439 inside the nominal precursor window. Both inverse scores
condition on the truth formula. The board-proxy interpretation of the
mixed series score was retracted after the matched NP comparison.
[Clean present-truth read](../data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/present-truth-dev-window.json)

On the 113 bench-v3 NP C2 bags in omni-full's strict scope, the same
refit checkpoint scores .2592 joint-mean MRR@25 within catalogue
keys of the truth formula and .0890 when the roster also includes
generated keys. The incumbent scores .3239 and .1517. The paired
refit-minus-incumbent intervals are [-.1123, -.0205] and
[-.1032, -.0272]. The refit's .508 on NP-series differs in both
the query population and the catalogue. Preserve the matched
population when comparing the inverse models.
[Matched NP scores](../data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np/result.json)

The matched bench catalogue contains all 269,145 exact IsomerStore
representatives for its 113 query/formula pairs. Using the same
one-representative rule as NP-series gives .21382 on bench. NP-series
still reads .50795 with expected ties. The as-issued best-drawing
rule benefits bench, where 67 of 113 truths have several catalogue
drawings of the same metric identity.

The known-formula catalogue medians are 767 identities on bench and
205 on NP-series. Coarsened width reweighting changes series MRR to
.47393. Jointly matching width, truth COCONUT/LOTUS membership and
formula presence among fitted positives gives .31847 at source
Kish ESS 557 and all 113 bench bags covered. Matching near-rival
counts as well covers 102 bags and gives .27289 versus .20646 on
those bench bags. Within each width bin, bench truths have a
closer median nearest rival than series truths with an NP flag.
These are descriptive transports to bench demographics. All 113 bench bags come from
`enveda-np-examples`. The 225 timsTOF series bags come from
`enveda-180`, and one has an NP database flag. There is no source
overlap and almost no joint instrument/membership support.
On 76 historical NP truths with adduct- and count-matched QTOF
alternatives, swapping acquisition bundles raises one-representative
MRR from .21816 to .33348, paired delta .11532 [.04487, .18568].
This comparison holds the molecules and roster fixed and combines
collection, spectra, and model domain conditioning.

Use strict bench-v3 NP C2 alongside NP-series. Report the common
one-representative catalogue read, the best-drawing issued metric,
and a separate W1 roster read with generated rivals and reach.
Use series weights only for explicitly supported bench covariates.
For a closely matched new panel, retain multiple measured congeners
and repeated formulas within the held evaluation families and keep
whole families out of training. The current one-formula, one-scaffold
selection is unsuitable for calibrating joint retrieval across natural
series. Neither panel establishes the private test mixture.
[NP gap decomposition](../data/tmp/np_gap_20261121/decomposition.json)


### NP-series public-probe sensitivity

For development on the 1,488 NP-series bags, report the native
catalogue MRR alongside the frozen `public_untied` and
`stress_prior_119` weights. Use the original panel ID for the weights
join and report both all-bag and in-window reads. The first weight
matches annotation, obscurity and catalogue width on covered
historical eval cells after a global fit to the public probes.
The stress weight holds annotation and width fixed while forcing
NP-series popularity to .119. The respective guarded inverse
reference reads are .364 and .377, with .508 unweighted.

The joint projection covers 61% of the selected historical target
mass and gives timsTOF only 1.5% of its weight. PubChem-absent and
timsTOF NP-member bags are rare in NP-series. Use strict historical
NP C2 and acquisition strata alongside the weighted series results.
The global probes constrain a set of mixture scenarios and supply
no inverse-only anchor. [Frozen weights and scoring contract](../data/bench/series-guard/board-sensitivity-v1/README.md)

### Measured support by factor

| Historical C2 pool | Queries | Scans, dominant instrument | Released peaks per scan, median [IQR] | Nearest measured writer-train similarity, median | Truth-formula rows, full pool / shortlist median | Edited share of truth-formula shortlist |
|---|---:|---|---|---:|---:|---:|
| np | 113 | 281, timsTOF | 127 [47–333] | .781 | 6,713 / 478 | 86% |
| pub | 779 | 1,763, Orbitrap and QTOF | 31 [11–79] | .729 | 5,694 / 452 | 85% |
| e180 | 536 | 1,519, timsTOF | 223 [90–436] | .643 | 4,370 / 303 | 59% |

Widths count physical rows before metric-key collapse. Edited includes
both generated and guided rows. The nearest neighbour is exact Morgan
r2/2048 Tanimoto from the archived truth to the measured writer-train
set. Library-coverage medians for the same pools were .797/.741/.645.
[Metadata replay and quantiles](../data/tmp/bench_20261120/shift_support.json)

- **Acquisition.** The visible competition rehearsal has 1,213 timsTOF
  scans on 400 bags, a median of three scans per bag and 230 released
  peaks per scan [IQR 101–443]. 959 scans are `[M+H]+` and the
  recorded energies are 20/40/60 eV. Every rehearsal scan has an exact
  Enveda-180 training match. The Enveda confirmation release
  has a median of 18 peaks. The archived H1 receipt records 1,997
  Orbitrap QE-HF scans and 75,488 cleaned peaks across 154 bags,
  NCE 35/45/65, and no absolute eV in the serving input.
  [Acquisition receipts](../data/tmp/bench_20261120/shift_support.json) ·
  [Rehearsal identity audit](../data/tmp/hidden_20261120/RESULT.md) ·
  [Archived H1 inputs](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/input.json)
- **Selection and prior.** H1 draws independently sourced AnalytiCon
  and eMolecules standards. Historical public truth selection requires
  COCONUT/LOTUS membership. Historical e180 uses same-source synthetic
  chemistry and has a weak popularity read. The cutoff-pair result
  below isolates a specific annotation interaction.
- **Novelty.** The historical median train similarities differ by
  pool. The respective shares at or below .5 are 7.1%, 12.6% and 4.5%.
  Distance to measured training and direct key, copy and formula
  exposure describe different properties. The archived H1 material
  lacks a comparable nearest-training profile.
  [Historical novelty definitions](../src/casmi/models/aligned/novelty.py)
- **Roster.** Historical e180 has fewer same-formula candidates in
  the shortlist than np/pub and a lower edited share. The H1 native
  receipt has 2.30M candidate rows before guided edits. Its archived
  106/108 same-formula count applies to wrong stage-two winners. A
  matched per-query H1 roster-size distribution is unavailable.
  [H1 native preparation](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/NATIVE.md) ·
  [H1 endpoint attribution](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/RESULT.md)

Together these measurements show where the panels differ. They leave
open how much of the RR gap each factor causes. For a new panel record
each dimension before model selection. Standardize acquisition and
roster slices where there is overlapping support, and keep the
within-support comparison alongside the all-query result.

Where a standard has independent acquisitions across sites, hold
its candidate rows and formula fixed while comparing readers. For
selection, report the catalogue- and structure-only controls by
standards source, NP membership and annotation availability. For
novelty, record nearest measured-training and nearest retained
reference similarity separately after the embargo and masks. For
roster comparisons, report widths and origin shares at the retrieval
and shortlist boundaries, before and after metric-key collapse.
With truth and rows fixed, mixture differences need no change to the
ranker or issuer to evaluate.

### Historical scoring evidence

The standalone archived reads reordered only the truth's formula
group on W1's shortlist, assigning each group's W1 score positions to
the new order. Other formulas kept their W1 positions.

| Historical C2 pool | W1 | c2 q | F readout | Inverse |
|---|---:|---:|---:|---:|
| np | .822 | .663 | .284 | .154 |
| pub | .746 | .512 | .322 | .252 |
| e180 | .840 | .734 | .745 | .495 |

The e180 cohort combines nearer acquisition support, fewer
same-formula alternatives and same-lab chemistry. Those differences
matter when interpreting the substantially stronger forward read.
[Archived standalone protocol and scores](../data/tmp/c2rank_20261119/NOTES.md)

The historical public pool selects COCONUT/LOTUS members, and 249 of
250 NP-example truths are COCONUT members. That selection makes catalogue
and NP features informative about the answer. In the archived stage-two
cutoff displacement pairs (17 historical, eight H1), the stage-one
candidate and seed NP-likeness contribution to the rival-minus-truth
margin averaged −.97 within-list score SD historically and +.24 on H1.
Direct NP-likeness was present on 16 of the 17 historical truths and zero
of the eight H1 truths. The contribution of this shortcut to the full
stage-one gap remains open alongside collection, acquisition and other
chemistry differences.
[Cutoff-pair attribution](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/stage1_evidence/RESULT.md)

The historical split withholds C2/C3 query molecules from measured
supervision. The October v3_frag checkpoint predates embedded
split-file hashes. The signed forward-v2 sampler replay
shows zero trained exact target keys or exact query views, one query
with a registered trained-copy link and four with a sparse possible
trained link. The c2 wpack2 archive has zero measured-eligible C2 target
keys. The writer prior and synthetic eligible sets cover 1,423 and 1,366
respectively. Eligibility does not attest actual draws. W1's historical
stage-one and stage-two boosters are routed out of fold and H1 uses the
released ensembles. The spectral checks and the writer's structure-only
and synthetic eligibility apply to different training inputs.

The prior-only C2 stratum reached 35/57 catalogue truths in the archived
retrieval flag and scored .513/.515/.492/.585. Its paired minimum
detectable effects for the two stage increments were .097 and .069 at
80% power. The nearest measured writer-train neighbor ≤.5 stratum has
130 queries, stage one .626 and release .703. The five keys outside both
c2 eligibility sets supply little power. None of the tested historical
strata matches the H1 profile at useful precision. Stage two preserved
23/41 correct stage-one leaders on H1 and 813/885 historically. The
historical preservation rate stayed much higher after adjustment for
starting rank or score margin, weakening the case for selecting a
historical subset by rank alone.

The secondary prospective split keeps separate acquisition populations.

| Population | Identities | Formulas | Scans | Scope |
|---|---:|---:|---:|---|
| MassBank 2026.03 additions | 75 | 73 | 1,075 | Orbitrap, intact adducts. Mostly high-mass peptides and phosphates. Local release lacks reference-confidence annotations. |
| Enveda-180 additions | 102 | 97 | 330 | timsTOF, all retained inputs are loss adducts after the formula embargo. |

Both sets have exact catalogue identity witnesses and are disjoint from
the historical, H1 and Enveda confirmation exclusions recorded by their
builder. At n=75, paired SD .08–.12 implies about .026–.039 MDE at 80%
power before chemical clustering. Temporal and cross-source transfer
remain unverified at the desired .02–.03 resolution.

`scripts.bench.prepare` writes the blind W1-compatible inputs and
`Exclusions` file for the declared reference store. Its evaluator-only
answer table separates identity from the scorer's molecule/scan IDs.
Before inference, pair the converted input with the exact runtime
reference snapshot and pass its exclusions to retrieval, analogy and
seed selection. Use the frozen ranker, forward and writer settings.
On each new prospective panel, publish the exact incumbent candidate
roster and ordered issue with a content hash before using it in paired
scorer reads. Read truth coverage, the stage profile and paired head
transitions by source.
Use catalogue membership and direct NP annotation availability to assess
whether a gain survives changes in those shortcuts.

[Archived stage attribution](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/RESULT.md) ·
[Exposure audit](../data/tmp/bench_20261120/audit.json) ·
[Prospective manifest](../data/bench/fresh/v1/manifest.json) ·
[Pack binding](../data/bench/v3/binding.json)

## Primary development proposal

### Enveda acquisition arm

Use timsTOF MS/MS from known standards, with intact protonated bags and
native eV annotations. Preserve all released peaks and distinguish
stepped energies from single-energy scans. Report support for the
visible rehearsal's adduct, energy and peak-count distributions, including
coverage of natural-product and other standards. Qualify the reference
standards by tracing the stock identifier or vial through acquisition
and precursor/retention-time mapping to the deposited scans. The
qualification depends on provenance, measured support and training
exclusions, independently of scorer results.

The frozen Enveda series arm has 2,000 catalogue-present targets on
distinct exact scaffolds and formulas, with 8,434 acquisitions.
79.002% are protonated and the median is 238 release peaks. All
acquisitions have native 20/40/60 eV annotations. Sixteen truths have
RDKit NP score above zero. The panel matches much of the visible
rehearsal's acquisition support and measures predominantly synthetic
chemistry.
The `input-v1/blind.parquet` file preserves all 2,869,550 release peaks.
The serving-compatible `input-v1/input` uses the customary cleaning
and cap. Use the corresponding input fingerprint when comparing
spectrum encoders. [Frozen membership](../data/bench/enveda-series/v1/manifest.json) ·
[Input and sparse-copy receipt](../data/bench/enveda-series/input-v1/manifest.json)

The 102-key Enveda additions serve as a fresh chemistry confirmation
on loss adducts. The 110-key external Enveda release has median 18
peaks and remains a secondary confirmation. Both remain disjoint
from these development queries.

### Natural-product chemistry arm

The chemistry arm holds 2,000 distinct scaffold and formula groups
whose truths have positive structure-derived RDKit NP score. The
independent-of-membership selection yields 616 truths without an NP
catalogue flag. There are 258 timsTOF and 1,742 QTOF bags with 15,439
acquisitions and median 27 release peaks. Its chemistry supplies a
separate test of ranking. Only the timsTOF subset supplies an
acquisition-matched chemistry read. [Frozen membership](../data/bench/np-series/v1/manifest.json) ·
[Input and sparse-copy receipt](../data/bench/np-series/input-v1/manifest.json)

The standalone priors below order the complete IsomerStore windows of
each known truth formula, using expected ties and one row per metric
identity. Candidate inclusion is independent of COCONUT and LOTUS.
Membership priority puts those members first, then uses PubChem
popularity within each tier.

| Fixed-roster panel | Metric identities, total / median bag | PubChem popularity RR@25 | NP membership alone | NP first, then popularity |
|---|---:|---:|---:|---:|
| Full-peak Enveda | 5,355,519 / 1,410 | .00571 | .00892 | .00516 |
| Natural-product chemistry | 2,248,402 / 167 | .41555 | .28311 | .47524 |

The differences reflect truth selection, annotation availability and
much smaller formula windows in the chemistry arm. Keep stratum
results and score the same full formula windows across variants.
Within the chemistry arm, NP-first RR is .603 on the 1,384
annotated truths and .188 on the 616 unannotated truths. The two
strata have median roster widths 114 and 526. This distinction
captures differences in candidate difficulty and annotation support
together.
These reads condition on the correct formula. The fresh W1-issued
rosters and learned comparator scores are pending.
[Enveda prior receipt](../data/bench/enveda-series/prior-v1/report.json) ·
[Chemistry prior receipt](../data/bench/np-series/prior-v1/report.json)

### Independent timsTOF prospects

| timsTOF source | Outcome-blind evidence | Role |
|---|---|---|
| Enveda-180, competition training release | 97,041 eligible intact catalogue keys across 19,454 formulas and 452,153 scans before requiring native eV or closing copy groups. A 1,000-formula count estimates a 129,229-scan c2 embargo, 6.9% of the nominal measured fit. | Local chemistry-held-out iteration once energy, roster and copy guards close. |
| MetaSci / MassIVE MSV000101494 | CC0 timsTOF Pro 2 ring-trial deposit. Sampled annotations and export headers support a provisional 391 formulas at median 75 peaks. The 163 MGF files lack per-spectrum CE fields and independent stock-to-scan assignments remain unverified. | Independent method stress once label provenance closes. |
| MassBank mFam MC11/MC16 | 69 distinct-key ceiling after existing key and formula exclusions, across native 50 eV and stepped 20/50 eV. | Small independent acquisition check. |
| GNPS ReFRAME merged library | Authentic pooled drugs, with assignment using MetFrag and predicted CCS. Merged spectra omit the pool-to-scan lineage needed to validate labels independently. | Source hypothesis for an audit of original stock and acquisition records. |

[MetaSci deposit](https://doi.org/10.25345/C5C53FF5D) ·
[MassBank reference-standard example](https://massbank.eu/MassBank/RecordDisplay?id=MSBNK-mFam-MC11_000117&raw=) ·
[ReFRAME methods abstract](https://static1.squarespace.com/static/63f3da1f3741ab68b0aa0ae5/t/698dedfda2556136a48b2b4c/1770909181493/MANA_2025_Abstracts-Clean.pdf)

### Independent cross-domain arm

Use whole WFSR and Tübingen collections to test robustness across
compound selection, acquisition and training exposure. WFSR supplies
authenticated food-safety standards, including drugs, pesticides and
toxins. Tübingen supplies independently acquired characterized natural
products. Both use Orbitrap instruments. NIH ACONN can provide a QTOF
stratum. For a lab-held-out claim, treat ACONN's original and Round 2
acquisitions as one training exclusion. [WFSR acquisition and identities](https://edepot.wur.nl/702991) ·
[Tübingen acquisition](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000092049) ·
[NIH library provenance](https://ccms-ucsd.github.io/GNPSDocumentation/gnpslibraries/)

| Whole-collection combination | Eligible catalogue keys after registered cross-label checks | Formula groups before that check | c2 measured scans vetoed by key or formula | Bench TRAIN bags vetoed |
|---|---:|---:|---:|---:|
| WFSR + Tübingen | 1,170 | 1,064 | 141,510 | 277 |
| WFSR + Tübingen + Ohio State PhenolicsDB | 1,210 | 1,091 | 158,556 | 287 |
| WFSR + ACONN Round 1 | 1,960 | 1,515 | 211,793 | 467 |
| WFSR + ACONN Round 1 and original Round 2 | 4,880 | 3,140 | 377,744 | 789 |

The census projects existing eligible catalogue records with test adducts,
high resolution, at least four released peaks and outer panel exclusions.
For WFSR + Tübingen, a whole-source key/formula veto removes 148,368 of
1,914,486 nominal W1 spectra and 141,510 of 1,863,357 c2 training spectra.
All 1,174 candidate eval keys before the cross-label check have a recorded
copy edge to the serving library. Removing 12 conflicting scans costs
four Tübingen keys. The 1,170 count remains an eligibility ceiling.
WFSR's source already merges and thresholds peaks. Preserve all
released peaks and the original NCE units. [Census replay](../data/tmp/bench_20261120/primary_collection_census.py) ·
[Counts and resource receipt](../data/tmp/bench_20261120/primary_collection_census.tsv)

The WFSR supplement links all 6,993 released accessions to 1,001
stocks by name and trimmed drawing. The 980 Tübingen accessions name
unique `(file, scan)` pairs across the published 17 positive and 17
negative native files. Tübingen still needs an independent stock-to-pool
ledger and a raw-scan audit. The source inventory has 1,289 metric keys
and 1,161 formula strings including the resolved alias. Formula strings
support identity resolution. One iron-containing key has no supported
formula and remains in the key and copy veto.
[Source receipt](../data/tmp/bench_20261120/wfsr_tuebingen_audit/source-manifest.json) ·
[WFSR stock workbook](https://acs.figshare.com/articles/journal_contribution/30329361) ·
[Tübingen positive deposit](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000092049) ·
[Tübingen negative deposit](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000092050)

Exact, sparse and processed checks on all 7,973 uploaded spectra mark
8,989 physical serving rows, including 34 registered copy siblings.
Processed cross-key matches flag potential duplicate acquisitions and
still need label adjudication. W1 forward EMA5180 has 102,326 source
matches among actual fit draws and 2,689 among selection scans. The
old inverse, writer and KIN2/Omni lineages have fit or teacher exposure.
The inputs staged for the two existing development arms still admit
about 130,000 overlapping fit scans each for inverse and F if every
same-formula owner is counted. The clean refits instead apply exact
source keys, direct measured Morgan radius 2, 2,048-bit neighbours
at Tanimoto ≥ .70, and explicit physical copies in every model role.
[Copy audit](../data/tmp/bench_20261120/wfsr_tuebingen_audit/copy-manifest.json) ·
[Checkpoint exposure](../data/tmp/bench_20261120/wfsr_tuebingen_audit/exposure-manifest.json)

Use both collections for the paired read and report each lab separately.
At 1,064 independent formula groups, paired SD .25–.30 gives an ideal
80%-power MDE of .021–.026. Report effective precision after grouping
by chemical family. The two labs leave instrument-family and cross-lab
transport uncertainty. Tübingen alone is too small for the same
precision at those variances.

### Paired scoring and promotion

Use the joint training guard for both arms. Apply its key,
neighbourhood, specific-scaffold and reference-scan exclusions to
positive training, auxiliary or synthetic supervision and checkpoint
selection. Roster v2 defaults to `TRAIN_EXCLUDE` for catalogue
negatives, so held structures remain eligible as structure-only
negatives except under the explicit embargo. This measures the
competition regime where hidden truth identities are unknown during
training. The staged inverse and rebuilt W1 ranker use the strict
identity/family negative exclusion. Compare against those incumbents
with `HELD_EXCLUDE` on discriminative learners or report paired
results separately for each regime. State the policy for every result.
The active guard in
`data/bench/series-guard/v2` covers all truths and measured corpus
keys at Morgan radius 2, 2,048-bit Tanimoto ≥.70 to any truth.
It also covers measured members of specific held scaffolds with at
least two cycles and at most 50 members when they add keys. The
per-panel formula lists record construction and collateral checks.
The active training veto uses key/scaffold and scan membership.
Audit direct copies
and proven copy groups down to one peak, including cross-label and
processed re-deposits. Score new models on their common full
truth-formula catalogue windows. Use a separately bound W1 replay
to assess actual retrieval and stage behavior. Mask held reference
rows before analogue selection and recompute library-match features.
The masked frozen incumbent measures legacy deployment behavior.
The forward-v2 sampler replay places all 2,000 Enveda arm keys and
their 8,438 eligible Enveda-180 corpus scans in optimizer batches.
Use a guard-clean fit as the incumbent for model selection.

The guarded inverse release scores all truth-formula drawing
representatives on both arms. Its shared top64 is keyed by
`(qid,isomer_row)` in roster v2 and by `(pop,input_qid,isomer_row)`
when joining a native input query. Use it for hard-rival sampling
and standalone inverse ranking on known formulas. Guard-clean
stage ranking and the candidate origins it actually reaches are
separate qualification reads. [Shared inverse release](../data/roster/v2/scores/guarded-w1-inverse-ema-v1/manifest.json)

The full active guard adds the two processed-copy overlays and
the supplemental comparison against unindexed measured and
library-tail structures. Its exact writer-pack fit veto is
173,278 of 1,863,357 scans (9.30%). The v2 base covers 13,234
measured keys. Specific scaffolds add 5,430 beyond exact truths
and Morgan neighbours, and the supplemental read adds 51 identities.
Use `spectrum_row` for the writer pack's physical spectrum IDs.
The audit maps those rows back to release IDs and verifies their
owners before counting training exposures.

The formula-overlap stratum uses the 1,690,079 writer fit scans
that survive this veto. It marks 1,427 of 1,550 Enveda development
formulas and 754 of 1,488 NP development formulas as shared.
The catalogue reader emits the stratum alongside its existing
paired intervals. Use the measured fit population of a different
checkpoint when interpreting its formula exposure.

| Development scope | Shared / absent formulas | Candidate identities, shared / absent median | Clean inverse RR@25, shared / absent | NP-first prior RR@25, shared / absent |
|---|---:|---:|---:|---:|
| Enveda | 1,427 / 123 | 1,649 / 165 | .8311 / .9152 | .00149 / .05443 |
| NP, all | 754 / 734 | 992.5 / 39 | .4605 / .5567 | .28713 / .62760 |
| NP, inside the precursor window | 733 / 706 | 1,012 / 38.5 | .4675 / .5565 | .28329 / .62517 |

These known-formula reads compare different sets of bags. Formula
overlap covaries with catalogue width, so the raw RR differences
alone cannot identify a training-overlap effect.
[Formula ledger](../data/bench/series-guard/formula-overlap-v1/manifest.json) ·
[Existing-score strata](../data/bench/series-guard/formula-overlap-v1/existing-scores.json)

The median nearest-other measured similarity drops from .636 to
.597 on Enveda and .646 to .542 on the chemistry arm. The largest
retained similarities are .6984 and .6991. The preceding complete
scaffold veto removed 301,887 fit scans, 66,294 of them in the
benzene-core family. [Base guard](../data/bench/series-guard/v2/manifest.json) ·
[Supplement, corrected fit audit and scaffold counts](../data/bench/series-guard/weights-v3/report.json)

Fresh fixed-roster scores use `(qid, isomer_row)` within the
arm's `catalogue-v1` binding. Each bag's half-open range addresses
every physical drawing in its formula window. Use
`IsomerStore.ident[isomer_row]` to collapse drawings to metric
identity. The `molecule_id` column joins blind acquisition rows.
[Enveda roster binding](../data/bench/enveda-series/catalogue-v1/manifest.json) ·
[Chemistry roster binding](../data/bench/np-series/catalogue-v1/manifest.json)

Run a new scorer on a fresh catalogue arm with its original peaks.

    python -m casmi.bench.catalogue /absolute/data enveda-series my_scorer:score --out /absolute/report

The scorer takes a `CatalogueBag` with the known formula, original
ordered scans, an `IsomerStore` and a physical candidate slice. It
returns one scalar per drawing or NaN where unread. An optional
`--checkpoint PATH` calls `my_scorer:load(path, store)` first.
The report pairs the result with the three frozen catalogue priors,
using expected tie RR@25 and chemical-neighbourhood bootstrap, with
unweighted and obscurity-1 results. The W1 shortlist replay has a
separate receipt because its candidates and formula hypotheses differ.

Compare truth coverage, stage-one RR, paired stage-two and c2 deltas,
and correct-head retention. Keep the membership fixed when evaluating
those changes. Run standalone, same-roster evidence RR and the
full-chain result with retrieval misses kept. Mark truth-formula
conditioning on the standalone read.

Read every change on both the acquisition and chemistry arms. A
promoted gain requires a paired improvement on each arm.
Report the paired delta and interval on each arm and its source
strata, resampling chemical-neighbourhood groups.
At paired SD .25–.30, 1,000 independent groups give an ideal
80%-power MDE of .022–.027. Recalculate precision from the actual
weights and grouping before using the panel for a .02–.03 decision.
Freeze scores and metadata inputs for obscurity weights before seeing
variant results. Report unweighted and obscurity-1 RR, occupied
popularity/coverage cells, weight concentration and effective sample
size. The historical obscurity reference is COCONUT/LOTUS, so report
membership strata and reference-cell support explicitly when using it
with other standards. [Weighting contract](../src/casmi/core/eval/report.py) ·
[Evaluation contract](validation.md)

At paired SD .25–.30, the clustered unweighted design MDE is
.016–.019 on both arms. Full obscurity weighting has clustered
effective n of 77.8 on Enveda and 804.9 on the NP arm, yielding
MDEs .079–.095 and .025–.030. The corresponding coverage of the
historical target-cell mass is 73.66% and 78.00%. Report obscurity-1
as a low-precision Enveda sensitivity alongside the unweighted
paired result. [Weight support and precision](../data/bench/series-guard/weights-v3/report.json)

An archived `.510` score keyed by `(qid, drawing_id, metric_key)`
can be read on a verified subset of the same bags and physical slots.
For a new panel, bind its query and ordered acquisition manifest,
physical candidate keys and drawing IDs before materializing standalone
scores. The historical TTA archives join only the original input
bags and issued slots. A changed bag requires fresh spectrum-side
predictions, and a new drawing requires its scalar read even when an
unchanged bag's predictions are reusable.

### Incumbent shortlist replay

The clean replay controller's `--development` flag accepts native
query ranges and filters within each range by the signed development
role. It keeps the original native qids and acquisition ordinals.
The role ledger binds each panel input manifest, and the replay
bridges panel qids through `molecule_id`. NP has 1,488 development
bags and 512 reserved confirmation bags. Report NP development
on all bags and again on the 1,439 whose truths lie in the signed
10 ppm precursor window. Compare preserves each query's window flag.
[Replay controller](../scripts/bench/refit_panel_drive.py)

The first Enveda tranche measures the frozen stage profile and replay
cost. Exposed incumbent pilots cover the first 128 native bags per
arm. The Enveda tranche is complete and the NP guided stage is held.
These results are optimistic bounds for the exposed models. The replay uses the frozen W1 and c2
models, masked released references, native FP16 and at most 15
minutes per GPU lease. Separate CPU scopes prepare inverse, forward,
peak-readout and writer inputs and run the LightGBM rankers. The fresh
run's exact issued order is the baseline. The supplied
command reads only W1 shortlists; the larger catalogue windows
are available to new models and static priors.

Fresh shortlist score tables join on `(qid, ik14)` within a
tranche receipt. This `qid` is the serving query row. Join
`molecule_id` to reach the panel `qid` used by the catalogue
windows, weights and truth identities. Native and panel IDs differ for
1,478 Enveda and 1,997 chemistry bags. The catalogue q/q_prior table
uses panel `qid` with `isomer_row`. Bind the physical `smiles` or the
recorded writer-scored drawing before joining a model's scalar scores.
Retain raw stage-two scores, because the release's additive
shortlist lift uses an extremum over each tranche. Each arm's
writer carries the native RNG state and first-per-key scoring
drawings across contiguous tranches. The local hardware and
shard shapes still allow native numerical tie differences. The
c2 reader enables the formula-only term in its native teacher
graph and writes q and q_prior together. Its frozen archive used
the conditional-only graph for shortlist q. Use each fresh
tranche's own signed scores and issued list as its comparison.
The GPU teacher phase writes raw likelihood arrays. CPU phases
aggregate them and key sampled structures before issuing. The
tiny real-input preflights exercise the native model and output
path on CPU with reduced batch dimensions.
[Workload projection](../data/tmp/bench_20261120/incumbent_price/report.json) ·
[Masked reference receipt](../data/tmp/bench_20261120/incumbent-reference-v1/manifest.json) ·
[Replay launcher](../scripts/bench/incumbent_run.sh)

### Guard-clean incumbent price

Start with fresh v3_frag weights and the base and guided stage-one
LightGBMs. Rebuild guided candidates from the fresh base ranker and
issue its top 500. A shortlist refit that uses the available stage-one
features gives an inverse-driven comparison at **55–73 leased GPU-min**
and about **5–15 host CPU-h**. The production stage-two comparison adds
fresh F, fold-matched peak readout and all 18 forward features. Budget
**85–115 GPU-min and 7–21 CPU-h** through this W1 fit, before scoring
either held arm. F fitting can run once the guard is staged, while
CPU ranker steps proceed between inverse leases.
[Base and guided recipe](../data/tmp/guided/chain.sh) ·
[Stage-two recipe](../data/tmp/v10_g/fit.sh)

| Component | Leased GPU-min | Host CPU-h estimate | Depends on |
|---|---:|---:|---|
| Training masks and donor assembly | 0 | .5–2 | Both arms' signed joint guard and overlays, normalized identities, physical scan IDs, and held reference, selection and candidate-negative exclusions. |
| v3_frag inverse fit | 35–40 | 1.2–4 | Guarded train and validation lists and decoys. The archived 7,182-update lease took 2,098 s and selected EMA step 5,130. |
| Base and guided inverse training scores | 20–33 | 2–5 | Fresh inverse, guarded candidate pools and the regenerated guided additions. The old np/pub donor roster after bag exclusions has 43.67M base and 4.44M guided candidate–scan pairs. |
| Base and guided LightGBM folds | 0 | 1–3 | Fresh inverse scores, masked analogues and library, and eligible priors and labels. The 118-feature base model seeds guided retrieval and the 123-feature model selects the new top 500. |
| Inverse-driven shortlist LightGBM folds | 0 | .3–.8 | Fresh guided shortlist and its non-forward features. This is the optional first comparison. |
| F-v2 fit | 23–26 | .6–2.5 | Guarded fragments, measured training and validation. The archived 1,368 s lease autoculled at step 6,364 and selected EMA step 5,180. |
| Forward scores and peak densities | 4–13 | .5–1.5 | Fresh F and new donor shortlist, with native candidate–scan batching. The guarded old shortlist has 1.64M pairs. |
| Five-fold peak readout | 1–3 | .2–.6 | Fresh F densities and observed peaks with the stage-two donor folds. |
| Stage-two LightGBM folds | 0 | .3–.8 | Fresh inverse, three base forward channels and their 15 query/formula transforms, with out-of-fold peak scores. The fit uses 141 features. |
| c2 clean pack, prior and template masks | 0 | .2–.5 | Guarded measured samples, teacher/template source and normalized keys in all prior inputs. |
| Regenerate `synth` and `synth2` | 38–49 | 2.8–4.2 | Shared clean F-v2 and eligible acquisition conditions. The 8.38M-row `synth2` archive took 33.1 leased GPU-min and 8.8 active GPU-min. Stage host work outside the lease. |
| Train ws0 → c0 → c2 from scratch | 50–65 | 1–2 | Clean packs, both synthetic stores, and guarded validation. The archive consumed 52.0 leased GPU-min and retained 12,000 + 3,000 + 3,000 updates. |

The positive overlay leaves 1,721,967 of 1,907,084 inverse-fit scans
and 1,729,204 of 1,914,339 forward-fit scans. The price uses 1,454
whole old np/pub donor bags as a workload sample. New guided edits and
negative vetoes change the final request count. CPU figures are
planning bands anchored to archived trainer, batch-prep and fold work.
Price extra upstream outer folds and held-panel inference separately.
[Guard receipt](../data/bench/series-guard/weights-v3/report.json) ·
[Staged replay costs](../data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/phase-costs.json)

Stop at W1 for a clean comparison without c2. A clean c2 adds
**88–114 leased GPU-min and 4–7 CPU-h**, for about **170–230 GPU-min
and 11–28 CPU-h** including W1. The served lineage is
c2 step 3,000 ← c0 step 3,000 ← ws0 step 12,000 ← random initialization.
The archived compatibility chain has no pre-Enveda checkpoint. Both
writer packs make all 2,000 Enveda arm keys eligible for measured
training. The normalized prior includes 225 of those keys, with 57 in
`synth` and 225 in `synth2`. Both stores used the exposed F-v2
checkpoint and Enveda-derived acquisition conditions. A 3,000-update
guarded continuation from c2 costs about 7.4–12.5 GPU-min and inherits
that exposure. The clean quote retains Enveda training inputs outside
the joint guard. A collection-wide embargo would remove 43.8% of
writer fit scans and require new synthetic condition and peak
template sources. The lead approved W1 up through full stage two.
The incumbent panel replays have GPU priority. Clean c2 is deferred.
[Writer lineage and synth recipe](../data/tmp/aligned_20261116/predictions.md) ·
[Forward sampler replay](../data/tmp/toys_20261119/astra/challenge_native_sim/v2_exposure/training/RESULT.md)

## Full-roster key pricing

A 1/1024 literal-hash sample of the full C2 W1-formula pool found
7,930 misses after existing literal and sparse-store hits. Baseline
key service averaged 8.99 ms. Generated and guided drawings averaged
12.27 ms, versus 2.59 ms on catalogue drawings. Tautomer canonicalization
used 95% of the measured native CPU. The most expensive 5% account for
71% of that phase and often reach the native enumeration limits.

| Same 7,930 missing drawings | Key CPU-s | Projected CPU-hours at 8.29M misses |
|---|---:|---:|
| Native, default allocator, serial | 71.32 | 20.71 |
| Native, jemalloc, serial | 53.66 | 15.58 |
| Native, jemalloc, eight dynamic workers | 51.61 | 14.99 |
| Exact topology pruning and jemalloc, one worker | 47.14 | 13.69 |
| Exact topology pruning and jemalloc, eight workers | 55.59 | 16.14 |

Each variant reproduced every key. Use the unchanged RDKit routine
with jemalloc for the first bulk fill. The eight-worker experiment
charged 53.74 scoped CPU-s including startup and scheduling, or about
15.6 CPU-hours scaled to 8.29M. Bulk selection and shared-cache commits
are extra. Topology pruning restricts the ordered native rule list
using invariant atom elements and bonds and preserves the original
score and enumeration limits. It saves CPU at one worker. The
eight-worker result gives no observed gain over allocator-only.
Price a bulk fill from its matched worker path. [Native run](../data/tmp/bench_20261120/key_price/native_8.json) ·
[Topology run](../data/tmp/bench_20261120/key_price/topology_1.json) ·
[Pinned RDKit implementation](https://github.com/rdkit/rdkit/blob/Release_2026_03_3/Code/GraphMol/MolStandardize/Tautomer.cpp)

Fill the existing `metric_keys_nostereo` cache incrementally with at
most eight workers, resolving literal and indexed hits before compute.
The stock bulk helper holds its write lock across computation and keeps
all computed results until commit. Use bounded dynamic work and
incremental commits for an 8M-row append. Reconcile concurrent appends at
commit and sign the literal drawing coverage and key digest. Preserve the
pinned RDKit metric. A candidate's native database IK14 differs from its
metric key on about 10% of the non-catalogue sample.

The permanent fill finished all 125 groups and added 7,929,378 literal
entries to the shared cache in 15.42 scoped CPU-hours across both
resumable runs. The bounded projection verified all 125 journals
and 301 cache parts. It wrote the same 12,108,031 physical row ordinals
and metric keys byte for byte on two passes, with 24 keyless rows.
The signed result took 95.69 CPU-s and .87 GiB peak anon on the
second pass. [Physical projection](../data/bench/full_c2_keys/v1/binding.json)
