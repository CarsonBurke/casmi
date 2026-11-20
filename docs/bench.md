# Candidate scorer development bench

The ready-to-use pack is `data/bench/v3`. It compares candidate scorers on
the historical rosters with paired query bootstrap. The MassBank and
Enveda slices in `data/bench/fresh/v1` are secondary reads. The primary
development proposal holds out whole standards collections.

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

We screened strata defined by existing training exposure, source, scan
count and structural distance. H1 stage-one/stage-two/W1+2q/final
physical-order RR was .368/.385/.386/.370. Archived historical C2 was
.733/.788/.813/.811. Use H1 as a lower transfer bracket. The public-board
decomposition puts hidden catalogue-present RR near .53–.56 under its
working transport assumptions. This estimate and the .48–.75 sensitivity
range depend on the unknown absent-truth share and performance.
[Leaderboard decomposition](macro-2026-11-20.md)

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
whether a gain survives changes in those shortcuts. The H1 profile
supplies the harder reference point for that comparison.

[Archived stage attribution](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/RESULT.md) ·
[Exposure audit](../data/tmp/bench_20261120/audit.json) ·
[Prospective manifest](../data/bench/fresh/v1/manifest.json) ·
[Pack binding](../data/bench/v3/binding.json)

## Primary development proposal

Use whole WFSR and Tübingen collections for the initial primary panel.
WFSR supplies authenticated food-safety standards, including drugs,
pesticides and toxins. Tübingen supplies independently acquired
characterized natural products. Both use Orbitrap instruments. Add NIH
ACONN for a powered QTOF stratum when an analyser comparison is required. For a lab-held-out claim, treat ACONN's original and Round 2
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
four Tübingen keys. Freeze only after resolving two held formulas and
checking sparse and processed copy links. WFSR's source already merges
and thresholds peaks. The comparison can preserve all released peaks
and the original NCE units. [Census replay](../data/tmp/bench_20261120/primary_collection_census.py) ·
[Counts and resource receipt](../data/tmp/bench_20261120/primary_collection_census.tsv)

Use both collections for the paired read and report each lab separately.
At 1,064 independent formula groups, paired SD .25–.30 gives an ideal
80%-power MDE of .021–.026. Report effective precision after grouping
by chemical family. The two labs leave instrument-family and cross-lab
transport uncertainty. Tübingen alone is too small for the same
precision at those variances.

Freeze the whole source key and normalized formula exclusions for
positive training, decoys, synthetic spectra, structural priors and
checkpoint selection. Audit direct copies and proven copy groups down
to one peak, including cross-label and processed re-deposits. For the
new-model comparison, use a common candidate roster built without an
incumbent trained on the held-out sources. Keep a separate W1 replay
to assess actual retrieval and stage behavior. Remove held reference
rows before analogue selection and recompute library-match and membership
features. The masked frozen incumbent is an exposure-affected deployment
reference. Exposure can strengthen a shortcut or hurt a shifted
read. An upper-bound interpretation would require evidence that its
effect has a consistent sign.

Compare truth coverage, stage-one RR, paired stage-two and c2 deltas,
and correct-head retention against the archived H1 and historical
profiles. Keep the membership fixed when evaluating that fit. A
prospective split can support clean model-vs-model iteration while
incumbent transport remains unresolved.

### Price of a collection-clean W1

Production W1 has three LightGBM ensembles. The base stage-one ranker
seeds guided retrieval, the guided stage-one ranker selects the top
500, and stage two uses the forward channels. A declared fixed-roster
comparison can refit only the guided and stage-two rankers. To replay
the full pipeline, refit all three and regenerate guided candidates and
the stage-two shortlist. Make the ranker training and readout folds
respect the collection and formula guard. Audit or retrain forward v2
and its peak readout before calling the whole incumbent clean.
[Base/guided recipe](../data/tmp/guided/chain.sh) · [Stage-two recipe](../data/tmp/v10_g/fit.sh)

| Component | Archived measured price |
|---|---:|
| v3_frag inverse fit | 2,098 leased GPU-s for 7,182 updates. Comparable NP fold fits took 1,473–1,600 GPU-s. |
| Inverse scores for historical ranker training | 3,378 + 748 leased GPU-s for full base and guided reads. The old np/pub donor subset cuts the guided-union load from 102.33M to 60.16M candidate–scan requests before the new embargo. |
| Base LightGBM fit and full-score output | 756 wall-s on 37.75M rows. |
| Stage-two LightGBM fit and score | 98–128 wall-s in similar refits, with 1,245 process CPU-s on one fit plus OOF read. |
| Forward v2 fit, shortlist scores, peak readout | 1,368, 451 and 69 leased GPU-s. |

Budget **1.4–2.5 leased GPU-hours** per guarded fit and H1-sized replay
using np/pub ranker donors, including an allowance for forward retraining.
CPU retrieval, masks, features and LightGBM fits are separate. Reprice the full proposed read from native candidate–scan
counts. H1's archived W1 replay used 501 leased GPU-s and 7,075 scoped
CPU-s on 154 owners and 1,997 acquisitions. For the inverse fit, the
recipe requires about 1.84M positive draws and 29.4M cross-head
candidate slots. The old GPU-only rate gives about 1,355 GPU-s as an
empirical work reference before loader, validation and capture. Reading
c2 cleanly adds the parent writer, prior and forward synthetic lineage
and needs a separate price. Current scoring uses
`casmi.forward.predict.forward_scores_with_peaks`. The historical
readout fit needs its frozen implementation or an explicit fold-aware
port.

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
