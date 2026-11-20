# Candidate scorer development bench

The ready-to-use pack is `data/bench/v3`. It compares candidate scorers on
the historical rosters with paired query bootstrap. The prospective split
in `data/bench/fresh/v1` supplies independent acquisition inputs for
transfer calibration. Incumbent predictions on that split are pending.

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
5.66M missing graphs. At the registered normalization cost, the exact
key fill alone would use roughly 11.5–34.5 CPU-hours.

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

The prospective split keeps separate acquisition populations.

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
