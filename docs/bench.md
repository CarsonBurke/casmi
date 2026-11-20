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

`--checkpoint PATH` calls a loader with `(path, bench)` to construct the
scorer. `--batch` uses a scorer taking `(bench, roster)` that returns one
score per full packed row. This supports reading `bench.graphs()` once and
batching across bags. The benchmark's analytic ridge example measures the
whole loop, including fitting. Queue it with mlq if using the GPU.

    python -m casmi.bench.example /absolute/data/bench/v3 --out /absolute/report

The default `predicted` roster projects all compared methods onto W1's
top inferred formula. `--roster all` retains all hypotheses and reproduces
the exact archived .510 issue order. `--roster truth` supplies the known
formula for a conditional diagnostic. Use its scores separately from
formula inference. Run `python -m casmi.bench.read_cache PACK` once after a
fresh pack build to enable the cached key grouping and graph dimensions.

The five comparators use guided W1 stage-one scores on selected rows,
stage two's W1 score, conditional c2 q, same-formula W1+2q, and the exact
archived final order projected onto the active roster. q is the native
teacher-forced sum. `score_sid` points to its drawing and `sid` to the
issued drawing. The archive sometimes used a different competition
identity at the scoring drawing. `drawing_id` joins its existing c2 and
F0 side tables. `pool_row` joins the physical W1 pool or rank table.
An absent row pointer is −1. Known unissuable rows remain in the pack and
are excluded from scorer comparisons. The evaluator uses expected
`casmi.metric.grouped_rr` at rank 25. Empty lists, missing truths and
unscored truths get zero. The bootstrap preserves source/class counts and
uses the same query draws for the scorer and every incumbent.

## What the current roster measures

Development packs 2,750 archived bags, their W1 top-500 rows and actual
admitted c2 write rows. It supports replacement and fusion from the
shortlist onward. A pre-stage-one replacement needs the wider roster.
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
.733/.788/.813/.811. Relative to H1, historical stage two preserved far
more correct leaders even after adjusting the incoming rank or margin.
Pub and NP example truths receive curated annotations far more often at
the exposed historical failure endpoints. H1 averaged 13 scans and
historical C2 averaged 2.5. The higher H1 acquisition count coexists with
weaker ranking. These observations leave deposit provenance, analytical
conditions and compound selection confounded.

The current nominal inverse v3_frag split withholds historical C2
targets and query views from supervised training. Its October checkpoint
predates embedded split-file hashes. The signed forward-v2 sampler replay
shows zero trained exact target keys or exact query views, one query
with a registered trained-copy link and four with a sparse possible
trained link. The c2 wpack2 archive has zero measured-eligible C2 target
keys. The writer prior and synthetic eligible sets cover 1,423 and 1,366
respectively. Eligibility does not attest actual draws. W1's historical
stage-one and stage-two boosters are routed out of fold and H1 uses the
released ensembles. This matters for comparing base model exposure,
ranker selection and incumbent strength.

The prior-only C2 stratum reached 35/57 catalogue truths in the archived
retrieval flag and scored .513/.515/.492/.585. Its paired minimum
detectable effects for the two stage increments were .097 and .069 at
80% power. The nearest measured writer-train neighbor ≤.5 stratum has
130 queries, stage one .626 and release .703. The five keys outside both
c2 eligibility sets supply little power. We found no tested historical
stratum with the H1 profile and sufficient precision. Outcome-matched
subsampling would inherit a strong stage-two preservation mismatch
documented by the archived rank/margin analysis.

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
seed selection. Match the released acquisition condition and
frozen ranker/forward/writer settings. The replay must measure truth
coverage, the stage profile and paired head transitions before the
prospective panels can qualify as H1-like for development.

[Archived stage attribution](../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/RESULT.md) ·
[Exposure audit](../data/tmp/bench_20261120/audit.json) ·
[Prospective manifest](../data/bench/fresh/v1/manifest.json) ·
[Pack binding](../data/bench/v3/binding.json)
