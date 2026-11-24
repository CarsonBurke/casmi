---
date: 2026-11-20
line: legacy
arm: development-panel-transfer-audit-and-candidate-scorer-bench
status: legacy
result: ridge candidate-scorer bench loop in 3.69 s wall (fit 1,223 bags, score 1,103,145 rows .005 GPU-s); zero exact C2 targets in supervision; stage-one leader retention 23/41 H1 vs 813/885 historical; fresh 75 MassBank/102 Enveda splits frozen
topics: dev-panels, eval-protocol, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20871 at b2b89c7b
---
### 2026-11-20 · Development panel transfer audit and candidate scorer bench · planned

**Panel gate.** Use archived scores only. Screen C2 exposure, acquisition and chemistry
strata defined without outcome-based selection. Compare absolute stage-one RR,
stage-two rescue and loss, and fusion delta to the published H1 profile. Predict no
historical stratum simultaneously matches the H1 profile and has enough independent
queries for a .02–.03 paired effect. The prior rank/margin standardization already
left a stage-two head-preservation gap. If no stratum qualifies, freeze a disjoint
development split and report its separate calibration requirement. H1 and the Enveda
external confirmation remain closed to inference.

**Bench profiling prediction.** Pack actual archived W1 shortlist and admitted write
rows, full raw peaks from their original spectrum IDs, and an independent formula-only
training roster. The user-facing report distinguishes stages on a fixed projected
roster from exact historical issuance. Before optimization, price one pass of the
3 GiB release peak columns across 21 intersecting row groups, one pass of the stage-one
archive's score and row IDs, one projection of the signed catalogue prior, and the
minimum newly emitted arrays. Predict 0.02–0.06 CPU-h, zero GPU, and <1 GiB peak anon for
the initial pack. The read floor is release Parquet decoding plus one sequential
archive projection, one graph-index lookup per distinct training drawing and one
write of the compact arrays. A later run will price actual training and reads with
the finalized population and extractor.

The initial archival build used 22.54 scoped CPU-s and 1.71 GiB peak anon.
It projected 50,518 distinct raw scans, 1,496,054 development rows with
complete graph ordinals and 589,141 training rows. Exact spelling lookup
left 459,241 training pair rows without a graph ordinal. A complete build
will append just the distinct missed prior spellings to the shared graph
cache and hard-link the identical raw peak arrays. Estimate 0.03–0.08 CPU-h
(total), zero GPU, peak 1.8 GiB anon, against a 0.02–0.06 CPU-h lower bound
from the earlier shared graph append cost and the measured projection.

Final shortlist pack build used 103.78 scoped CPU-s, 1.49 GiB peak anon,
and zero GPU. It newly registered 332,000–336,000 distinct prior graph
spellings in 82 chunks. The completed training roster has 8,443 real
bags and 589,141 naturally nominated rows. Upper/outer absent formulas
removed 99 bags from the signed parent. Every candidate now has a graph
ordinal, with model-specific validity still read from the store.

**Fit/read prediction.** Run one full analytic ridge ranking fit on every
retrieved training truth with a valid graph from the registered fit role.
Read all 2,750 historical queries on W1's inferred formula, comparing
archived scores on identical rows. Predicted scored dev rows ~1 million
and seven features, so feature input is ~28 MB. The CPU minimum is
Python/Torch startup, two compact registry gathers and one grouped metric
plus bootstrap pass (~2–4 CPU-s; predict 4–9 CPU-s). The GPU minimum is
one transfer of the fit and eval feature matrices (up to ~40 MB combined),
one 7x7 ridge solve with O(49n) accumulation and a seven-term row dot
product (<.02 GPU-s arithmetic; predict <1 GPU-s stream work). Predict
0.7 GiB peak anon vs ~0.45 GiB minimum including runtime and group arrays.
Cold CUDA startup, host page faults and scoped reporting justify a 35 s lease.

Job 22240 exercised the whole loop in 16.16 wall-s (7.15 scoped CPU-s,
1.10 GiB anon). It fit 1,229 naturally supported bags, 70,075 rows.
The 7x7 CUDA solve and download consumed 3.51 wall-s including first call
initialization. Shared graph offsets were gathered by random SID twice.
Metric and bootstrap took 2.15 s, including recomputing five invariant
scorers. Whole-archive final order matches the archived query RR on all
2,750 queries individually. The sample scorer's .00845 RR is a latency
diagnostic. Its geometry/peak-count inputs provide little ranking evidence.

**Latency revision prediction.** Project shared graph offset differences
and all three roster views' fixed archived RR once. Estimate 0.002–0.006
CPU-h and <0.6 GiB peak anon for this projection, versus an analytic
floor of mmap page traffic and one metric read per distinct view.
The optimized cold-process loop should fit and read in ≤6 wall-s with
a warm cache, 0.001–0.003 CPU-h, <1 GPU-s and <0.7 GiB anon. The remaining
cost is Torch/CUDA startup, packed host gathers, one row-feature transfer
and the scorer's own grouped RR. Accumulate the covariance and read scores
on GPU and solve the final 7x7 system on the host.

Code review identified a formula metadata gap for multi-formula and
truth-formula reads and a rank penalty from known unissuable rows.
The final pack keeps the chemical hypothesis for each physical row
and excludes unissuable keys in every issuance read. It embargoes both
prospective split manifests by metric key and formula and reuses the
existing raw peak payload without a second raw decode. Predict an
archive reprojection of 0.006–0.012 CPU-h, 0 GPU, <1.5 GiB anon and
no new structures except next-in-line catalogue candidates due to
the new embargo. The minimum is the earlier 22.54 CPU-s projection
less the saved raw decode plus graph-index checks.

**Audit replication prediction.** Rejoin the signed C2 stage, measured and
writer-prior lineage files (about 4 MiB of needed columns). Expect
<2 CPU-s, <0.2 GiB anon, zero GPU. The floor is import and five small
keyed joins. Compare the saved H1 aggregate cells, with no additional
model or H1-evaluator invocation.

Job 22243 on the formula-guarded final roster fit the full 1,223
supported training bags (69,508 rows) and scored 1,103,145 graph-backed
development rows in 5.17 wall-s (4.15 CPU-s, 0.945 GiB peak anon).
Fit-stream time .937 s includes first BLAS initialization, scoring-stream
time was .0033 s, and grouped metrics plus bootstrap took 1.80 wall-s.
The anonymous peak remains above the .7 GiB prediction, with the
Torch/CUDA runtime and first BLAS call live during reporting.
The final scorer cache projects (query, metric key) once and collapses
each scorer's drawing scores by maximum before the same grouped metric.
Predict the scorer read to save at least 0.5 wall-s, with an extra
~17 MiB of fixed mappings and zero GPU cost for their build. Arithmetic
floor for the read is one grouped reduction and query bootstrap.

**Prospective input preparation.** The identity manifests remain
evaluator-only. Export synthetic molecule/scan IDs and standard W1
spectra with mapped original units, plus separate answer and reference
withholding files. Withhold all panel keys, accessions and mirror groups
under the exact declared reference store (including sparse matches).
Predict 0.003–0.012 CPU-h and <0.6 GiB anon, zero GPU. The minimum is
one compact peak conversion plus the reference scan endpoint/copy check
and hashing the declared reference files. No model read is included.

**Transfer audit results.** Across 1,428 archived C2 queries the inverse
nominal exclusions, signed forward-v2 replay and wpack2 manifest put
zero exact C2 targets in measured supervision. The forward replay still
has one registered trained-copy link and four sparse possible links.
The c2 prior covers 1,423 and the c2 synthetic eligibility covers 1,366.
The prior-only 57 have stage profile .513/.515/.492/.585 and 35/57
archived catalogue retrieval. Its paired MDEs are .097 for stage two
and .069 for fusion. Writer-train Morgan nearest ≤.5 yields 130 queries
at .626/.716/.706/.703. Pub/NP/e180 and single-scan strata also fail the
H1 stage-one level. H1 correct stage-one leader retention was 23/41
versus 813/885 historically, and the earlier matched-margin analysis
did not reconcile it. Available results support an acquisition/selection
difference and weak power for the least exposed cells. They do not
isolate the contribution of each source change. Audit used 0.88 scoped
CPU-s and .258 GiB anon. [Readout](data/tmp/bench_20261120/audit.json) ·
[Transfer decision and checkpoint provenance](docs/bench.md)

**Prospective split.** Freeze 75 MassBank identities with exact same-formula
catalogue witnesses and 1,075 intact-adduct Orbitrap scans. Freeze a separate
102-identity Enveda split with 330 timsTOF neutral-loss scans. Both are disjoint
from H1 and Enveda confirmation by key and formula. Exact alias fallback
qualifies two high-mass MassBank catalogue identities that exceed the compact
index's formula support. Rebuilding the split took 14.31 CPU-s, 1.21 GiB anon,
and zero GPU, reproducing both Parquet files byte for byte. Blinded serving
inputs retained all 75 and 102 owners. The MassBank guard withholds 75 reference
molecules and 1,247 library rows including detected mirrors. No Enveda key or
scan matched this reference snapshot. Preparation used 5.42 and 3.82 CPU-s,
.608 and .489 GiB peak anon. MassBank's chemistry-heavy n=75 prototype
has predicted MDE .026–.039 for paired SD .08–.12, before compound-family
dependence. W1/c2 incumbent calibration is outstanding. H1 and external
confirmation were not rescored. [Split](data/bench/fresh/v1/manifest.json) ·
[MassBank input](data/bench/fresh/v1/massbank-input/binding.json) ·
[Enveda input](data/bench/fresh/v1/enveda-input/binding.json)

**Final latency.** Use the formula-guarded archivable pack of 2,750 dev
and 8,345 training bags, 579,972 natural training nominations, and
50,003 addresses into the uncapped peak store. Its final rebuild took
16.78 CPU-s and 1.335 GiB anon. Cached key/geometry projection took 5.25
CPU-s and .285 GiB anon. Job 22244 took 3.69 wall-s end to end and
3.14 scoped CPU-s. The fit used 1,223 naturally retrieved fit bags
and 69,508 rows. .753 s of tagged fit-stream time includes lazy BLAS
startup. Scoring 1,103,145 rows took .005 GPU-s on the stream.
The canonical RR and 2,000-draw paired report fell from 1.80 to
.500 s. Peak anon was .767 GiB and process RSS 1.317 GiB.
All-formula final issuance matches archived RR on every query. The
same-formula projection is a separate matched roster comparison.
The tiny model is a timing load, with RR about .0084 on this archive.
[Final latency](data/tmp/bench_20261120/latency_keyed/result.json) ·
[Direct vs projected RR parity](data/tmp/bench_20261120/parity.json) ·
[Read-cache receipt](data/bench/v3/read_cache_v2/binding.json)

**Transfer interpretation after the source check.** The 123-feature W1
stage-one LambdaRank model already uses catalogue and NP cues. Stage
two adds 18 forward-derived features. Historical public and NP-example
selection makes the catalogue annotations predictive of truth. The
archived cutoff-pair attribution confirms that the NP-likeness
contribution reverses sign on the H1 endpoints. The measured-training
checks support the split's C2 spectral withholding. The
annotation shift and sparse-copy audit describe separate mechanisms. Treat H1 as the
harder bracket for these comparisons. The .53–.56 hidden catalogue RR
estimate is conditional on the public-board transport assumptions. Future
prospective calibration should report both source and catalogue-annotation
strata. [Bench protocol](docs/bench.md)

