---
date: 2026-11-20
line: legacy
arm: frozen-f0-tracked-fread-integration
status: legacy
result: tracked f0 reader: 43,076 views via public CLI in 16.68 s with first calls 2.07 s vs 113.87 s cold / 13.25 s warm original; max error 1.20e-6 nats; 24-atom lookup artifact missed parity (max .03179) and was left out
topics: speed, compute-infra, forward-model
moved_from: ABLATIONS.md line 14692 at b2b89c7b
---
## Frozen f0 tracked fread integration

The paired control compares the tracked `c2-rank` model at merge 0c17a22 with the immutable
basin snapshot, using the step-4737 EMA and the same packed holdout records. The small
fixture has two real graph/view records per bucket and exercises all four wire layouts.
The production timing sample takes up to 48 evenly spaced chunks per bucket from
`runs/one/forward/f0/holdout_bucket` and reuses its packed spectra. The timing includes the
first four lowers and captures, worker startup, and packing. Compare scores in instance
order and keep the existing median .001, maximum .006 nat tolerance.

Prediction before queueing. The CPU fixture and sample selection together should need about
0.009 CPU-h (minimum 0.002 CPU-h for input projection, checkpoint transfer and the forward
calls), with 2.5 GiB scoped anonymous peak (minimum about 0.35 GiB for loaded EMA, projected
rows and collation). The CUDA fixture should use <.3 GPU-s and <0.01 CPU-h with setup,
2.5 GiB host peak and <0.4 GiB device peak. The real-path baseline should occupy 30–200
GPU-s depending on FX cache hits, use about 0.025–0.08 CPU-h, and peak near 4 GiB host anon
and 3.5 GiB device. The analytic minimum is four warmed full shapes at about 16–36 ms per
batch, multiplied by the actual bucket counts (roughly 4–8 GPU-s), about 0.006 CPU-h for
matching, packing and submission, and 0.2 GiB host anon plus model and one bucket's
working set on device (about 1.2 GiB). Lease limit 250 s for baseline and fixture combined,
including warm/cold compile and storage variance.

Job 21961 runs the baseline from the detached 0c17a22 tree and both CUDA fixture
sources. The tracked and snapshot CPU outputs for all eight reads are bit-identical in
log likelihood, explained intensity and noise gate.

Before queueing native executable construction. The raw backend packages the original
full wire forward, including acquisition and noise, for each static shape. It holds one
EMA and example batch at a time. Predict about 60–235 s occupied, 0.08 CPU-h (minimum
~0.01 CPU-h for four compiler graphs and serialization), 3.5 GiB scoped anon (minimum
0.35 GiB) and 1.9 GiB device peak (minimum 0.14 GiB). Device work is compiler probes
and example transfer, below 1 GPU-s. Lease limit 275 s. A separate process loads the four
packages, captures fresh CUDA graphs, and measures exactly the sampled baseline input.
Predict 12–28 s occupied (same 4–8 GPU-s arithmetic floor), 0.02 CPU-h against .006,
2.5 GiB host anon vs 0.2 GiB minimum, and ~3.5 GiB device vs ~1.2 GiB minimum. Lease
limit 60 s. Publish an executable only after its whole bucket passes paired parity.

The CUDA fixture in 21961 was bit-identical for all three numerical fields and every
library ID. The snapshot remains unchanged.

Before preparing the lookup parity replay. Recover the same 145,260 paired inputs as
the listed-blocker experiment from the registered fragments and packed acquisitions.
Expected 0.002 CPU-h, minimum ~0.001, 0 GPU-s, 0.6 GiB scoped anon vs about 0.15 GiB
minimum. The native lookup executable build stages the already proven 24- and 40-atom
program kinds separately from the raw fread builds. Expected 40–125 s occupied, <=0.05
CPU-h (minimum ~0.007), <1 GPU-s actual device work, 3 GiB anon vs 0.35 GiB minimum,
and 1.5 GiB device peak vs 0.14 GiB minimum, limit 155 s. The shifted-extent replay
uses the experiment's 5.69 GPU-s static floor and about 6.9 GPU-s at observed packing.
Predict 25–55 s occupied, 0.03 CPU-h vs .006 minimum, 2.5 GiB host anon vs 0.2 GiB
minimum, and 3.5 GiB device vs 1.7 GiB minimum, limit 80 s. Require all 145,260 scores
finite and the paired likelihood tolerance in every packaged bucket before publication.

Job 21961's tracked baseline had 43,076 views, 196 batches and no unread views.
Scorer wall was 123.28 s, with 113.87 s summed first calls, 0.286 s captures,
3.60 s loader launch, 1.95 s observed input wait and 0.57 s model setup. At measured
steady per-bucket service the 196 batches cost about 3.27 GPU-s. That includes
observed padding and input transfer, so the optimally packed arithmetic floor is
at or below it. The read scope recorded a 4.26 GiB anon peak and 1.26 GiB device
allocation peak. Lookup panel preparation in the shared store took 2.84 CPU-s and
0.56 GiB scoped anon. Native raw build is job 21970 and native lookup build is 21977.

Before queueing the warm tracked control, predict 12–26 s occupied, 0.013 CPU-h and
about 3.4 GiB anon peak when the FX cache hits, against 3.27 GPU-s at observed packing,
0.006 CPU-h and 0.2 GiB anon minimum. Lease limit 42 s, carrying startup and storage
variance. Use the exact baseline instances and packed spectra, and resume no compilation
outside the queue.

Before the CPU-only treatment loading profile, predict 0.006 CPU-h (minimum about
0.003 for graph record and match/pack work on these physical pairs), 0 GPU-s and a
2.4 GiB scoped anon peak (minimum 0.12 GiB for input and a bounded batch queue).
Reuse the 43,076 real instances from 21961 and omit CUDA pinning.

The 196-batch CPU collation profile measured 6.25 s wall, 20.29 CPU-s and 1.26 GiB
anonymous peak, with first input at 2.37 s. Using graph and view capacities and the
baseline bucket medians, the floor is at least 2.59 GPU-s (48, 51, 48 and 10 batches
by atom bucket). Edges can raise that bound. Actual packing took 51, 78, 56 and 11
batches, with about 3.27 GPU-s of measured steady service. Warm control is job 21980.

The lookup validation runs a same-job snapshot replay after its checkout replay.
This makes the shifted-extent comparison direct in addition to the archive comparison.
The checkout's two unpackaged buckets may still miss the native FX cache on this first
process. Predict 55–155 s combined occupied, `0.06 CPU-h` (arithmetic and collation
minimum ~13.8 GPU-s and .012 CPU-h), and up to 3.2 GiB anon and 3.5 GiB device peaks,
with the previous per-replay minima. Combined lease limit 180 s.

Raw build 21970 produced all four candidate executables in 96 s scoped wall with
91.41 CPU-s and 1.43 GiB anon peak. They total 85.2 MiB before validation.
Lookup build 21977 staged both candidate executables in 101 s scoped wall with
92.54 CPU-s and 1.61 GiB anon peak. The warm original tracked control (21980)
took 24.78 s scorer wall, with 13.25 s of first calls, 0.30 s capture, 4.25 s
loader startup, 2.74 s observed input wait, 1.08 s model setup and 3.20 GPU-s at
steady service. Its scoped anon peak was 4.05 GiB. Raw paired validation is job
21988 and lookup checkout-versus-snapshot validation is job 21994.

The lead's current merge target has three changed modules in the executable source
digest. It adds neutral drawings in `chem.py`, bond-direction cleanup in `denovo/tokens.py`
and two GNPS aliases in `spectra.py`. These change preparation outside the traced read
of existing wire tensors. The merge check uses those exact c2-rank 16f30ea files and
its current `cache.py` in a detached verification tree. It checks temporary hard links
under the resulting keys against the same raw and lookup references before publishing.
GPU properties and source digests are recomputed in that queued process. Predict
an additional 15–95 s occupied, 0.04 CPU-h and up to 3.2 GiB scoped anon for the two
read paths (same minima as their respective single replays). The combined 21994
limit is raised from 180 to 295 s to cover the extra replays and variance.

Initial numerical gate. Raw 21988 loaded all four packages and finished in 10.11 s.
Its 24- and 40-atom maxima were .03179 and .08290 nats. Both are withheld. The
64- and 96-atom maxima were 9.54e-7 and 7.15e-7 nats and those packages were published.
A CPU comparison verified every checkpoint tensor equal between the mmap EMA and
original load. The original read's 662 parameters retain requires_grad in its no-grad
context. Restore those flags for the ordinary compiled fallback and test a second
24/40 artifact built around the original read_fn with the original argument signature.
Predict 25–100 s build plus read, 0.045 CPU-h vs ~0.009 CPU-h required, 3.5 GiB anon vs
0.35 GiB minimum, roughly 3.27 GPU-s steady read plus <1 GPU-s compiler probes,
and 1.3 GiB peak device vs one EMA and one active bucket. Lease limit 125 s.

Lookup 21994 was 56.87 s in the first checkout, including two cold first calls
of 19.65 and 21.39 s. Its 40-atom artifact was outside the paired tolerance
(max .05285 nats). The other three buckets agreed within 1.44e-6 nats. Keep only
the 24-atom candidate staged for another paired trial and exercise regular compile
at 40 atoms. The snapshot replay and merge check in 21994 stopped at this gate.

Before queueing the lookup retry with the 40-atom candidate withheld, predict
55–125 s combined checkout/snapshot wall, min 13.8 GPU-s at actual packing plus
.012 CPU-h and ~0.2 GiB host anon per replay. Expect .05 CPU-h and 2.9 GiB anon
across the retry. Lease limit 155 s. The exact-signature raw experiment is job 22008.

Job 22008 starts with the production mixed read. It uses the published 64/96
archives and the original compiled 24/40 path with the original parameter flags.
Predict 10–25 s scorer wall, 0.018 CPU-h vs .006 minimum, 3.3 GiB anon vs .2 GiB
minimum, and 3.27 GPU-s at observed packing. Allow an additional 30 s on the
existing lease for this paired read and setup. Lookup retry is job 22009.

If the exact-signature package still misses parity, job 22008 tests Torch's automatic
Dynamo cache with the same standard fallback callable and two fresh processes. Its
Dynamo artefacts are isolated in scratch. The FX cache remains the registered one.
Expected additional 25–80 s occupied, minimum 6.54 GPU-s at observed packing and
about .012 CPU-h. Expect 0.035 CPU-h and 3.5 GiB scoped anon against about 0.2 GiB
minimum per replay. Increase the lease to 245 s for this conditional path.

With the verified 64/96 packages and the original compiled 24/40 paths, 22008
read all 43,076 pairs in 20.36 s (4.82 and 2.80 s first calls in the fallback
buckets, 5.37 s runtime setup, 1.87 s loader launch and 2.47 s observed input wait).
Median error was zero in every bucket. Max error was 9.54e-7 nats, with 646
non-bit-identical scores. Scope anon peak was 3.24 GiB and device peak was 1.26 GiB.

The exact-signature 24/40 candidate in 22008 passed on every view. Max error
was 1.20e-6 nats across all four buckets and median was zero. The study's
instrumented override took 19.02 s. It constructed unused ordinary compiler
wrappers for 24/40 before substituting the candidates. The conditional automatic
Dynamo cache test was skipped. The production runtime selects the exact callable
and parameter flags directly for those shapes. Verify that route in a fresh
process and repeat on the prospective merge source binding using the same packages.

Before queueing that pair and the merge lookup replay, predict 45–100 s scoped
wall, with roughly 13.4 GPU-s required at observed packing, 0.05 CPU-h vs ~0.018
required, and 3.5 GiB anon vs ~0.2 GiB live host arrays. The two raw reads should
each require roughly 3.27 GPU-s at observed packing and the lookup read about
6.9 GPU-s. Lease limit 130 s for startup and I/O variance. If the lookup retry is
still unpublished, only the direct raw route runs in this lease.

Lookup retry 22009 produced a 57.45 s checkout read with median zero and max
1.20e-6 nats error across 145,260 scores. It deployed only the 24-atom candidate
for the trial. The 40-atom fallback missed its FX cache and observed host input
wait was 17.24 s. The gate initially exited after saving the paired results
because it treated the new per-bucket dictionary as an aggregate record.
The benchmark now validates both levels. The final lease reuses these checked
checkout outputs, runs the snapshot comparison and then the merge-bound replays.
Add 25–55 s wall and .03 CPU-h for the extra snapshot read (minimum about 6.9 GPU-s,
.006 CPU-h and .2 GiB anon). Revised combined limit 190 s.

The fresh production replay 22017 repeated the exact-signature 40-atom result
(max 1.20e-6 nats). The 24-atom result varied between the experimental and production
processes and missed parity again (max .03179). Leave that artifact out of the served
cache. Its original compile path was within 9.54e-7 nats in 22008. Repeat the
production and prospective-merge reads with only the 40/64/96 artifacts, followed
by the previously planned snapshot and merge lookup checks. Budget remains 190 s
with an extra original-compile first call in each raw replay. Minimum and memory
predictions are the same as for 22017.

Job 22020 exposed a second failure of the three-archive configuration. The new
40-atom executable itself agreed to 9.54e-7, while the concurrent ordinary
24-atom first call took 20.74 s and exceeded tolerance (max .03179). The original
cold and warm controls agree to 9.54e-7, as did the earlier mixed configuration
with only 64/96 archives. The compile-cache miss and the changed set of loaded
executables coincided with the drift. The experiment does not identify which
caused it. Retire the direct 40-atom raw archive as well and use the validated
64/96-only configuration. Validate lookup first in the final lease because it
has a separate equivalence gate. Same 190 s limit and paired-read resource
predictions as 22020.

The two raw configurations had used different cache directories. The
exact-signature trial exported the registered cache before Python startup.
The failed deployment imported `ftrain` first. On this Torch build the import
sets `TORCHINDUCTOR_CACHE_DIR` to its general default, so a later `setdefault`
left the frozen reader in that different cache. `fread` now selects the
registered cache before importing `ftrain` and also recognizes a Torch default
that a caller has already initialized. The final gate exercises that fix
through the production reader without exporting the cache path in the wrapper.

With the cache-root bug fixed, test all four archived raw shapes in two fresh
processes and keep the candidate keys isolated. One process uses f0fast sources
and the other uses the prospective trunk sources. Each runs the exact production
call signature with its original guards. Predict 20–42 s scorer wall combined,
0.024 CPU-h vs .012 CPU-h minimum, 3.3 GiB scoped anon vs .2 GiB minimum per replay,
1.3 GiB device peak, and about 6.54 GPU-s at observed packing. Lease limit 70 s.
A miss in either process leaves the two smaller archives withheld.

Job 22022 verified the two-archive raw configuration on the 43,076-view sample
and the paired lookup path on 145,260 views. All three raw/model-source fixture
fields were bit-identical in the earlier CPU and BF16 CUDA checks. The production
and merge-bound raw reads had median zero, max 1.20e-6 nats and no missing values.
The checkout and snapshot lookup reads differed by at most 1.44e-6 nats, with
median zero. The merge-bound lookup also stayed within 1.20e-6 nats of job 21750.

| Scorer and cache state | Wall (s) | First calls (s) | Capture (s) | Host input wait (s) |
|---|---:|---:|---:|---:|
| Tracked raw original, cold | 123.28 | 113.87 | 0.29 | 1.95 |
| Tracked raw original, warm | 24.78 | 13.25 | 0.30 | 2.74 |
| Tracked raw, 64/96 archives | 22.77 | 10.81 | 0.18 | 3.97 |
| Merge-bound raw, 64/96 archives | 23.90 | 8.35 | 0.20 | 5.39 |
| Snapshot lookup, 24/40 archives | 53.14 | 26.80 | 0.20 | 15.57 |
| Checkout lookup, 24 archive and one FX miss | 57.45 | 33.57 | 0.16 | 17.24 |
| Merge-bound checkout lookup, warm FX | 35.57 | 12.57 | 0.21 | 11.59 |

The raw sample's graph/view capacity bound is 2.59 GPU-s and the original
actual-packed steady service is about 3.27 GPU-s. The replayed lookup panel's
static bound is 5.67 GPU-s. Host input wait can overlap GPU service. The merged
lookup's loader and first calls are still the largest latency terms. The readers preserved
input IDs, acquisition signatures and scalar cache schemas. Previous raw preparations
still use their original fragment collation.

Job 22025 probes both smaller raw archives again with the corrected cache
directory. [Fixture](data/tmp/f0_fread_integration_20261120/parity.py) ·
[Cold profile](data/tmp/f0_fread_integration_20261120/baseline/profile.json) ·
[Warm profile](data/tmp/f0_fread_integration_20261120/warm_baseline/profile.json) ·
[Tracked raw gate](data/tmp/f0_fread_integration_20261120/deploy/raw_read/verification.json) ·
[Merge-bound raw gate](data/tmp/f0_fread_integration_20261120/merged/raw_read/verification.json) ·
[Lookup pair](data/tmp/f0_fread_integration_20261120/lookup/checkout-vs-snapshot.json) ·
[Merge-bound lookup](data/tmp/f0_fread_integration_20261120/lookup/checkout-merge.json) ·
[Published cache bindings](data/tmp/f0_fread_integration_20261120/merged/bindings.json)

With the registered cache selected, job 22025 passed both all-archive raw
replays. The maximum error was 1.20e-6 nats in both source trees, with zero
median and no unread views. Two processes reached the same bounds with all
four archives active. Publish the two smaller archives under both verified
source keys and retain ordinary compilation for a custom Inductor directory.
The 24/40 packages use the original `read_fn(model, batch)` and parameter flags.

| All-archive raw path | Wall (s) | Loader launch (s) | Model (s) | Executable and graph setup (s) | First calls (s) | Capture (s) | Host input wait (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| f0fast sources | 16.79 | 1.52 | 1.60 | 7.00 | 2.20 | 0.24 | 3.38 |
| Prospective merge sources | 12.80 | 1.85 | 1.38 | 4.22 | 1.89 | 0.17 | 1.31 |

Actual-packed steady GPU service was 3.26 and 3.24 s. Anonymous peaks were 2.71 and
2.67 GiB, down from 4.26 GiB in the original cold read. [Four-archive tracked
receipt](data/tmp/f0_fread_integration_20261120/all-f0fast/probe.json) ·
[Four-archive merge receipt](data/tmp/f0_fread_integration_20261120/all-f0fast-mergecheck/probe.json)

Before the public CLI read from the published directory, predict 12–25 s scorer
wall, .012 CPU-h vs .006 minimum, 3.0 GiB anon vs .2 GiB minimum, and 3.27 GPU-s
of steady actual-packed service. Allow a 38 s lease including startup. Compare
every value and instance slot to the cold original control.

The prospective three-way merge with trunk 2d9fdc3 also selects a different
`molstore.py` cache-builder implementation. It changes writing new fragment
records and leaves the already packed wire read intact. Verify the exact
merge-tree source binding (tree fb3ee82) as part of job 22026 before publishing
that set of hard links. The public CLI remains the first step. The additional
raw and lookup replays require about 10.2 GPU-s at observed packing and .012
CPU-h minimum. Predict 45–80 s additional wall, .05 CPU-h and 3.3 GiB anon
vs .2 GiB minimum per replay. The expanded lease limit is 135 s.

Job 22026 loaded all four published archives through the public CLI. It read
43,076 views in 16.68 s with no unread values. First calls took 2.07 s combined
versus 113.87 s cold and 13.25 s warm in the original reader. Runtime setup took
5.61 s, model setup 1.16 s, loader launch 1.14 s, observed input wait 2.61 s and
capture 0.23 s. Scoped anon peaked at 2.68 GiB. All instance slots matched the
reference, with zero median and 1.20e-6 nats maximum error. [CLI profile](data/tmp/f0_fread_integration_20261120/public/read_0.json) ·
[CLI parity](data/tmp/f0_fread_integration_20261120/public/parity.json)

The exact merge-tree aliases also passed in 22026. Raw wall was 13.92 s,
with max error 1.20e-6 nats. The 145,260-view checkout lookup took 31.67 s
against a 5.98 GPU-s static bound, with 13.55 s first calls, 0.32 s captures and
6.17 s observed host input wait. Its max error versus 21750 was 1.44e-6 nats and
its median error was zero. The combined CLI and merge verification took 86 s
scoped wall, 162 CPU-s and 2.8 GiB scoped anon peak. [Exact merge raw receipt](data/tmp/f0_fread_integration_20261120/all-current-merge/probe.json) ·
[Exact merge lookup receipt](data/tmp/f0_fread_integration_20261120/lookup/checkout-current-merge.json)

