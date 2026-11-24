---
date: 2026-11-20
line: legacy
arm: w1-submission-stage-2-forward-cache-qualification
status: legacy
result: Pipefast 40-query issued-list gate: wall 462 -> 272 s, CPU 890 -> 431 s; restored compiler archive cut first forward 14.36 -> 3.25 s but changed 31 ordered lists and failed the issued-list gate, discarded
topics: speed, kaggle-serving, compute-infra
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19260 at b2b89c7b
---
### W1 submission · Stage-2 forward cache qualification (2026-11-20)

Use the frozen .510 path and 40 ordered queries from the complete
Pipefast profile (122 acquisitions). Its issued-list gate already
qualified the graph and guided-selection optimization, with a warm
writer cache and prebuilt analog indexes. Across that comparison,
wall fell from 462 to 272 s, CPU from 890 to 431 s, and peak anon
from 7.2 to 6.8 GiB. The measured gains apply to this local workload.

| Optimized stage | Wall-s |
| --- | ---: |
| Catalogue retrieval, initial edits and merge | 23.49 |
| Initial inverse and library features | 60.57 |
| Initial analog search and features, prebuilt indexes | 19.34 |
| Initial and guided rankers | 76.86 |
| Guided seed selection | 10.72 |
| Guided inverse, library and analog features | 9.39 |
| Stage-2 forward, peak readout and ranker | 24.19 |
| Writer seam including ranking exchange | 26.69 |
| Final answer selection and CSV write | .03 |

Ranker timings here are on the profiler's one-thread configuration.
Initial and guided inverse model loads took .67 and .33 s, and writer
load 1.97 s, within their respective rows. Inverse projections alone
have a 1.53 s tensor-throughput floor across both passes. Stage-2
forward spent .795 kernel-s and .186 copy-s in 22.02 wall-s on
20,000 shortlist entries and at most 61,000 graph/scan slots. That
gives the observed packed device service budget for isolating the
forward overhead. It excludes collation, cache restore and I/O.

[Full profiler](scripts/pipefast/benchmark.py) ·
[Baseline stages](data/tmp/pipefast_20261120/baseline/stages.jsonl) ·
[Optimized stages](data/tmp/pipefast_20261120/optimized/stages.jsonl) ·
[Issued-list parity](data/tmp/pipefast_20261120/parity.json)

The cold forward stage in 22103 took 27.28 s. The first forward cost
14.36 s, capture .19 s, input wait 8.68 s, plan 2.30 s, model load .15 s,
store binding .29 s and peak publication .021 s. There were 20 actual
batches from 17 planned and .733 s of steady forward intervals. It wrote
13,767,630 density bytes, used 61.64 CPU-s, 2.15 GiB anon and 4.01 GiB
device. Archived forward-only scores from an earlier process differ
by up to .06421 likelihood and .002586 explained. This is a discrepancy
across runs of the frozen code, not a deployable numerical gate.

Before testing early restore, export an archive using the same fixture
and the preceding job's warm cache, then load it in a fresh process
with an empty cache directory before importing the scorer. Expect
a combined 25–65 s wall, 1.96 GPU-s lower bound at the same packed
shape, .025 CPU-h versus .008 and 2.5 GiB peak anon versus .65, with
4.2 GiB device versus .8. Lease 90 s. Compare the two same-source
arms and the cold receipt on all likelihood and explanation slots,
density payload, and peak offsets and masks. No serving archive
promotion before a final issued-list check.

Job 22105 exported a 23,806,148-byte compiler archive. Warm first forward
was 2.68 s and restored first forward 3.25 s from empty disk versus
14.36 s cold. Restored stage wall was 7.53 s, warm 18.38 s, with 2.34
versus 11.96 s observed input wait. These loader timings also reflect
host conditions. All 20,000 keys, offset tables, descriptors and weight
arrays match. Cold/restored maxima are .009345 likelihood and .000735
explained; some float16 densities differ. Same-source warm and restored
also differ. Compare final submission bytes rather than adopting a
per-feature tolerance from these discrepancies.

Before queuing the full issued-list replay, use the archived optimized
W1 runtime and sample, the actual W1 writer entry point with the early
restore option, and a distinct scratch output and cache directory.
Preserve the model files, candidate budgets, provenance and 40 ordered
queries. Compare against the archived optimized submission bytes. Price
220–540 s wall, 45–125 GPU-s of model service, .15–.32 CPU-h vs .055
minimum, 7.5 GiB scoped anon vs about 1.9 GiB for live indices and buffers,
and up to 10.4 GiB device vs roughly 4 GiB for active shapes. Lease 650 s
with six workers on eight pinned cores. Measure the local fixture. An
RTX 5090 archive and sample shape do not establish T4 compiler reuse.

Job 22111 restored the archive and completed all 40 queries through the
writer. The wrapper took 365 s, 562 CPU-s and 6.6 GiB peak anon. It
built the two analog indexes in 103 s. Stage-2 forward took 23 s and
created new FX cache entries despite the restored archive. The output
differs from the historical fixture on 31 ordered lists. The pre-writer
ranker had the same 640,566 candidate keys, with 3,280 score differences.
One pre-forward shortlist key and the writer proposals also changed.
This replay does not
isolate the compiler archive from differences between the historical
profiling harness and the checkout launcher.

For a paired checkout control, repeat 22111 with the same runtime,
thread settings and models and a fresh compiler directory. Reuse its
1.9 GiB analog search index (identical corpus and build flags) to avoid
rebuilding the index. Expect 230–340 s wall, 45–125 GPU-s of model
service, .12–.24 CPU-h versus .055 minimum, and 7.5 GiB scoped anon
versus 1.9 GiB. Lease 400 s. Save a scratch compiler export from the
actual checkout path to determine whether the isolated archive missed
the serving cache keys. Compare its issued lists directly with 22111.

The paired checkout control (22125) completed in 286 s, 455 CPU-s and
6.6 GiB peak anon. Analog search and features took 15 s using the
existing index versus 103 s when the earlier run built it. The
1,000 analog output rows match exactly, including similarity and
source row. This interval includes both search and feature
calculation. Pipefast's signed entropy projection mount (c6ac23e)
addresses the index build separately.

Both checkout runs used the same 20,000 Stage-2 keys, peak offsets
and order, and the same 640,566 ranker keys. Stage-2 forward logged
27 s in the control and 23 s in the restore run. The isolated archive's
only FX key was absent from the fresh control cache. The two checkout
runs had 1,724 different rank scores and five different ordered
submission lists. The paired run varied compiler and index residency,
so it cannot establish the source of the score differences. The
archive failed the issued-list gate and was discarded. The production
launcher keeps its existing compilation path. The isolated timing is
for the RTX 5090 fixture and gives no Kaggle/T4 deployment result.

[Isolated profiler](data/tmp/f0_kaggle_forward_20261120/measure_forward.py) ·
[Cold profile](data/tmp/f0_kaggle_forward_20261120/cold/profile.json) ·
[Warm profile](data/tmp/f0_kaggle_forward_20261120/warm/profile.json) ·
[Restored profile](data/tmp/f0_kaggle_forward_20261120/restored/profile.json) ·
[Checkout stages and keyed comparison](data/tmp/f0_kaggle_forward_20261120/checkout-stages.json) ·
[Historical fixture gate](data/tmp/f0_kaggle_forward_20261120/issued/parity.json) ·
[Paired checkout gate](data/tmp/f0_kaggle_forward_20261120/control/parity.json) ·
[Experiment launcher diff](data/tmp/f0_kaggle_forward_20261120/qualification-prototype.diff)
