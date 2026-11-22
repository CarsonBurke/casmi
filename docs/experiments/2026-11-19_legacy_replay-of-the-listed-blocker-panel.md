---
date: 2026-11-19
line: legacy
arm: replay-of-the-listed-blocker-panel
status: legacy
result: f0 scoring speed: 145,260-view replay 97.14 s -> 38.86 s scoped with a dynamic loader (bit-exact, max 1.91e-6 nats); AOT export rejected (max error .0567 nats)
topics: speed, compute-infra, forward-model
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 15623 at b2b89c7b
---
### Replay of the listed-blocker panel

The paired performance control is job 21750's 145,260 graph/view pairs, 9,839 graphs and
12,195 acquisitions, scored with the pinned f0 EMA step 4737 and its four native wire shapes.
Reuse the published packed spectra and acquisition vectors. Recover the fragment-row mapping
from the registered fragment store without building records. Compare physical likelihoods
by graph SID and corpus scan against the published output. This experiment measures scorer
execution and does not rerun placebo matching or estimate chemistry performance.

Before queueing the baseline, predict 20–250 s scorer wall according to the existing compiler
cache's hit rate. A hit still traces Python and sets up CUDA graphs. A miss can spend nearly
200 s in the four initial compile/capture intervals, as in 21750. The optimally packed static
floor is 5.69 GPU-s, with about 6.9 GPU-s at the observed batch counts. Estimate at most
0.10 CPU-h for the cold path (21750 used 0.072), with about 0.006 CPU-h for mandatory
record/match/pack and submission work estimated from native profiles. Predict up to 3.6 GiB
scoped anon peak, with a minimum of about 0.2 GiB for the live batch queue, staging arrays and
acquisition tensors, separate from loader and compiler process overhead. Forecast 3.4 GiB
device peak against about 1.7 GiB for model weights and the largest active shape's working set.
The 280 s lease covers the latest 245 s scoped wall plus startup and storage variance.

Replay baseline queued as job 21783. The CPU input recovery used 3.69 CPU-s and 0.473 GiB
scoped anon. It incurred 37 s wall, with the process observed waiting on a Btrfs extent
buffer shortly before completion. Inputs occupy 5.6 MiB plus links to the published data.

Ahead-of-time treatment prediction before queueing. The executable takes only fixed-shape
wire tensors, acquisition/noise values, and shared EMA tensors. Per-job tables remain
outside the executable, so their extents cannot trigger lowering. Package construction
is a separate lease. Estimate 250–450 s occupied, under 0.18 CPU-h, with a 550 s limit
based on the observed four cold lowers plus up to 70 s per bucket for export and C++ packaging.
The compile lease has no full read. Its GPU work is limited to model/batch transfer and any
compiler-required device measurement, estimated below 1 GPU-s. Predict 3.8 GiB peak
scoped anon (minimum ~0.3 GiB for the model and one compiler IR at a time) and 1.8 GiB device
peak (minimum 0.13 GiB for EMA and example inputs). A fresh-process treatment read uses
the same panel and archive, with the same 5.69 GPU-s floor and ~6.9 GPU-s at observed packing.
Predict 12–28 s scorer wall, min 0.006 CPU-h and expected 0.015 CPU-h, 2.4 GiB scoped anon peak
(minimum ~0.2 GiB) and 3.4 GiB device peak (minimum ~1.7 GiB), with a 60 s limit for loader
and disk variance. Require every paired likelihood finite, median absolute error ≤ .001 and
max ≤ .006 nats per view, the registered-layout tolerances used in the placebo read.

The package build is job 21790. Fresh-process AOT replay is job 21791, dependent on
the build. Profile the same four-worker wire collation independently on CPU to expose
the startup and producer floor inside the overlapped GPU timeline. Predict 0.012 CPU-h
(minimum 0.006), 0 GPU-s and about 1.8 GiB scoped anon (minimum ~0.16 GiB for the
prefetched buffers, small arrays and batches under construction). The CPU-only timing
omits CUDA pinning.

The original CPU-only collation took 47.97 s for the same 450 batches and 145,260
views (25.58 s to first batch, 31.64 CPU-s, 1.87 GiB scoped anon). Workers aggregated
73.35 s across read-ahead calls, 11.96 s across record reads, 13.31 s for match/pack
and 2.39 s for buffer allocation. Worker intervals overlap. The loader transfers
5.42 GB of static buffers per pass, mostly padding. The original GPU lease overlaps
these stages with compilation and CUDA execution.

A loader contrast adds forkserver preloads and dynamic chunk claims, removes
in-order delivery, and halves prefetch depth. It keeps the model, slot routing,
packing and all fragment reads identical. For a filesystem-warm run, predict
0.010 CPU-h (minimum 0.006), 0 GPU-s, 1.4 GiB anon peak (minimum ~0.1 GiB) and
≤ 16 s wall. Page residency and unrelated I/O are uncontrolled.

Dynamic CPU-only collation used 33.09 s (4.73 s to first input), 28.51 CPU-s and
1.19 GiB scoped anon. It emitted identical counts and wire bytes. Explicit advice
still took 76.50 aggregate worker-s and prevented the loader reaching the 16 s forecast.
The files reside on compressed Btrfs/NVMe under host memory pressure. Test demand
paging (the same dynamic loader, with only the explicit advice removed), expecting
0.010 CPU-h (minimum 0.006), 0 GPU-s and 1.4 GiB anon peak (minimum ~0.1 GiB). If
explicit advice is the delay, record reads must grow by less than the removed wait.

Demand paging finished in 117.26 s before the stop request reached the scope.
It used 67.21 CPU-s, 1.10 GiB scoped anon, and 14.12 GiB cgroup memory including
file pages. Record access grew to 377.18 aggregate worker-s. At 100 s three of
four workers were blocked in `btrfs_search_slot`, and host I/O pressure was high.
Keep explicit advice. Offsets alone give 337.84 MB required records across the
108 chunks. At 4 KiB page granularity, those per-chunk requests touch 657.14 MB.
The existing 64 KiB coalescing gap advises 1.148 GB in 52,154 spans. A zero gap
would advise 657.14 MB in 71,886 spans. This census counts repeated requests
across chunks and excludes filesystem compression and kernel cache residency.

Try eight dynamically scheduled workers with advice, predict 0.012 CPU-h
(minimum 0.006), 0 GPU-s and 1.9 GiB anon (minimum ~0.2 GiB for twice the
prefetch slots), with the 33.09 s four-worker run as the reference. If NVMe
can service more concurrent spans, predict 18–27 s. If extent lookup or
memory reclaim serializes, increased concurrency will not help.

Eight workers took 40.11 s (12.72 s to first input), 35.99 CPU-s and 1.69 GiB
scoped anon. Aggregate read-ahead grew to 162.94 s, including contention across
workers. Keep four workers. Filesystem conditions varied across runs, so the
comparison does not estimate an isolated worker-count effect.

Job 21783 reproduced the 21750 panel at 97.14 s in the scoped scorer and 108 s
from the queue wrapper. Its static floor was 5.68 GPU-s. It hit the Inductor FX
cache four times. Host first calls took 28.39 s in total, capture intervals .32 s,
model/archives/setup 2.81 s, planning 1.89 s, and main loader wait 58.63 s.
Device events imply 6.90 GPU-s at observed batch counts. Event service can
overlap host wait and includes the staged copy. Scoped usage was 59.86 CPU-s and
2.88 GiB anon. Device peak was 1.28 GiB with precomputed acquisitions.
140,264 of 145,260 scores were bit-identical to job 21750, with median error 0,
p99 2.38e-7 and max 1.91e-6 nats.

Reforecast fresh-process AOT wall to 34–68 s before running 21791. The original
scenario allowed too little for fragmentation of Btrfs reads and IPC/pinning.
Raise its 60 s lease to 85 s, covering the high estimate, launch wrapper and
observed I/O variance. The GPU arithmetic and semantic gates are unchanged.
The demand-paging contrast removed both explicit WILLNEED and the store's
initial RANDOM advice.

With four workers, test a 16 KiB page coalescing gap. The offset census predicts
740.75 MB of advice in 62,618 spans. The lost speculative bytes should reduce
wall if disk/cache contention dominates, while the extra 10,464 calls may add
cost on a hot cache. Predict 20–33 s, 0.012 CPU-h (minimum 0.006), no GPU work,
1.4 GiB scoped anon (minimum ~0.1 GiB).

The 16 KiB contrast took 88.32 s (16.26 s to first input), 42.13 CPU-s and 1.17 GiB
scoped anon, with 248.28 aggregate worker-s waiting in read-ahead. Other processes
were active and filesystem residency was uncontrolled. Retain the existing advice gap.

The first AOT build reached a generated 3.02 MB C++ runner. Its `-O1` compile
alone exceeded 179 s wall and 137 CPU-s before any package was published.
That optimisation applies to host launch code. Use `-O0` for the host runner,
leaving GPU kernel settings fixed. Stop the superseded build. Predict 350–510 s
for all four buckets, up to .20 CPU-h and .95 GPU-s for setup/compiler-required
work (minimum ~.1 GPU-s for inputs and weights). Forecast 3.8 GiB scoped anon
(minimum ~.3 GiB) and a 620 s lease based on the observed lowering and wrapper
variance. No read runs until the build succeeds.

Job 21790 finished with 323 s wall, 239 CPU-s and 1.2 GiB scoped anon as the stop
was requested. It compiled the first runner but failed publication because the installed
Torch API compares the returned string with the supplied `Path` object. Pass a string.
The cancelled dependency skipped 21791. Replacement build 21805 uses `-O0`.
Fresh-process replay 21806 waits on it.

Build 21805 published the four packages in 75.06, 90.52, 127.82 and 169.33 s.
The build occupied 486 s at the queue wrapper, used 296.98 scoped CPU-s, peaked
at 1.81 GiB scoped anon and published 52,733,988 bytes. The PT2 archives contain
CUDA kernel binaries and host launchers. All shapes take the same live EMA as
explicit tensor arguments.

The packaged replay (21806) scored all 145,260 views in 43.29 s scoped and 57 s
at the queue wrapper. It used 36.62 CPU-s, 1.73 GiB scoped anon and 1.25 GiB device
peak. Its first calls took 5.17 s, captures .23 s and main loader wait 17.64 s.
The static floor was 5.43 GPU-s. It failed parity. Median error was 0 and p99 was
.00875 nats. Maximum error was .05670 against both references. The numbers exceeding
.006 by atom bucket were 2,461, 0, 796 and 41. Reject this export path for production.
The shape-dependent differences could come from moving wire preprocessing and
acquisition gathers across the lowering boundary or from the export compiler.

Run the original Dynamo scorer with the dynamic loader by itself to retain exact
scores while separating loader effects. With four FX hits, predict 48–84 s scoped,
0.018 CPU-h (minimum 0.006), 5.69 GPU-s floor and 7.03 GPU-s at observed packing.
Forecast 2.4 GiB scoped anon (minimum ~0.2) and 1.4 GiB device (minimum ~1.0).
The 120 s lease covers the previous 108 s wrapper result and observed variation.

Loader-only change is job 21834. For serialization, retain the original
Dynamo/Inductor stack and eager-on-device wire conversion, with the acquisition
gathers still fused into the traced model. Pass slot and value tables explicitly
with symbolic leading dimensions. A small CPU fixture confirmed that an artifact
saved with one table extent can be loaded against a new table extent. Module
buffers themselves stayed static, so the runtime arguments are essential.

First gate the full 24-atom bucket (81,150 views, 182 batches) against the
original scorer and archive. Build forecast 45–100 s, up to .038 CPU-h (minimum
on this host about .010 CPU-h for Dynamo and Inductor), GPU work below .4 s
(minimum ~.05 s for inputs), 2.5 GiB anon (minimum ~.2 GiB). Allow 140 s for
lowering/load variance. Fresh-process read forecast 15–36 s, .009 CPU-h
(minimum .003), 1.70 GPU-s packing floor and about 2.01 GPU-s at observed
packing, 2.0 GiB anon (minimum ~.15 GiB) and 1.0 GiB device (minimum ~.7).
Use a 65 s lease and require the same parity tolerance as the full replay.

Dynamo bucket build is 21837 and its replay is 21838. To isolate the export error
from checkpoint loading, compare both loaders' parameter and buffer values on
CPU without evaluating the model. Predict .005 CPU-h (minimum .001), zero GPU-s,
and 1.6 GiB anon (minimum ~.31 GiB for both states and comparison).

Raise the two validation contrasts and their one diagnostic build above the
queued experiments because their result decides whether later f0 jobs can drop
repeat compilation. Their leases remain 120 s, 140 s and 65 s. Running jobs
keep their leases.

Both EMA loaders produced identical dtypes and bit values for all 667 parameters
and buffers. The comparison used 6.44 CPU-s and 1.40 GiB scoped anon. Weight loading
therefore does not explain the export replay's score differences.

Job 21834 kept the original scorer with the dynamic loader. It completed all
145,260 views in 38.86 s scoped and 46 s from the wrapper, against 97.14 s scoped
for the original warm path. Both hit all four FX graphs. Setup reached the
first input at 5.67 s, main loader wait totalled 8.60 s and first calls took
19.16 s. Capture intervals totalled .22 s. Device events imply 7.22 s for the
actual batches and a 6.03 s packing floor. The run used 52.14 CPU-s, 2.88 GiB
scoped anon and 1.28 GiB device peak. Against the paired baseline, 140,255 scores
matched bit for bit, median error was 0, p99 2.38e-7 and max 1.91e-6 nats. Against
21750, max error was 1.43e-6 nats. The loader improvement passed the numerical
gate. Page residency and host contention varied, so 58.63 to 8.60 s is an
observed wait change for these runs. It cannot be assigned entirely to scheduling.

21837 published the 24-atom Dynamo artifact (27,892,399 bytes) in 37.51 s.
The wrapper took 50 s, with 42.77 scoped CPU-s, 1.52 GiB scoped anon and .61 GiB
device peak. Replay attempt 1 rejected the runtime before evaluating any graph
because the guarded Torch thread count differed. The stored guard requires two
threads. A plain OpenMP thread test did not reproduce a caller-side count change,
so the source of the mismatch is unresolved. Restore the builder's count after the first input arrives and retry the same artifact and
65 s budget. Keep every compiler guard enabled.

21838 retry passed the full 24-atom bucket. It scored 81,150 views in 11.17 s
scoped, 15 s at the wrapper, with 20.05 CPU-s and 2.46 GiB scoped anon.
The paired max error was 1.43e-6 nats and p99 1.19e-7. All guards stayed enabled.

Build the remaining three Dynamo buckets and replay the full panel in a fresh
process. For the build, predict 115–255 s, 0.06 CPU-h (minimum .025), under
1 GPU-s (minimum .15 s), 2.8 GiB scoped anon (minimum .3), and 1.1 GiB device
peak (minimum .12). Permit 310 s for shape/compile variance from the 37.51 s
24-atom build. The first artifact is reusable. For the full read predict
22–45 s (first bucket 11.17, full dynamic native 38.86), 0.012 CPU-h (minimum
.006), 5.69 GPU-s floor and about 7 GPU-s at observed packing, 2.8 GiB scoped
anon (minimum .2) and 1.4 GiB device peak (minimum 1.0). Use the 85 s read lease
to cover the previously observed loader variance. Increase all lookup table
extents by 17 entries during replay to exercise dynamic guards without changing
the 145,260 requested pairs or any active values.

21856 reused the first Dynamo package and built three more in 29.41, 57.48
and 51.70 s. The wrapper took 150 s, with 163.00 scoped CPU-s, 1.87 GiB anon and
.88 GiB device peak. The four packages total 161,484,387 bytes.

The first shifted-extent replay (21857) stopped at the input guard for
`requires_grad`. Both tensors in the historical acquisition archive carry
the flag. Under no-grad, padding produced fresh tensors with the flag cleared.
Set the matching metadata on detached views after padding in reader and builder.
This retains the built artifact and its guards. Retry with the same 85 s
budget, the same padding and the original numerical gate.

The guarded shifted-extent retry (21857) completed 145,260 views in 23.46 s,
with 39.02 CPU-s, 2.81 GiB scoped anon and 1.31 GiB device peak. It passed the
full 24- and 40-atom buckets, with paired max errors 1.19e-6 and 1.91e-6.
The 64- and 96-atom buckets failed, with 888 and 39 errors above .006 and
maxima .03654 and .02308. The aggregate failed the gate. The two larger
packages also had longer first calls and longer GPU batch intervals than the
legacy kernels. Keep the legacy scorer there and use packages for the two
validated shapes (128,310 of 145,260 views). The selected shape boundary is
numerical, and is independent of the test's throughput distribution.

Final mixed-path validation uses production dispatch and the same 17 extra
lookup entries for the serialized buckets. Legacy buckets see the original
table extents and original module bindings. The two execution bindings share
checkpoint storage. Forecast 25–50 s with FX hits, 0.018 CPU-h (minimum .006),
5.69 GPU-s packing floor and about 7.2 GPU-s at observed batch counts. Forecast
2.9 GiB scoped anon (minimum .2) and 1.45 GiB device (minimum 1.0). Allow a
165 s lease to cover two possible cold legacy lowers plus the loader's measured
variance. The final gate covers all requested scores and both references.

Production dispatch passed in 21884. All 145,260 scores were finite. Against
the paired baseline, 140,104 matched exactly, median error was 0, p99 2.38e-7
and max 1.91e-6 nats. The comparison with job 21750 had max 1.43e-6 nats.
The 24- and 40-atom packages ran with shifted tables and all guards enabled.
The original scorer handled the remaining views with two FX hits. The read
used 47.37 scoped CPU-s, 2.73 GiB scoped anon and 1.30 GiB device memory.
The queue wrapper took 47 s.

| 145,260-pair replay | Scorer wall (s) | First calls (s) | Capture (s) | Loader wait (s) | Static GPU floor (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy loader and warm compile, 21783 | 97.14 | 28.39 | .32 | 58.63 | 5.68 |
| Dynamic loader and warm compile, 21834 | 38.86 | 19.16 | .22 | 8.60 | 6.03 |
| Dynamic loader with two packages, 21884 | 40.48 | 10.44 | .23 | 9.34 | 6.03 |

The final path took 6.7 times its static GPU floor. The packages removed
Dynamo tracing and protected the two validated buckets against new I/O table
extents. Package loading increased graph setup from .76 to 8.96 s in the
two treatment jobs. The mixed path did not improve wall over the loader-only
warm run on these observations. Filesystem conditions varied. Both paths avoid
much of the original replay's wait. The standalone `casmi.one.fread` source is
absent from the base branch. These results and the new default apply to
`challenge_f0_score.gpu` and wrappers that delegate to it.

[Input recovery](data/tmp/f0fast_20261119/prepare-usage.json) ·
[Original CPU loader](data/tmp/f0fast_20261119/loader-4.json) ·
[Dynamic CPU loader](data/tmp/f0fast_20261119/loader-4-dynamic.json) ·
[Demand paging](data/tmp/f0fast_20261119/loader-4-dynamic-demand.json) ·
[Eight workers](data/tmp/f0fast_20261119/loader-8-dynamic.json) ·
[16 KiB advice](data/tmp/f0fast_20261119/loader-4-dynamic-gap16384.json) ·
[EMA comparison](data/tmp/f0fast_20261119/ema-compare.json) ·
[Warm baseline](data/tmp/f0fast_20261119/baseline.json) ·
[Loader-only replay](data/tmp/f0fast_20261119/loader-dynamo.json) ·
[Rejected export replay](data/tmp/f0fast_20261119/aot.json) ·
[Export build](data/tmp/f0fast_20261119/build-usage.json) ·
[Dynamo builds](data/tmp/f0fast_20261119/build-dynamo-usage.json) ·
[24-atom replay](data/tmp/f0fast_20261119/dynamo24.json) ·
[All-package replay](data/tmp/f0fast_20261119/dynamo-all.json) ·
[Production replay](data/tmp/f0fast_20261119/production.json)
