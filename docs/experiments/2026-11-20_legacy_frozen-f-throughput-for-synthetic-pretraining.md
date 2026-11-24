---
date: 2026-11-20
line: legacy
arm: frozen-f-throughput-for-synthetic-pretraining
status: legacy
result: F synthetic-spectra prepared reader: 78,668 conditions in 54.38 s (1,447 spectra/s, 2.29x the 124.81 s A-prime baseline), ion parity within .0000153 Da, log weight .0039; Inductor item trial failed ion parity
topics: speed, forward-model, training-recipe
moved_from: ABLATIONS.md line 15050 at b2b89c7b
---
## Frozen F throughput for synthetic pretraining

The judge pretraining input needs spectra simulated over registered structures.
Start with the actual A-prime generator workload from 21453: 39,445 prior rows
and 78,668 simulated conditions, step-4737 EMA and the existing two conditions
from synth2. The previous run took 112.64 s reader wall, including 58.99 s for
the transfer, generator and result copy intervals. It used 198.51 CPU-s,
4.52 GiB scoped anon and 2.55 GiB device allocation. This replay isolates item
prediction and the ion selector from the rest of those intervals, with the
same output and a reflinked scratch store. It does not fit a judge.

Prediction before the profiling lease. Expect 105–145 s occupied and .055
CPU-h, with about 6–16 GPU-s analytic minimum for static item prediction, top-k
selection and merging at the observed bucket scale, and .015 CPU-h for binding,
registered input reads, collation and publication. Predict 5 GiB scoped anon
and 2.8 GiB device allocation. Minimum about .25 GiB host for model state,
selected arrays and bounded collation, and .8 GiB device for weights and one
active bucket. Set a 175 s lease for storage and loader variance. The final
bulk build will require a separate price and approval above 15 GPU-min.

Baseline 22037 completed in 124.81 s. CUDA events attributed 48.89 s to F item
prediction and 3.94 s to ion selection in 762 batches. The oldest bucket layout
allocates four condition slots per graph although this store supplies two.
Binding took 5.23 s, loader launch 13.52 s, wait 1.82 s and publication 17.49 s.
Scoped peak anon was 4.2 GiB. The timed item service, collation and write phases
motivate the build. The selector is a secondary target, and the preferred
batch removes matching and empty condition capacity rather than tuning CPU
worker counts around the full layout.

Before preparing the fragment binding, predict .012–.12 CPU-h depending on
committed rows found, with .004 CPU-h lookup minimum, 1.9 GiB scoped anon
(minimum .15 GiB for indices and record buffers) and zero GPU-s. Use four
workers. Any missing drawings are appended through the registered molstore,
once per distinct exact database drawing. Keep the plan in experiment scratch.

For the compact treatment, pack the two existing acquisitions per graph in a
zero-peak wire layout, reuse the bound fragments, capture the F item path and
select dense top items with original sorting on cutoff ties. Keep the original
fragment/formula capacities and source conditions. Compare the complete
39,445-row outputs. Require equal row statuses, condition and ion coverage, all
m/z within .0001 Da and max stored log weight error .006. Predict 42–95 s
occupied with 22–30 GPU-s for unchanged eager item kernels at half the padded
condition extent, against an analytic 6–16 GPU-s minimum after full compilation.
Expect .035 CPU-h vs .012 minimum, 3 GiB scoped anon vs .25 GiB, and 2.1 GiB
device vs .8 GiB. Lease limit 115 s including startup and output I/O.

The CPU binding found or appended fragments for 39,334 distinct drawings,
with 111 rows having no database graph. The 16,235 appended records took
about 794 MiB of column data in the existing shared store. Binding and build
used 79.85 CPU-s and 2.23 GiB anon. The plan is a 0.91 MiB row-to-graph and
fragment index bound to both store generations. It is scratch for this replay.
Compact parity and throughput are job 22040.

The compact candidate 22040 took 76.71 s, with 40.56 GPU-s measured around
transfer, captured item prediction and ion selection. Eighteen batches used
the original cutoff-tie selector. All row and condition states matched, but
4,448 spectra changed the saved ion set beyond .1 mDa, so this replay failed
the ion gate. An input check on the observed differing rows will decide
whether to qualify the original condition extent or change the fragment
binding. Predict .003 CPU-h vs .001 minimum, .65 GiB anon vs .1 minimum, zero
GPU work, using 24 paired drawn-record and wire comparisons.

All 24 sampled cached records and relevant wire fields matched their drawn
graph and plain-batch references, including the 12 differing rows. The check
used 12.76 CPU-s and .63 GiB anon. Restore the original condition extent for
the parity retry. The retry still uses zero peak/edge capacity and the same
cached records. It streams both existing ion layouts to a staged reflink
with only scalar metrics retained, then atomically publishes the store.
Predict 65–110 s occupied, .033 CPU-h vs .012 minimum, 3.5 GiB anon and
2.8 GiB device vs .25/.8 GiB minima. Expect 43–58 GPU-s at the original
eager item extent. Lease limit 140 s and the same ion parity gate.
The wire retry advises the registered fragment pages for each worker chunk. It
reads the same fragment rows and leaves the mapped layout in place.

The original-width wire replay 22043 passed on all 78,668 spectra. Maximum
m/z error was .0000153 Da and maximum stored log weight error .00390625, with
all finite masks and states equal. Reader wall was 82.54 s, with 49.15 GPU-s
from event intervals, 1.63 s loader launch, .85 s input wait, 23.70 s streaming
write work and 3.17 s final publication. Scoped anon was 3.89 GiB.

The independent review found a dense-selector-only rank counterexample for
effectively tied merged masses. Retain the original selector and capture only
item prediction at the proven extent. Overlap publication with the next
GPU batch using one writer and a bounded queue. Before the final pair of
replays, predict 52–80 s for the public path, .032 CPU-h vs .012 minimum,
3.9 GiB scoped anon vs .25, and 3.3 GiB device vs .8. The optional compilation
trial is a build-choice gate for bulk runs. Lower only item prediction at
those same extents and preserve the selector. Estimate an additional
70–175 s occupied, .055 CPU-h vs .012, with 6–16 GPU-s analytic floor after
lowering and 4.4 GiB scoped anon vs .35 minimum, and peak device 3.5 GiB.
Lease limit 280 s for both replays, including cold lowers and publication.
The existing full ion parity bound stays in force.

The released prepared reader in 22047 wrote 78,668 conditions in 54.38 s
(1,447 spectra/s, 2.29× the A′ baseline). Binding was .55 s, loader launch
.87 s, model setup .88 s and input wait .89 s. Transfer, item replay and
selection measured 45.75 s in CUDA event intervals. The writer did 11.79 s
of work with 5.10 s exposed wait, and final output assembly took .09 s before
the atomic rename. The writer and CUDA times overlap. Scoped anon was
3.92 GiB, device allocation 3.05 GiB and CPU time 84.29 s. The binding phase
on CPU is separate. At this shape mix, one million conditions would occupy
about 690 GPU-s by wall-time extrapolation, excluding the fragment binding
and any cold-storage penalty.

The final on-disk outputs matched row and condition metadata and finite
masks. All ion sets matched within .0000153 Da and corresponding stored log
weights within .00390625. Of the 78,668 conditions, 78,667 also matched m/z
position by position within .1 mDa. One pair with identical stored log weight
swapped slots 50–51 (zero-based) at prior row 8342018, condition 1. See
`data/tmp/f0_fsynth_20261120/overlap/{fsynth.json,parity.json}`.

The optional Inductor item trial in the same lease took 115.04 s cold and
changed 31,876 spectra beyond the .1 mDa gate. p99 absolute log weight
difference among mass-sorted slots was 2.5625, including changed ions. The
lease exited on that trial's parity assertion. The public reader uses graph
capture of eager item prediction and the original ion selector. The service
interval still occupies 45.75 s of the scorer's 54.38 s, and the analytic
floor has yet to be demonstrated.

Receipts in `data/tmp/f0_fsynth_20261120`: `baseline/profile.json`,
`prepare.json`, `input-check.json`, and `{compact,wire,overlap,compiled}/{fsynth.json,parity.json}`.

