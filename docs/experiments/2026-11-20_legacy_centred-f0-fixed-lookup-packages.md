---
date: 2026-11-20
line: legacy
arm: centred-f0-fixed-lookup-packages
status: legacy
result: fixed-capacity lookup archives for centred f0: 395,895 frontier reads in 27.35 s scorer wall, max error 1.91e-6 nats vs 21840; raw wire replay failed parity (p99 .0085 nats); full cache priced ~242-264 GPU-s
topics: speed, compute-infra
moved_from: ABLATIONS.md line 15172 at b2b89c7b
---
## Centred-f0 fixed lookup packages

Job 21840 subsequently completed on the original lookup-with-compile reader.
It read all 395,895 calls in 135.62 s scorer wall (141 s queue wall), with
.00039846 median and .00142408 maximum absolute error on six independent
archive controls. Its first two calls per bucket totalled 100.07 s including
compile and capture. The retained frontier includes 93,224 drawings and
8,582 distinct scans. The loader used 727/586/140/81 batches from
404/360/120/57 prepared chunks.

Before queueing the raw treatment, replay exactly that frontier and compare
every slot's coverage and score against 21840, plus the original six
archive controls. Require .001 median and .006 max for both comparisons and
all four raw packages, with no fallback or missing scores. The raw wire
carries acquisition data inline, so neither the 395,895 output slots nor the
8,582 distinct scans specialize the model package. The full 4,684,030-call
cache can use the same shapes, with runtime to price from the frontier
rather than another read of the complete cache. Predict 38–85 s scorer
wall with 22–36 GPU-s at observed packing and about 14.6 GPU-s as the
frontier static lower bound from the existing timings. Budget .055 CPU-h
vs .015 minimum for exact graph gathering, matching and packing, 3.3 GiB
scoped anon vs .35 GiB for a bounded queue and live model inputs, and
1.6 GiB GPU vs 1.1 GiB for weights and active buffers. Lease limit 115 s
including imports and storage variance. Read registered prepared inputs
through symlinks and write only the treatment output to scratch.

The raw replay 22054 used all four archives, read all slots in 27.71 s
(31 s queue wall), and passed its six archive controls (median .00072134,
max .00215292). It failed the comparison with all 395,895 cached lookup
scores. Median error was .00056076, p99 .00851084 and max .04624259 nats.
9,604 scores exceeded .006, across all shapes. Raw wire parity against a
raw baseline does not establish equivalence to the cached acquisitions
used for this ledger.

Before queueing the lookup control, reuse the exact saved acquisition
tensors with 21840's 11,666-row padded extent, output slot count and scan
pack, through the pinned snapshot model and original compile backend.
Expect 32–55 s scorer wall with FX hits, or 120–160 s with misses.
The arithmetic floor and actual packing are those of the raw comparison.
Budget .07 CPU-h worst case vs .015 minimum, 3.4 GiB scoped anon vs
.35 minimum, and 2.8 GiB GPU vs 1.1 GiB. Lease limit 185 s. All-slot
and archive-control tolerances stay fixed.

The lookup control 22057 matched all 395,895 slots with zero median error,
1.91e-6 nats maximum, and 386,960 bit-identical values. The six independent
controls also passed. It took 105.50 s scorer wall, of which 81.11 s was
first calls for four FX misses. Scoped CPU was 159.95 s, anon 2.91 GiB and
device allocation peaked at 1.28 GiB.

Before queueing the fixed-capacity package trial, preserve the lookup
reader's exact Values modules, wire and checkpoint binding. Archive its
Dynamo forward with external model and slot tensors. Allocate a static
4,684,031-entry slot tensor including the sentinel and 11,666 acquisition
rows, enough for the native frontier and full inventory. Use the saved
acquisition table values and repeat all parity controls in a fresh process.
Predict 75–150 s to lower and serialize, .052 CPU-h versus .02 minimum,
2.5 GiB scoped anon vs .3 minimum and 1.6 GiB device vs .2; analytic device
work below 1 GPU-s for examples and probes. Predict 28–60 s for the paired
reader, .025 CPU-h vs .015, 3.4 GiB anon vs .35 and 1.7 GiB device vs 1.15,
with 22–30 GPU-s expected actual packing. Lease 235 s for both including
setup and I/O variance. Require all four packages to load and all scores
and controls to pass before using the result for cache admission.

Job 22060 built four fixed-capacity lookup archives in 72.43 s. The
fresh process read all 395,895 frontier views in 27.71 s, with 386,989
bit-identical scores, zero median, 2.38e-7 p99 and 2.03e-6 maximum absolute
error versus 21840. All six archive controls again passed with .00142408
maximum. First calls totalled 1.45 s, graph and archive setup was 2.45 s,
and loader wait was 2.55 s. Actual packed device service was about 21.55 s.
Scoped anon and device allocation peaked at 2.72 and 1.32 GiB.

The keyed production replay uses those same files with the new fixed
lookup reader, archives bound to the step-4737 snapshot source, the stock
wire layout, tensor table capacities, Torch threads and device/software ABI.
Before queueing, predict 26–50 s scorer wall, about 21.55 GPU-s at observed
packing vs 14.6 s floor, .044 CPU-h vs .015 minimum including paired
comparison, 2.9 GiB anon vs .35 and 1.4 GiB device vs 1.15. Lease 75 s.
Gate all four archives, physical slots and independently archived controls
before publication. Full permanent cache generation is outside this lease.

The price projects measured per-shape average service onto the full graph
and view census, using the frontier's observed-to-floor batch ratio in
each bucket. The original 4,684,030 misses price at 264 GPU-s of packed
service. The newer inventory already subtracts 395,889 completed frontier
reads and leaves 4,288,141 misses, about 242 GPU-s at the same packing ratios.
Expected reservation for the original inventory is 300–620 s after CPU
preparation, using the measured overlap and allowing for colder fragment
pages and publication. That is 7,550–15,600 views/s. It is an extrapolation
from the frontier. Full-store fragment binding, coverage and colder I/O
remain unmeasured. The archived capacity is 4,684,030 active views including
any replay controls, and 11,666 acquisition rows. The current remainder
and controls fit. Partition a ledger if its active view count including
controls exceeds the capacity.

[Rejected raw replay](data/tmp/f0_centre_raw_20261120/verification.json) ·
[Exact lookup control](data/tmp/f0_centre_raw_20261120/lookup/verification.json) ·
[Fixed archive build](data/tmp/f0_centre_raw_20261120/fixed/build.json) ·
[Fixed archive replay](data/tmp/f0_centre_raw_20261120/fixed/verification.json) ·
[Remaining request census](data/tmp/f0_centre_20261119/aggregate_audit.json)

Job 22069 passed through the tracked opt-in reader and published all four
source-keyed archives. It completed 395,895 reads in 27.35 s scorer wall,
30 s queue wall, with no unread views, zero median and 1.91e-6 nats maximum
error against 21840. The six archive controls had .00142408 maximum error.
Scoped CPU was 81.34 s, anon 3.19 GiB and device peak 1.33 GiB. Archive
names and exact capacity are in the
[production receipt](data/tmp/f0_centre_raw_20261120/production/verify.json).

