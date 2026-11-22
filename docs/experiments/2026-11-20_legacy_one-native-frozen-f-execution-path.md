---
date: 2026-11-20
line: legacy
arm: one-native-frozen-f-execution-path
status: legacy
result: native frozen F path: 145,260 views scored in 73.72 s cold (63.31 s in first calls), max error 1.31e-6 nat; static lookup archives cut first calls to 1.40 s, 13.07 s scorer wall; public raw reader 9.74 s vs 9.62 s
topics: speed, kaggle-serving, forward-model
moved_from: ABLATIONS.md line 18077 at b2b89c7b
---
## One native frozen F execution path

Use the 145,260 physical graph/view pairs from 21750 with their archived
packed acquisitions and registered fragments. Recreate input arrays only.
Before queueing, expect preparation .001 CPU-h vs .0004 minimum, .7 GiB
anon vs .2 and no GPU. For the checkout lookup reader expect 19–45 s wall
with FX hits or up to 120 s cold, .035 CPU-h warm vs .006 minimum, 3.2 GiB
anon vs .2 and 1.4 GiB GPU vs 1.1. The graph/view floor is 5.69 GPU-s and
observed packing needs about 7 GPU-s. Record model and package setup, first
calls, collation, H2D events and device launch gaps. Lease 150 s with the
current allocator override. Require 145,260 finite views and the .001
median and .006 max archived tolerance.

CPU preparation took 1.24 CPU-s and .51 GiB anon. The first profiler
attempt shadowed the Python profile module with its scratch filename and
exited before scoring. The renamed retry 22092 scored all 145,260 views
in 73.72 s with 1.31e-6 nats maximum error. Three FX misses made the
four first calls cost 63.31 s; package and graph setup cost 1.28 s, model
load .68 s, capture .20 s and observed loader wait 2.49 s. Worker
matching/packing took 9.45 CPU-wall seconds summed across four workers,
record extraction 2.70 s and read-ahead 5.43 s. Across 450 batches H2D
was .128 s on the copy stream, steady replay intervals were 6.55 s and
steady inter-batch gaps on the main stream .66 s. These intervals overlap
host activity. Scoped CPU was 92.75 s, anon 2.76 GiB and device peak
1.28 GiB. The cold lowering dominates.

Before queueing the treatment, build four exact static lookup archives
from this checkout. Retain the original cached acquisition Values and
wire shape; use 16,384 acquisition rows to cover the listed panel's
12,195-row bank. Bounded slot/scan capacity and source keys protect reuse;
explicit compile and legacy requests keep their existing mode. Share
collation, wire replay and instance scatter through fread. Compare both
an explicit staged replay and automatic published dispatch against the
same ledger. Predict 70–120 s build with under 1 GPU-s of compiler probes,
.055 CPU-h vs .02 and 2.5 GiB anon vs .35, followed by two 12–28 s replays
with about 14 GPU-s packed service, .025 CPU-h vs .012 and 3.3 GiB anon
vs .2, 1.5 GiB GPU vs 1.1. Lease 205 s. Require no unread scores, every
bucket loaded and .001/.006 against both the archived values and paired
pre-change lookup. Keep the allocator override.

Job 22093 built all four source-keyed archives in 86.18 s of combined
per-bucket compile and write intervals. The staged read passed at 13.49 s.
Automatic dispatch took 13.07 s scorer wall with all four archives and
zero unread views. Median error was zero and max 1.43e-6 nats against
both the pre-change lookup replay and 21750. First calls totalled
1.40 s, archive and graph setup 2.85 s, loader wait 1.17 s, captures .21 s,
model load .66 s and acquisition lookup setup .016 s. Scoped anon was
2.69 GiB and device allocation 1.34 GiB. Compared with the cold lookup
replay, the largest term fell from 63.31 s to 1.40 s. These are
checkout reads with no snapshot imports.

Before validating the public raw entry point after consolidation, reuse
the 43,076-view native holdout sample and the already qualified integrate
reader as a matched control; no model lowers or new archives. CPU
preparation estimate .003 CPU-h vs .001 minimum and .9 GiB anon vs .12.
Expect 18–33 s combined scorer wall, 6.54 GPU-s actual packing vs 5.18
floor, and .020 CPU-h vs .012 minimum, 3.3 GiB anon vs .2 and 1.4 GiB
device vs 1.1. Lease 52 s with the allocator override. Require all four
raw archives, exact slots, zero unread and the same parity tolerances.

The public raw-reader check 22097 passed on all 43,076 views and all
four archives, with identical slots and masks. The shared-execution
reader took 9.74 s versus 9.62 s for the integrated control, at
1.19e-6 nats maximum error and zero median. The job occupied 26 s
including both processes, with 62 CPU-s and 3.1 GiB anonymous peak.
The final checkout passed 55 focused CPU tests. The native F wrappers
share `fread.Stream` and `fread.score_batches`, and the rerank wrapper
imports its own checkout's tracked challenge module.

[Cold checkout breakdown](data/tmp/f0_one_reader_20261120/panel/baseline-profile.json) ·
[H2D and steady launch intervals](data/tmp/f0_one_reader_20261120/device.json) ·
[Archive build](data/tmp/f0_one_reader_20261120/build/build.json) ·
[Staged parity](data/tmp/f0_one_reader_20261120/qualified/verify.json) ·
[Automatic dispatch](data/tmp/f0_one_reader_20261120/dispatch/dispatch.json) ·
[Public raw paired read](data/tmp/f0_one_reader_20261120/raw-verify.json)
