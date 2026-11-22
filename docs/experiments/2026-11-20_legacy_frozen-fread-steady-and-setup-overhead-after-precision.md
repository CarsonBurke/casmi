---
date: 2026-11-20
line: legacy
arm: frozen-fread-steady-and-setup-overhead-after-precision
status: legacy
result: 145,260-read f0 panel: combined single-thread compiler, mmap checkpoint and coalesced loader moved scorer wall 14.78 -> 13.19 s (batches 450 -> 425), max error 1.43e-6 nats; public raw 43,076 views 9.63 -> 9.54 s, anon 3.09 -> 2.65 GiB
topics: speed, compute-infra
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19831 at b2b89c7b
---
### Frozen fread steady and setup overhead after precision

Reprofile the 145,260 physical listed-blocker reads from 21750.
Reuse the four registered lookup archives, cached spectra and
fragment store. Measure package loading separately from forward/
capture and concurrent data loading. Earlier dispatch was 13.07 s
with 2.85 s in package/graph setup and 1.40 s in first calls.
Packed service was about 7 GPU-s, with a 5.69 GPU-s static floor.
Forecast 15–33 s including CPU projection and profiling overhead,
.018–.04 CPU-h vs .006 minimum, 3.2 GiB scoped anon vs .25,
and 1.5 GiB GPU vs 1.1. Lease 45 s with the allocator override.
Require exact coverage and .001 median/.006 max against 21750.

Job 22175 profiled the mmap-backed panel in 20 wrapper wall-s and
35 CPU-s with .00000119-nat max error. Instrumented archive retrieval
took 4.30 s and the full scorer 15.90 s. Inductor restored 389 static
autotuners and made seven source-loader calls. The profiler attributes
3.72 cumulative s to Triton callable setup, with .59 s in config copy
work and .55 s in waiting for worker futures. These timings overlap.

Before queueing the alternatives, follow the same 145,260 reads with
prebuilt packages and an uninstrumented separate process per arm.
First compare compiler threads 2 and 1 at identical packing, then
mmap checkpoint loading and larger loader jobs separately. Merge
adjacent same-bucket chunks up to four at a time, keeping eight or
more work items per bucket where possible. This allows the loader
to finish leftover batches using the next chunk's records. The GPU
floor is unchanged but actual padding may fall. Predict 11–23 s
wrapper per arm, about 6–8 GPU-s of packed service, 30–65 CPU-s vs
~20 minimum, 3.0 GiB anon versus .25 and 1.5 GiB device vs 1.1.
Lease 32 s per arm, require coverage and exact ledger parity gates.

The paired fresh-process contrasts used the same archives and all
145,260 scores. The baseline took 14.78 s. A single compiler thread
took 12.89 s, with archive setup 2.27 vs 3.26 s. Mmap checkpoint
loading took 13.48 s and moved model setup from .71 to .53 s. Larger
jobs took 13.04 s and reduced actual batch count from 450 to 425.
All three arms met the archived gate with max error below 1.8e-6.
These timings include inter-run loader and host variation.

Before queueing integration parity, combine the three changes and
replay the listed panel with the same compiler environment as the
baseline. Estimate 11–22 wrapper wall-s, .009 CPU-h versus .006
minimum, 6–7 GPU-s versus 5.69 static floor, 3 GiB anon vs .25 and
1.5 GiB device vs 1.1. Lease 30 s. For the public 43,076-view raw
wire path compare the prior and new loaders/archive restore on
identical projected input, in separate processes. Expect 13–25 s
wall per process, .010 CPU-h vs .006 minimum, about 3 GPU-s per arm
vs 2.59 packed floor, 3.2 GiB anon vs .25 and 1.3 GiB device vs
1.1. Lease 34 s each. Require all four archives, no unread values
and the .001/.006 paired parity gates.

22183 passed the combined lookup gate. Compared with the matched
fresh-process control (22177), scorer wall moved from 14.78 to
13.19 s and CPU from 33.24 to 31.40 s. Batch count fell 450 to
425. Summed bucket-median service fell 6.64 to 6.30 s, 1.11× the
5.69-s static floor. Setup was 3.02 vs 3.26 s. Maximum error
against 21750 was 1.43e-6 nat and every view was read. The differences
in archive setup and loader wait vary across processes. The combined
wall is comparable to the earlier 13.07-s automatic dispatch.

The same-source public raw comparison (22184/22185) read all
43,076 views through all four archives. The same-packing control
took 9.63 s and 196 batches. Coalesced packing took 9.54 s and
176 batches, with zero median error and 1.19e-6 nat maximum.
Scoped peak anon fell from 3.09 to 2.65 GiB. Control and treatment
had 3.16/3.26 s of archive/graph setup, so on this physical panel
the setup term remains visible. The focused CPU suite passed 40
tests. The archived signatures still select the same compiled
files.

[Package profile](data/tmp/fread_setup_20261120/archive-profile.txt) ·
[Instrumented run](data/tmp/fread_setup_20261120/panel/reprofile.json) ·
[Lookup baseline](data/tmp/fread_setup_20261120/panel/baseline.json) ·
[Local restore](data/tmp/fread_setup_20261120/panel/threads1.json) ·
[Mmap checkpoint](data/tmp/fread_setup_20261120/panel/mmap.json) ·
[Grouped loader](data/tmp/fread_setup_20261120/panel/larger_jobs.json) ·
[Lookup integration](data/tmp/fread_setup_20261120/panel/integrated.json) ·
[Raw control](data/tmp/fread_setup_20261120/control/read_0.json) ·
[Raw integration](data/tmp/fread_setup_20261120/optimized/read_0.json) ·
[Raw parity](data/tmp/fread_setup_20261120/raw-parity.json) ·
[Profile driver](data/tmp/fread_setup_20261120/run.py) ·
[Lookup variant driver](data/tmp/fread_setup_20261120/variants.py) ·
[Raw parity driver](data/tmp/fread_setup_20261120/raw.py)

