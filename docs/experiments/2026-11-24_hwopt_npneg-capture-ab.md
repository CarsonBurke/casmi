---
date: 2026-11-24
line: hwopt
arm: npneg-capture-ab
status: completed
result: "Sparse W1 tape cut same-lease wall 53.41 to 41.48 s (22.3%) and pair worker CPU 74.04 to 2.89 s; tape leg 67.9% process SM. Normal CLI matched 10,046,886 score values bit for bit at 6.93 GiB VRAM. CUDA graph capture gave no repeatable speedup."
topics: inverse, speed, compute-infra
code: src/casmi/inverse/score.py, scripts/inverse2/npneg/evaluate.py, scripts/bench/inverse_score_profile.py
scratch: data/tmp/hwopt_npneg_capture_20261124
---

## 2026-11-24 · Predictions before admission

The packed NPneg control (24916) read W1 in 48.26 s. Its complete GPU lease
was 75.2 s with 170 CPU-s and 38.5% process SM busy. The historical ring experiment
found its compact in-memory slice's fill cost fell to 7.5–9.5 CPU-s and the
warm loop reached 98% busy by device event span. That result does not isolate
W1 file-backed collation or the native direct model launches. Bound them here.
[Compact-lease parity](2026-11-24_hwopt_npneg-compact-lease.md)
[Ring/map experiment](2026-11-23_inverse2_score-window-table.md)

A/B/A in one GPU lease on the full 1,371,319 W1 rows of the frozen packed control.
A is the direct path. B captures the native tower and cross calls while
leaving the acquisition encoder eager and using the same native batch stream.
Both use 8,192-candidate blocks and the same checkpoint and AMP. The CUDA-only
profiler records kernels and copies. The ring records worker CPU, fill time and
consumer wait. Instrumentation leaves the rest of the path unchanged. Score bits
are compared to the archived W1 control.

The GPU work floor is about 57–81 kernel and copy seconds across the three
passes, scaled from roughly 31 useful GPU-s for both packed panels. Predict
135–185 s lease wall at four CPUs, 290–445 CPU-s, 4.0 GiB peak resident,
3.7 GiB peak anon and 8–9.5 GiB peak VRAM. Predict 34–52% job SM busy across
the lease. Host cap 8 GiB, VRAM 10 GiB and time limit 7 min. The loader and model
graph effects are the two unknowns. A1/A3 wait for ring items 5–20 s each. B
reduces candidate host launch time by 6–12 s with equal arithmetic. B's relative
warm panel wall should be no worse than 0.90 times A's if this is the dominant
bottleneck. Predict 0 changed bits for both arms (the candidate body and the
spectrum encoder receive the same shapes and values).

## 2026-11-24 · CUPTI profile limited to A1

A1 reproduced all 8,227,914 W1 score values bit for bit. It ran in 73.67 s with
53.62 device-active seconds, including 207,261 kernel events and 0.25 s of pinned
host-to-device copy. `JointBlocks` init took 6.18 s; first ring including its
first plan took 0.24 s; eager spectrum encoding took 2.63 s. The native ring
waited 7.93 s on its workers. Those workers used 88.43 CPU-s, 73.90 for pair
parts and 14.53 for tower parts. This profile is for phase attribution,
with CUPTI overhead and a simultaneous IsoFormer training lease.

The host processed the complete trace between legs. The B leg stalled after
its first part under 68% memory-full pressure, with 7.9 GiB resident against
the 8 GiB cap. Cancelled 25065 to release the resources. It produced one
parity-valid direct profile. There is no profiled graph timing.

## 2026-11-24 · Predictions before unprofiled re-run

Keep the same W1 A/B/A and compare archived bits. Omit CUPTI and its
event materialization, retain the native ring and host phase timers, and
release B's graph workspace before the final A. No cap increase. Expect
135–195 s wall and 285–415 CPU-s, peak host RSS 4.4 GiB and peak anon
3.8 GiB, 7.5–9.5 GiB peak VRAM, at 4 CPUs, 8 GiB cap and 10 GiB VRAM.
Use a 5 min limit. Useful device time has the same 57–81 s analytic floor
from 24916, plus any GPU contention. Expect 34–55% job SM busy over the
three passes. B should preserve score bits and reduce A's mean warm wall
by at least 10% if host launch time is large enough to matter.

### CPU follow-up prediction before submission

A1 locates 73.90 worker CPU-s in pair parts. Time native fragment enumeration
and prepared-window matching separately on a stratified sample of complete
W1 blocks from the same pack. Fourteen evenly spaced graph-order blocks
and the six highest measured pair-fill blocks cover normal and heavy work.
The one-core, CPU-only profile reuses the exact native layouts and records
match density to price a sparse evidence handoff. Enable no profiler and no
model. Minimum one block annotation plan and the selected native collations.
Predict 8–20 CPU-s, 10–32 wall-s, 1.6 GiB peak RSS, 1.1 GiB peak anon, 0 VRAM
and 0% GPU. Declare 4 GiB memory and a 65 s limit.

## 2026-11-24 · Fragment CPU read and sparse layout prediction

Job 25094 sampled 52 pair parts (354,756 pairs). Native fragment enumeration
took 10.13 of 14.97 timed pair CPU-s. Matching used 2.35 CPU-s. The six heavy
blocks accounted for 7.32 enum CPU-s of 9.58 total. Match density was
16.3% (evenly spaced blocks) and 27.9% (six heavy blocks). The full CPU job
used 33.15 CPU-s in its worker, 38 wall-s, 1.44 GiB peak anon and 1.46 GiB
peak resident. This makes GPU migration of matching alone a smaller lever
than excluding all pair evidence assembly from the lease.

Stage the sparse nonzero evidence in the same native W1 block order, with
32-bit positions, original match code, packed mask and Float32 statistics.
Unmatched entries stay zero in the native ring. The tower keeps its
existing compact input. This is a candidate–acquisition tape, which holds
one final result per matched pair peak and skips both enumeration and
matching under the GPU. In the analytic minimum, the CPU computes each
native pair once, writes about 1.2–1.6 GB of hits and offsets in native
block order, and never writes padded tower or dense unmatched output.
The prepared kernel shape and pair boundaries stay fixed for parity.

CPU staging prediction before admission: 45–90 wall-s, 100–200 CPU-s,
3.0 GiB peak resident and 2.4 GiB peak anon, 0 GiB VRAM, and 0% GPU.
Four CPU threads, 6 GiB cap and 3 min limit. The earlier measured 74
worker CPU-s in the actual pair parts is the approximate arithmetic
lower bound, plus initializing the plan and output writes. W1 only for
this first timing decision.

## 2026-11-24 · Sparse tape completion and replay predictions

CPU job 25099 built the W1 tape for 3,374,453 pairs in 498 parts.
It holds 36,685,701 hits (16.7% of all pair-peak cells), 1,155 MiB.
It took 42.69 wall-s, 110.80 scoped CPU-s, 1.58 GiB peak anon and
1.59 GiB peak resident. Page-cache-inclusive peak 4.97 GiB and zero
MemoryHigh events. The sparsity estimate held.

Run direct/tape/direct with one fixed host cap and checkpoint. Submit
after the capture timing job terminates. The tape worker writes the
original three evidence fields at the saved positions in the same zeroed
ring slot. The graph and spectrum encoding paths are direct in every leg.
Compare all W1 score columns bit for bit against the archived control.
The model work floor for three legs is the same 57–81 GPU-s as the
capture comparison. Input tape traffic is one 1.13 GiB sequential read
plus sparse scatter. Predict 135–230 s lease wall under the competing
workload, 300–420 CPU-s, 4.2 GiB peak resident, 3.8 GiB anon, 7 GiB peak
VRAM, 31–52% aggregate SM busy and a 10–20% warm W1 wall reduction.
Expect 0 changed score bits and less than 16 worker CPU-s filling the
tape's pair parts. Four CPUs, 8 GiB host, 8.5 GiB declared VRAM and
5 min limit.

## 2026-11-24 · Unprofiled capture verdict

Job 25091 completed all three legs. The 1,371,319 W1 rows stayed in
identical order and all 8,227,914 score values matched the archive bit
for bit on every leg.

| Arm | W1 wall | Ring wait | Worker fill CPU | Torch peak reserved |
|---|---:|---:|---:|---:|
| Direct A1 | 75.58 s | 8.21 s | 88.44 s | 6.30 GiB |
| Captured candidate calls | 72.74 s | 11.52 s | 90.11 s | 8.49 GiB |
| Direct A3 | 71.13 s | 11.54 s | 88.12 s | 10.42 GiB |

Capture sits within the direct controls' time spread, with higher VRAM
during the graph leg. The warm direct leg retained graph memory despite
dropping the caller's cache entry. The graph's pool callback closes over
its owning object, which may retain it until Python's cyclic GC runs.
Scope measured 231.3 s wall and 485.5 CPU-s under concurrent work,
3.54 GiB peak anon, 3.72 GiB largest waited process RSS and 11.11 GiB
device VRAM, above the declaration. Lease SM busy 38.2% by gpulog.
Capture therefore fails the speed and resource gates despite exactness.
The larger job-time forecast missed under a competing trainer.

The cancelled CUPTI job's scope recorded 178.5 s, 216.2 CPU-s,
7.61 GiB peak anon, 9.19 GiB VRAM, 60,391 MemoryHigh events and
42.6 s memory-full. The unprofiled run reached every leg at the
same declarations and had 3.54 GiB peak anon. This supports using
the CUPTI timing as phase attribution only.

[Unprofiled capture receipt](../../data/tmp/hwopt_npneg_capture_20261124/timing/profile.json)
· [CPU evidence profile](../../data/tmp/hwopt_npneg_capture_20261124/evidence-cpu.json)

## 2026-11-24 · Sparse pair A/T/A verdict

Job 25109 on W1 produced zero changed score bits in all three legs (8,227,914
values per leg). The worker's released buffer contains the same dense
native fields in each case. This time the candidate arithmetic stays
direct, with no CUDA graph state carried between legs.

| Arm | W1 wall | Ring wait | Pair worker CPU | Per-leg SM busy |
|---|---:|---:|---:|---:|
| Direct A1 | 54.84 s | 11.06 s | 72.32 s | 41.3% |
| Sparse pair tape | 41.48 s | 0.13 s | 2.89 s | 67.9% |
| Direct A3 | 51.98 s | 13.17 s | 75.76 s | 53.2% |

Per-leg SM estimates use duration-weighted gpulog bins against its leg
timestamps. Approximate at the arm boundaries. The whole-job scope was
154.7 s, 353.9 CPU-s, 3.37 GiB peak anon, 3.82 GiB largest waited process
RSS, 6.99 GiB peak VRAM, 2,720 MemoryHigh events and 7.0 memory-full s.
GPULog lease share 50.0% over 160 sampled s. The tape cut W1 wall by 22.3%
against the mean bracketing direct wall and removed over 69 CPU-s of
pair collation. Board utilization during the tape leg averaged 78.6% and
401 W, including the simultaneous C3 forward job. The tape's own process
share was 67.9%.

[Paired tape results](../../data/tmp/hwopt_npneg_capture_20261124/tape-timing/profile.json)

## 2026-11-24 · Normal CLI gate predictions

The remaining W1 startup that the tape can remove is the annotation plan.
Save native spectrum IDs, formula annotations, spans and stable graph-order
indices with the tape, so the GPU restores them instead of constructing
the plan. The eager spectral encoder stays the same. Reflink the exact
sparse hit arrays from 25099 into the CLI artifact and verify all 498
native part boundaries during seal. NP500 uses the compact direct path
as a control, W1 uses the tape and cached annotation plan. Both must
match the original archived score bits.

CPU seal: one plan construction and one reflink. Predict 8–25 wall-s,
12–30 CPU-s, 1.8 GiB peak resident, 1.6 GiB anon, 0 VRAM and 0% GPU.
Four CPUs, 5 GiB cap and 75 s limit. GPU gate: analytically the same
~31 device-s of useful work as 24916. Expect 53–92 wall-s, 90–145 CPU-s,
4.0 GiB peak resident, 3.5 GiB anon and 7 GiB peak VRAM. Expect 40–63%
overall SM busy across both panels. The W1 tape leg in isolation should
reach about 75–82% if its prior 28 SM-seconds occupy 34–38 s after
removing the plan. Normal admission with 8 GiB host, 8.5 GiB VRAM,
4 CPUs, priority 2 and a 5 min time limit. Verify bits on CPU in a
separate one-core read under 10 wall-s, 10 CPU-s and 0.7 GiB peak resident.

Independent review confirmed the prepared annotation state covers every
field read by the native scorer. Derive the formula vocabulary width
from stamped formula IDs, and open the spectrum store before priming
the worker ring. Cancelled the queued 25134 before start to freeze
those two hardenings. The normal CLI predictions above carry over.

## 2026-11-24 · CPU seal and unit parity

CPU job 25133 verified all 498 W1 part boundaries and wrote a 1.66 GiB
sparse tape with the native annotation and spectrum-ID plan. It took
12.16 wall-s and 23.84 CPU-s at 1.27 GiB resident, 1.26 GiB anon, zero
VRAM and zero GPU work. Reflink and plan writes raised page-cache charges
to 4.75 GiB, with 1,212 MemoryHigh events under the 5 GiB cap. The 1.13 GiB
of match arrays shares extents with the measured tape from 25099.

The scorer context suite passed 18 CPU tests. The fixture compares
every native tower and pair field against the tape and exercises
invalidation for a changed recipe and an omitted output stamp.
The normal `pack-pairs --panel w1` command also accepted the sealed
tape through its existing-cache path.

[CPU seal builder](../../data/tmp/hwopt_npneg_capture_20261124/seal_cli.py)

## 2026-11-24 · Normal CLI parity and shared-card measurement

GPU job 25137 ran `evaluate.py score` with the prepared W1 tape and the
compact direct NP500 input. CPU job 25171 verified checkpoint, row-map,
spectrum-table and roster digests, the W1 tape receipt, candidate order
and all 10,046,886 Float32 values across the two panels. Zero bits changed.

The lease used 83.0 wall-s and 116.0 CPU-s, 2.81 GiB peak resident by mlq,
3.05 GiB largest waited process RSS, 2.57 GiB peak anon and 6.93 GiB
device VRAM. It recorded 13,587 MemoryHigh events and 3.0 s memory-full.
The scoped process SM share was 47.1%. The whole-lease gpulog estimate,
including the 10 s sampling boundaries, was 42.7% over 90 sampled s.
NP500 took 23.22 s and W1 took 53.98 s. Duration-weighted gpulog samples
over the W1 panel report about 51.5% process SM, with the competing
IsoFormer trainer 25119 active in every bin. The board averaged 450 W
and 96.9% device-wide utilization during W1.

The production read authenticated the tape and proved exactness, with lower
CPU and resident memory than the previous compact read. Different competing
leases prevent interpreting the 83.0 s versus 75.2 s historical wall as a
paired tape effect. The same-lease W1 comparison above establishes the tape
speedup. The individual lease did not reach 80% SM in either experiment.

[CLI score receipt](../../data/tmp/hwopt_npneg_capture_20261124/cli/control/scores.json)
· [Exact comparison](../../data/tmp/hwopt_npneg_capture_20261124/cli/parity.json)
· [Scope receipt](../../data/tmp/hwopt_npneg_capture_20261124/cli/rss.json)
· [GPU samples](../../data/tmp/hwopt_npneg_capture_20261124/cli/gpu-timeline.jsonl)
