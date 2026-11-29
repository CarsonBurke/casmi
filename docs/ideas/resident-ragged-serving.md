---
idea: resident-ragged-serving
title: Resident ragged serving for wide candidate lists
status: open
since: 2026-11-28
pitch: Place ragged graphs and shared scan state on device so every scorer can read a wide candidate list at a cost driven by its real pairs.
topics: speed, kaggle-serving, forward-model
---

# Resident ragged serving for wide candidate lists

## Claim

Encode each acquisition once and retain its ragged peak state across candidate reads. Stage each distinct graph once per bounded device page. Compile exact matching, evidence aggregation and attention against these records. Each candidate can still compare against the entire query list, and oversized cases can stream through the same model. This moves the serving limit toward the useful fragment and scan comparisons and allows the scorer to consider structures outside the incumbent shortlist.

## Attempts

### 2026-11-28: Forward and E2E serving

On 39,808 fixed H1 candidate–scan pairs, GPU-built ragged cuts and native FP16
attention preserved every Forward rank and reduced the measured local wall
from 61.13 to 31.67 seconds. Whole-model Inductor moved 102 ranks under
default precision settings. The physical T4 capacity read is open.
[Runtime experiment](../experiments/2026-11-28_kaggle_wide-slate-runtime.md)

Failure locus: implementation

### 2026-11-28: 400-query Stage 2 capacity

The 400-query FP16 replay on RTX 5090 finished in 1,898.70 s at K512
with 10.857 GiB reserved. Streaming the fragment and edge MLPs kept
intact query lists within the allocator cap. Forward's resident
matcher matched the host path bitwise on the 7,168-row tail. It
retried 148 batches after edge overflow and incurred a status
synchronization each time, so the capacity replay used host packing.
The T4 runtime gate remains open.
[Runtime experiment](../experiments/2026-11-28_kaggle_wide-slate-runtime.md)

Failure locus: implementation

### 2026-11-28: Physical T4 capacity

Two Tesla T4s completed the 400-query W1 Stage 2 replay in 2,172.11 s
including cold setup and paired score checks. The device with the
larger reserve peaked at 11.049 GiB. Forward used ragged FP16 CUTLASS
and took at most 369.10 s per shard over a combined 554,827
candidate–scan pairs. Host packing still occupied roughly 175 s on
each shard, overlapping GPU compute.
[Runtime experiment](../experiments/2026-11-28_kaggle_wide-slate-runtime.md)

Failure locus: implementation

### 2026-11-28: Static wire F0 serving

On 21,151 signed NP500 pairs, compiled BF16 wire batches and CUDA graphs
lowered repeated F0 scoring from 9.08 s to 6.50 s. All finite masks agreed
and the maximum difference was 1.43e-6 nat. Measured input wait fell from
7.70 to 5.55 s with similar median device service. At 3,256 pairs/s, the
remaining cost includes batch collation and the original fragment and
spectrum likelihood computation. The wire reader still uploads batches.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-scorer.md)

Failure locus: implementation

### 2026-11-28: Packed F0 likelihood and matching

The signed 21,151-pair NP500 tape uses 8,238 drawings already present in
the digest-keyed MolStore. Its F0 trunk requires 17.16 TFLOP for the
unpadded atom and pair FFNs alone, equivalent to 811 TFLOP/s at 1M pairs/s.
A seven-pair CPU fixture passed the ragged likelihood comparison to
7.16e-7 nat and matched all 528 device-matcher edges bitwise. The resident
replay and fixed-batch CUDA profiles are queued.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: CUDA measurement with resident F0 inputs

On 21,151 NP500 pairs, padded resident staging took 5.43 s and reduced
repeated scoring from 11.64 s to 9.90 s. CUDA kernels still took 9.38 s
with the inputs resident. On a fixed 78-pair batch, ragged likelihood
took 2.98–3.83 ms compared with 9.99–11.08 ms for the dense version and
matched scores to 1.43e-6 nat. The independent device matcher reproduced
all 33,741 edges bit-for-bit. Structure encoding took 78.34–80.62 ms.
Full-panel device input and timing remain open.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: Reuse directed cut messages

Reusing 4,538 directed bond messages for 281,364 fragment requests cut
encoding time by about 6% on a fixed 78-pair BF16 CUDA batch. The
maximum score delta was .002115 nat, above the tight raw F0 bound.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: F0 FFN work and masked pair compaction

The signed 21,151-pair tape has 8,238 drawings. A wire audit
found exactly one state computation for each drawing. The
10 atom FFNs take 11.17 TFLOP and the 10 active pair FFNs
take 6.00 TFLOP, all query-free. Dense shape padding raises the
combined cost to 28.08 TFLOP. The emission linears outside
that total take 1.62 TFLOP with acquisition conditioning.
A compact pair prototype halved isolated update time but
achieved 12.3–12.6 effective TFLOP/s, with .00592 nat maximum
full-score drift. The 40% roofline gate and score tolerance
remain open.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: Compact F0 drawing tables

The resident packer reproduced all 38 F0 wire fields on the
fixed fixture, including 395 edges. A boundary fixture matched
12 additional edges with tied formula masses and adjacent
representable peak and precursor values. The signed NP500
drawing table was 346 MB and took 8.30 s to stage on the
first CPU pass, 6.24 s on repeat. This is preparation for
reuse across reads. The CUDA pack and whole-panel schedule
still need qualification.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: Persistent F0 fragment embeddings

The unconditioned trunk and fragment states can be saved by
drawing before acquisition FiLM. On the fixed 78-pair CUDA
batch, a 25.81 MB table restored 48 drawings bit-for-bit
without encoding. Resident gather and ragged likelihood took
1.54–1.73 ms, with 1.43e-6 nat maximum score difference.
The full NP500 proof remains open. The separate complete
resident packing replay failed wire equality, so the state
cache's panel test uses the stock wire schedule.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: Full-panel state-cache qualification

The NP500 cache built all 8,238 states in 123.98 s including
cold compiles. The native finite mask matched, but the replay
with the stock wire schedule failed at .01133 nat maximum
error. The numerical boundary needs qualification.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation

### 2026-11-28: Bind fragment states to the native wire layout

In three completed NP500 buckets, the split encoder gave the
same kept states as a tap on the joint scorer on identical wire
batches. States in the independently packed table differed by
as much as .03125 in two buckets. The builder now uses the
native wire batches and binds their candidate and spectrum
files. Whole-panel parity and speed are pending job 29762.
[Experiment](../experiments/2026-11-28_makefast-eval_f0-resident-attribution.md)

Failure locus: implementation
