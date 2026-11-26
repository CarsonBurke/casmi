---
date: 2026-11-25
line: c3-iterate
arm: neural-writer-batched
status: running
result: "Q64 passed with 109,460 exact prefix terms, 98.53% steady process activity, 10.26 GiB peak and 159.38 s projected full decode. Under contention 26467 sealed 255,000 attempts before its 300 s cap; tail job 26492."
topics: speed, generation, writer
code: scripts/editsearch/c3_neural_writer_profile.py, scripts/editsearch/c3_neural_writer.py, src/casmi/denovo/fast_decode.py
scratch: data/tmp/c3_neural_portfolio_20261125
---

## 2026-11-25 · Wider grouped cross-attention on the blind formula prompts

GPU 26384 timed out before sealing any draws. It spent 1,080 wall seconds
and 1,105.5 CPU-s, hit 2.35 GiB peak anonymous and 2.0 GiB VRAM, and
measured .383 process busy. Cancel the checkpoint-only Q6 restart 26411
when replacing the geometry. It entered graph capture and timed out on
neither host nor device memory. It was cancelled before its first block.

The [prior compact-KV read](2026-11-25_iso-kaggle_c3-query-kv.md) showed
identical draws and lower memory on two queries, without a stable speed
gain. Its implementation launches separate cross-attention operations
for every prompt inside each layer. For the new reader, compose the 50
independent draws as query positions inside one masked SDPA operation
per layer. Keep one copy of K/V per prompt and pad masked K/V tails to
an eight-position boundary for fused attention. Keep the signed
physical prompt tensors resident and transfer output tensors once per
wave. Increase from 6 to 24 simultaneous prompts, with 50 trajectories
per prompt per padded round. The signed 3,816 prompts and 330,800
attempts stay fixed. The padded round count falls from 1,105 to 280.
The wider CUDA sampling geometry changes RNG order. Both formula arms
still share each common attempt and retain their exact draw budgets.

First run focused CPU tests on native decoder reuse, mixed absent and
present analog context, padded tails after a memory rebind, score
parity and the signed attempt schedule. Forecast 5–25 CPU-s and under
1.2 GiB anon (floor 4 CPU-s and .45 GiB), with four CPUs, 2.5 GiB and
60 s. On GPU, compare the compact old and grouped kernels at Q6
on six fixed token prefixes from each of two signed prompt waves.
Require max absolute log-probability error at most .25 and RMS at
most .03 under native BF16. Then interleave Q6 compact vs Q24 grouped
on one full wave from the middle of each repetition group, with two
timing reads per arm. Measure setup separately. On the warmed Q24
one-repeat wave, record process CUDA activity union and fused attention
kernel names. The profile covers 14,400 attempts per geometry plus the
parity, capture and activity reads. No held labels enter the test.

The floor for Q24 includes 3.13 GiB BF16 KV, around .36 GiB writer
state and prompt tensors, and one encoder evaluation per distinct
prompt. Predict 35–125 GPU kernel seconds in the profile, 4.7–6.4
GiB observed process VRAM and 2.8–3.9 GiB anonymous host memory.
Reserve 8.0 GiB VRAM, 5,000 MiB host, three CPUs and a 4-minute
profile cap. The arithmetic floor for the full run is 280 padded
rounds at no more than seven 23-token replays per round, with
decoder KV reads and dense matrix products placing a lower bound
of about 40 GPU-s even on a fully occupied 5090.

Launch the full blind tape only if the same-geometry prefix check
passes, steady grouped busy is at least .80 and the slower timing
from each repetition group projects at most 285 wall seconds
including measured load, capture and twelve seconds of fixed I/O
margin. Predict 150–285 wall seconds for the full grouped geometry.
At most one 5-minute lease at 5,000 MiB host. Set the device
declaration from the measured Q24 peak reservation plus a .45 GiB
CUDA context allowance and 25% margin. Keep signed block checkpoints
for this geometry. The CPU assembly and equal-budget effect criteria
remain those in the [blind writer record](2026-11-25_c3-iterate_neural-formula-writer.md).

CPU 26412 passed all 29 focused tests in 5.02 pytest wall seconds
with .62 GB peak anonymous. The grouped path preserves sampled IDs,
done masks and the paired log probabilities in both prior modes
when all analog slots are empty or the context changes owners.

### 2026-11-25 · Replaced Q6 and queued the grouped profile

GPU 26411 reached graph capture before cancellation. The 15.9 s
attempt used 1.94 GiB peak process VRAM, .278 activity and 2.18 GiB
anonymous memory. It logged 666 MemoryHigh events with no full
memory pressure and emitted zero blocks. This includes startup
and gives no steady-state throughput estimate.

GPU 26413 is the replacement profile at snapshot `fa5a8a126757`.
The real prompt census confirms seven checkpoint blocks, 30
five-repeat waves and 130 single-repeat waves, with 330,800
non-padding attempts. The controller submits the five-minute
full decode only after the signed profile meets the registered gates.

### 2026-11-25 · Q24 measured speed and profile failure

GPU 26413 measured old/new wave times of 39.10/11.00 s and
38.88/10.98 s for five repeats, and 5.961/2.327 s and
5.946/2.316 s for one repeat. For 30 five-repeat and 130
single-repeat waves, the slower Q24 timings yield 632.5 s
of steady decode before startup. The ordinary captured path
completed all timed waves. Entering CUPTI activity tracing
then caused an illegal memory access on the next graph replay,
so the qualification receipt and full tape were never issued.
The failed profile lease used 163.4 s, 171.1 CPU-s, 2.56 GiB
peak anonymous, 5.86 GiB device and .171 lease-average SM activity.

### 2026-11-25 · Variable self-KV prefix, one-time casts and Q48

The live Inductor output from 26413 calls fused efficient
attention. It also recasts roughly 28 million decoder weights
and reads the full 162-slot self-KV for each output token.
Move the decoder linear weight casts to checkpoint load while
keeping the tied embedding in FP32. Use Flash with explicit
valid prefix lengths and a zero-copy token-major self-KV layout.
After EOS, retain one self-KV token for finished lanes since
sampling subsequently forces EOS in those lanes. The independent
supplied-formula V3 round-one tape has 51,968 decoder trajectories
with mean first EOS position 64.1, median 60, p95 108, and .85%
beyond token 138. Those unlabeled decoder lengths show how much
fixed-window self-KV work the Flash path can avoid. No formula or
draw budgets change.

Increase the active geometry to Q48 by 50 with existing batched
cross-attention. The schedule needs 15 five-repeat and 65
single-repeat waves, or 140 padded decoder rounds. Numerical
admission compares Q6 grouped reference with Q6 live-prefix
and stored BF16 weights across the same signed prompts. Include
positions 0, 5, 17, 47, 95 and 137 and retire half the lanes
at position 24. Keep the .25 max and .03 RMS log-probability
gates. Time two central waves in each repetition group on Q48
and collect per-process SM samples during the same timed waves
from nvidia-smi, outside of CUDA graph instrumentation. Require
four full steady samples. Keep .80 GPU busy and 285 s full
runtime projection as the dispatch gates.

The CPU geometry and autocast fixtures use the existing test
budget. The GPU profile floor is one set of Q6 forced prefixes
plus 12 Q48 sampling rounds and one capture. Forecast 55–150
wall s including compilation, 25–85 GPU-s and 2.6–3.6 GiB
anonymous. Reserve 4,600 MiB host, 11.5 GiB VRAM, three CPUs
and a three-minute cap. Fixed Q48 self-KV needs 5.93 GiB before
cross projections, resident prompts, weights and graph scratch.
Predict 7.4–9.2 GiB measured VRAM. Predict 150–285 s full wall
if prefix trimming and cached casts provide enough gain beyond
the shape improvement. The full five-minute cap and signed
checkpoint format remain in effect. Measure device use before
setting its final reservation.

CPU 26428 passed all 31 tests in 4.47 pytest wall seconds with
.65 GB anonymous. The new fixtures check zero-copy self-KV
views with different lane lengths and preserve the original
tied embedding when caching BF16 output and decoder projections.

### 2026-11-25 · Q48 eager and compiler diagnostics

GPU 26429 closed before a throughput read. The unbounded greedy
eager prefix probe exceeded the numerical gate on both waves
(max/RMS .4375/.0633 and .7813/.1641). Inductor then made a
mutated transposed cache tensor contiguous, invalidating its
zero-copy time/head merge. The attempt used 16 lease-s,
7.9 GiB process VRAM and 2.3 GiB anonymous. No writer tape ran.

Allocate self-KV directly in Flash layout and write flattened
row offsets so functionalization cannot erase a required stride.
Redo numerical admission with shared, formula-constrained draws
on the same signed prompt waves. Compare three Q6 readers
token-for-token with native grouped SDPA as the reference. The
two variants keep cached BF16 decoder matrices and use either
the native attention mask or the flat Flash prefix. Score only
live prefix positions with actual constrained continuations.
Keep the previously registered .25 maximum and .03 RMS limits
over full vocabulary log probabilities. Report each position
and both variants independently. Predict cached-weight-only
parity, with Flash admission uncertain after the failed greedy
comparison. Time only the fastest eligible kernel candidate
selected by the predeclared order (Flash first, masked next).
Require the same observed activity and projected-wall thresholds.
The CPU checks keep their budget. Forecast at most 30 additional
GPU-s for the extra Q6 paired reader, within the same three-minute
profile cap and the measured Q48 memory declaration. The tape
receipt binds the exact selected kernel.

CPU 26436 passed 32 focused tests (4.55 pytest wall seconds,
.68 GB anonymous). The added AOT functionalization fixture
wrote exact flat rows for one live and one retired lane. CPU
26435 failed only because host Dynamo tried to save visible
CUDA RNG state. The fixture now declares CUDA unavailable,
without executing any device code.

### 2026-11-25 · Isolated result and exact Q64 profile prediction

GPU 26437 isolated the optimizations. Native masked SDPA
with resident BF16 weights matched 119,184 live-prefix log
probability terms exactly. Flash reached max/RMS .4997/.0623
and .7813/.0632 across the two panels, failing both numerical
limits. Withdraw Flash from the active decoder. The exact
masked Q48 variant timed 11.82/11.82 s for two five-repeat
waves and 1.713/2.049 s for two one-repeat waves. The full
projection was 333.46 s, steady process activity .545 over
26 samples, and measured process VRAM 8.5 GiB. Both performance
gates missed and the run issued no blind tape.
[Q48 profile](../../data/tmp/c3_neural_portfolio_20261125/flash-prefix-profile.json).

The measured Q24 and Q48 masked five-repeat times differ by
only about 7%, despite doubling live trajectories. Increase to
Q64, 3,200 trajectories, using the bit-exact cached-weight
kernel and the same real prompt and 330,800-attempt schedule.
The batch geometry again gets a separate RNG binding. The
schedule has 11 five-repeat and 49 single-repeat waves, or
104 padded rounds. If per-wave timing held at Q48, projection
is about 254 s including startup. Q64 can tolerate about a
14% per-wave slowdown before missing 285 s. Predict 225–285 s
full and assess the .80 process activity gate separately
under ordinary shared admission. Recheck Q6 cached-weight
parity on the same constrained prefix procedure and report
the actual Q64 timings. No Flash training or inference path
remains active.

Q64 fixed self-KV adds about 1.98 GiB to the Q48 model's
VRAM. Predict peak 10.1–10.6 GiB and reserve 13.25 GiB for
the profile, plus 3,900 MiB host and three CPUs. The minimum
is 7.91 GiB fixed self-KV plus resident weights and evidence.
One capture and 12 sampled rounds are the profiling floor.
Forecast 35–100 lease-s, 14–55 useful GPU-s and 2.4–3.0 GiB
anonymous. Keep the three-minute profile cap, five-minute
full cap, and measured VRAM sizing for full dispatch.

CPU 26441 passed all 30 remaining focused tests in 6.47 pytest
wall seconds with .59 GB anonymous. The grouped attention and
one-time BF16 cast regressions remain in the active suite.

### 2026-11-25 · Q64 admits the full blind tape

GPU 26442 passed the exact masked-path gate. It matched
109,460 live-prefix log-probability terms exactly, including
the eligible late terms. Two five-repeat waves took
7.040/7.054 s and two one-repeat waves 1.020/1.221 s.
Full projection 159.38 s includes load, warm capture and
12 s of sealing margin. Steady process GPU activity was
98.53% across 15 one-second samples. The profile including
setup, two prefix readers and the timed waves used 38.2 s,
44.2 CPU-s, 2.41 GiB anonymous and 10.26 GiB process VRAM.
Lease-average process activity was 49.1%.

The controller dispatched full GPU job 26467 with a
five-minute cap and 13.3 GiB VRAM declaration. It binds the
same source snapshot, release, and signed Q64 qualification
receipt, with 330,800 attempts and CPU certification and
matched scoring downstream. Full runtime and reach still
require the actual decode.
[Q64 profile receipt](../../data/tmp/c3_neural_portfolio_20261125/masked64-profile.json).
