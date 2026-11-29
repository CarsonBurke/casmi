---
date: 2026-11-28
line: makefast-eval
arm: f0-resident-attribution
status: completed
result: On 21,151 signed NP500 pairs, the 17.16 TFLOP atom and pair FFNs are entirely drawing-side, and the existing wire reader encodes each of 8,238 drawings once. A 78-pair compact FFN probe reached 12.3–12.6 effective TFLOP/s and exceeded the 1e-5 nat score gate.
topics: speed, forward-model, kaggle-serving
---

## 2026-11-28 — F0 collation and device cost

Use the same 21,151 NP500 F0 instances and 115 BF16 wire batches as the
[fixed-input replay](2026-11-28_makefast-eval_f0-scorer.md). Profile the
ordinary loader with py-spy subprocess sampling and measure worker
sections with monotonic clocks. Record host wait separately from worker
time. Torch profiler CUDA events measure H2D, D2D and kernels; CPU and
device intervals overlap. Preload the same exact wire batches once for
a deliberately padded resident comparison. This removes repeated host
collation and H2D from the measured replay, giving an upper-bound check
on this model's scoring rate before porting the matcher. Charge staging
separately and require matching finite masks and <=.006 nat paired error.

Predicted floor from the measured batch medians is 1.9 GPU-s on the same
geometry, about 11k pairs/s before staging and dispatch. Predict 5–10 s
for normal warm reads and 1.8–4.0 s for resident reads. The padded resident
cache measures 1.365 GiB analytically, in addition to the previous 2.875
GiB model and graph reserve. Predict 4.3 GiB torch reserve and a 3.2 GiB
host anon peak including the trace. Use 4.8 GiB declared device, 4.6 GiB
host and two CPUs. Expect 10–18 useful GPU-s, .03 CPU-h, and a 130 s cap
covering compiler and profiler variance. No fresh chemistry assembly.

An independent CPU-only py-spy run walks the same wire batches without
pinning or GPU backpressure. The live MolStore is the full stored-fragment
layout (`computed=False`), so it can reveal read and projection overhead
without claiming raw graphs are rebuilt. Predict 4–15 CPU-s plus import
and initial page faults, 0.65 GiB peak anon against a 0.45 GiB minimum,
one CPU and no GPU. Use 1.2 GiB and a 45 s cap.

### Geometry audit and ragged prototype

The taped candidates reference 8,238 committed MolStore drawings and 42
scans. Their offset columns count 8,263,211 fragments after F0's cap and
18,626,396 fragment–scan rows. The permanent packed chemistry tables are
already in MolStore b370d7adc364. A ragged device pass must still implement
F0's cap, formula remap, and scan-dependent match and likelihood.

The original d512/d64 ten-layer trunk needs 17.16 TFLOP for atom and pair
FFNs on these drawings even without padding, using one encode per distinct
drawing. A 1M pairs/s cold read allows 21.15 ms, which implies 811 TFLOP/s
for the two FFNs alone. With already-encoded states, the two emission
linears need 76.7 TFLOP/s at the same pair rate and true fragment counts.
This counts the existing dense arithmetic. A kernel and packing profile
must still price the hot likelihood.

The prototype runs emission on the actual fragment–scan rows and groups
by packed formula slots. The normalizer includes every valid formula item.
It keeps F0's original packed edge matches for a paired check. On the
seven-pair test_one_forward fixture with 1,366 fragment–scan rows and 708
formula–scan rows, FP32 likelihood differed by at most 7.16e-7 nat with
exact and overallocated capacities. Explained mass and noise gate were
exact, and undersizing reported both overflows. This is a fixture result.

Profile a representative 64-atom NN bucket from the same tape, with three
separate CUDA graphs for state encoding, original likelihood, and ragged
likelihood. Retain the original state buffer in both likelihood arms and
measure dense/ragged/ragged/dense under the same lease. Expect 5–25 device
ms per state graph, 4–20 device ms per dense likelihood, and up to 20 ms
per ragged likelihood. Require equal finite masks and maximum .006 nat
error. With three compiles, predict 80 useful GPU-ms across timed repetitions,
.04 CPU-h versus .002 cold data preparation, 3.3 GiB anonymous host memory
against a 1.0 GiB floor, and 3.7 GiB device reserve versus a 0.9 GiB floor.
Declare 4.8 GiB host and 4.8 GiB device, two CPUs and 150 s including cold
compiler variance. This gates the ragged emission prototype independently
of any future resident matcher.

The device matcher reuses `gpumatch.match` and requires the original
float64 peak m/z for boundary checks. It starts from resident formula
rows in F0's mass order, keeps native `(peak, ion m/z, item)` edge order,
and derives `item_delta` from valid items with F0's float64 subtraction.
The compact fixture matched all 528 edge indices, residuals and deltas
exactly over seven scans with positive, negative and double charge and
with and without carriers. Test the matcher as a fourth independent graph
in 29562, using `ResidentSpectra` for the original peaks. Predict up to
35 additional compiler seconds, 30 useful GPU-ms, and 0.2 GiB extra
device reserve. Keep the existing lease and retain the other results if
the matcher takes the trial past it.

The ordinary warm wire run previously took 6.50 s, including 5.55 s of
input wait. The original four-batch plain trace measured 39.60 ms of GPU
kernels and 2.39 ms of H2D. Those transfer and kernel totals cover the
plain trace only. The full matched device and host attribution jobs are
29553 and 29554. They are queued behind shared admission.

[Attribution driver](../../data/tmp/makefast_eval_20261128/f0_resident_attribution.py) ·
[Host-only py-spy driver](../../data/tmp/makefast_eval_20261128/f0_host_attribution.py) ·
[Ragged likelihood](../../data/tmp/makefast_eval_20261128/f0_ragged_likelihood.py) ·
[Device matcher](../../data/tmp/makefast_eval_20261128/f0_ragged_match.py) ·
[CPU fixture verification](../../data/tmp/makefast_eval_20261128/verify_f0_ragged.py) ·
[Ragged CUDA driver](../../data/tmp/makefast_eval_20261128/profile_f0_ragged.py).

### 2026-11-28 — Host-only attribution

Job 29554 produced all 115 wire batches for 21,151 NP500 pairs in 12.09 s
with 6.93 CPU-s and .492 GiB peak anonymous memory. It was a separate
process with no GPU pinning or backpressure. Worker clocks recorded 5.64 s
in MolStore page advice, 3.82 s in F0 match and pack, 2.39 s in record
projection and .078 s allocating buffers. The MolStore reported
`computed=False`.

py-spy captured 624 samples with zero errors. Of those samples, 150 were
in read-ahead, 195 were under batch addition and 93 were under record
projection. Numba specialization or cache setup accounted for 99 of the
addition samples and 13 of the projection samples. This is host evidence
under that job's page residency and compiler state. The 6.50 s warm GPU
run's 5.55 s of loader wait is a separate measurement.

[Host receipt](../../data/tmp/makefast_eval_20261128/f0-host-attribution.json) ·
[py-spy samples](../../data/tmp/makefast_eval_20261128/f0-host-pyspy.raw).

### 2026-11-28 — Matched padded resident replay

Job 29553 warmed and read the same 21,151 NP500 pairs through all 115
wire batches, then read the same batches preloaded on the device. Both
finite masks agreed. Maximum paired difference was 1.1921e-6 nat. The
run shared the GPU with other workloads.

| Quantity | Ordinary wire | Resident wire |
|---|---:|---:|
| Untraced warm wall | 11.64 s | 9.90 s |
| Warm pairs/s | 1,818 | 2,137 |
| Loader wait | 3.26 s | 0.00016 s |
| Worker record projection | 1.53 s | 0 s |
| Worker match and pack | 2.23 s | 0 s |
| Worker read-ahead | 0.78 s | 0 s |
| Traced H2D | 0.030 s | 0 s |
| Traced D2D | 0.0094 s | 0.0104 s |
| Traced GPU kernels | 9.18 s | 9.38 s |

The worker, loader and CUDA timings have overlapping intervals. The
traced passes launched the same 123,250 GPU kernels. CUTLASS GEMMs
accounted for 3.99 and 4.29 s respectively. The 1.365 GiB of padded
resident buffers took 5.43 s to stage, with .054 s measured by per-copy
CUDA events. Including staging, the repeated-device trial cost 15.33 s.
This excludes fresh model loading and graph compilation. The job peaked
at 2.86 GiB anonymous memory and 2.81 GiB of Torch reserve.

The same matched pairs used 18.63M real fragment–scan rows across 56.89M
slots, 6.72M real formula–scan rows across 56.89M slots, and 4.24M peak
edges across 9.87M slots. This experiment removes the repeated host
collation and upload, with padded device math retained. The separate
ragged CUDA kernel comparison remains 29562.

[Matched receipt](../../data/tmp/makefast_eval_20261128/f0-resident-attribution.json) ·
[Ordinary CUDA trace](../../data/tmp/makefast_eval_20261128/f0-host.cuda.json) ·
[Resident CUDA trace](../../data/tmp/makefast_eval_20261128/f0-resident.cuda.json).

### 2026-11-28 — Fixed-batch ragged CUDA

Job 29562 used 78 real pairs in a 192-pair slot batch from the signed
NP500 tape. With the same structure state buffer, the original
likelihood took 9.99 and 11.08 ms in the two timed windows. Ragged
likelihood took 3.83 and 2.98 ms. Its maximum scan error was 1.4305e-6
nat against both the split dense reader and the unsplit serving
function. Encoding the same structures took 80.62 and 78.34 ms.

On the same batch, the device matcher took 2.40 and 2.33 ms. All 33,741
real edges matched bit-for-bit, including residuals and item deltas.
The matcher and likelihood timed separately. The ragged likelihood
consumed the host match edges and reused the ready item validity
table. Whole-panel runtime and the T4 gate remain open.

[Ragged CUDA receipt](../../data/tmp/makefast_eval_20261128/f0-ragged-fixed-batch.json).

### 2026-11-28 — Reuse directed cut messages during encoding

The state encoder took about 79 ms on the fixed 64-atom batch. Each
fragment's cut slot computes the same neural activation for a given
oriented bond. Compute it once per directed bond, index it from each
original cut slot, and keep each fragment's three slots in the same
reduction order. The old encoding and the treatment use the same trunk,
fragment masks, capacities, parameters and BF16 context. Compare both
against the unmodified F0 likelihood on exactly the 78 pairs from the
CUDA attribution. Report both the state error and the maximum scan
error against the unsplit serving scorer.

Predict a 10–25% encoding service reduction. The trunk's existing
attention and feed-forward arithmetic stays in the measured encoding
time. Expect 3–5 useful GPU-s, .030 CPU-h including compilation versus
.002 CPU-h for the fixed input and its bond lookup, 3.5 GiB anonymous
host memory versus a 1.3 GiB minimum, and 4.0 GiB device reserve versus a
1.3 GiB minimum. Use 4.8 GiB host and GPU declarations, two CPUs and a
115 s lease. Initially require a maximum pair error of .006 nat, with
the exact observed maximum in the result.

The fixed CPU fixture replaced 1,885 fragment cut requests with 108
directed bond messages. All states and likelihoods in that fixture
were bit-identical. The paired BF16 CUDA job is 29604.

[Directed cut message driver](../../data/tmp/makefast_eval_20261128/profile_f0_shared_cuts.py).

Job 29604 replaced 281,364 real cut requests with 4,538 directed
bond messages. Encoding took 61.80–61.98 ms against 65.29–66.02 ms,
about a 6% reduction. Maximum scan delta against the unsplit reader
was .002115 nat. The BF16 change exceeds the tight 1.4305e-6 nat
raw F0 witness bound. Peak anonymous memory was 2.0 GiB and Torch
reserve was 2.18 GiB. The release continues to use the frozen path.

[Directed cut CUDA receipt](../../data/tmp/makefast_eval_20261128/f0-shared-cuts.json).

### 2026-11-28 — F0 FLOP accounting and roofline

The F0 gate now measures at least 40% of a 150–200 BF16 TFLOP/s
reference on the two FFNs and less than 0.30 s for their useful work
on the signed sample. The pooled 1M pairs/s target is retired for F0.
The panel wall target remains five minutes.

The tape and checkpoint digests, MolStore generation, fragment cap
and real peak counts match the prior resident replay. Count one
multiply and one add per term. The 8,238 draws have 257,961 atoms,
266,199 tokens including molecule tokens, 9,147,820 active directed
atom pairs and 8,263,211 capped fragments. The 17.1603 TFLOP is all
structure-side work. The spectrum-conditioned share of that total
is zero.

| Dependencies | Operation | TFLOP on the signed tape |
| --- | --- | ---: |
| Drawing | Atom FFNs, 10 layers | 11.1652 |
| Drawing | Active off-diagonal pair FFNs, 10 layers | 5.9951 |
| Drawing | Triangle, self-attention, null attention, outer and inputs | 15.0278 |
| Drawing | Fragment pooling, cut, formula, FFN and output | 14.2241 |
| Scan | Acquisition, gain/bias, mass grid and noise GEMMs on 42 scans | 0.000165 |
| Drawing and scan | Emission linears on 18,626,396 fragment–scan rows | 1.6212 |

The row-counted dense drawing implementation uses 46.58 TFLOP
on the real geometry, including 0.169 TFLOP for diagonal pair
FFN outputs that are masked out. The table counts dense matrix
operations. It excludes normalization, nonlinearities, matching,
likelihood reductions and memory traffic. The 17.16 TFLOP requires
85.8–114.4 ms at the stated reference and 214.5–286.0 ms at 40%.
The 5.995 TFLOP active pair FFN share alone allows 74.9–99.9 ms at
40%. For the complete 46.58 TFLOP of one cold drawing encode
plus 1.62 TFLOP of emission linears, 150–200 TFLOP/s implies
241–321 ms before remaining math and data movement. This is an
arithmetic projection for the present operations.

An encode per scan would cost 103.04 TFLOP on this tape. The stock
reader already groups each drawing's scans into a batch and
uses `spec_row` to select one fragment state for each scan. It can
repeat an encode when scan or edge capacities split a drawing
across batches. The observed four bucket counts imply 16.44 TFLOP
of dense atom FFNs and 11.64 TFLOP of dense pair FFNs, 28.08 TFLOP
in total. Job 29671 counted one structure state for every drawing
and zero repeated encodes on all 115 wire batches. Padding inflated
the two FFNs by 64% relative to the active work. The remaining reuse is
independent encoding and likelihood schedules, reuse across reads,
and removing work on padding.

The reusable result is the capped fragment state after emission's
query-free layer norm. BF16 values for the complete tape occupy
2.115 GB. Materializing a copy per fragment–scan row would occupy
4.768 GB. A resident scorer can gather states in bounded ragged
tiles by drawing and fragment offset. On the scan side, FiLM
parameters, the mass grid and noise logits can be computed per scan.
The learned acquisition-conditioned FiLM followed by the nonlinear
emission keeps both linears in the joint path. An algebraic rewrite
of the BF16 operations requires score parity. Null cross-attention
in this F0 trunk has one always-visible learned token, so a cached
per-layer null update is another mathematically exact operation
pending same-precision checks. Training and writer conditioning
have more than one token and use the full attention path.

[Signed work receipt](../../data/tmp/makefast_eval_20261128/f0-flop-accounting.json) ·
[Accounting driver](../../data/tmp/makefast_eval_20261128/f0_flop_accounting.py) ·
[Drawing reuse audit](../../data/tmp/makefast_eval_20261128/f0-encode-repeats.json) ·
[Reuse audit driver](../../data/tmp/makefast_eval_20261128/count_f0_encode_repeats.py).

### 2026-11-28 — Compact pair FFN roofline probe

Measure the 64-atom fixed CUDA bucket again. Capture each layer's
real input to the pair FFN, and time the ten stock BF16 FFNs and
ten FFNs restricted to their active off-diagonal rows, alternating
CUDA graphs. Charge compaction and restoration to the treatment.
The original residual, atom path and likelihood still read the
same layout. An independent paired full-F0 score check uses the
same weights and spectra, with equal finite masks and max score
delta at most 1e-5 nat. A single bucket can falsify the proposed
implementation. Full-tape gate measurements require all buckets.

The dense fixed shape has 196,608 pair slots, or 128.85 GFLOP for
the ten pair FFNs. Expect 0.03–0.08 TFLOP of useful work per
pass, with an analytic GEMM minimum of .15–.53 ms before memory
movement under the 150–200 TFLOP/s reference. Predict 0.5–4 ms
per isolated graph, 1–2 useful GPU-s including the full controls
and warm-ups, and .018 CPU-h versus .001 CPU-h for the signed
batch assembly. Predict 2.8 GiB anon against a .95 GiB floor and
3.8 GiB reserved GPU against a 1.4 GiB floor. Declare 4.2 GiB
host/device, two CPUs and 100 s including compiler variance. Job
29670.

Count actual drawing IDs per wire batch in a separate CPU-only
pass on the signed tape. Expect 6.93 CPU-s from the previous
profile and at most 45 s elapsed including imports and page
faults. Use 1.2 GiB, one CPU and no GPU. Job 29671.

[CUDA probe driver](../../data/tmp/makefast_eval_20261128/profile_f0_pair_ffn.py).

Job 29670 held 90,486 active pair rows in 196,608 dense slots.
Across the alternating ten-layer update graphs, dense took
9.93–10.85 ms and compact took 4.72–4.82 ms. Compaction achieved
12.31–12.55 effective TFLOP/s on 59.30 GFLOP of active pair
FFNs, or about 6–8% of the stated reference. The timed range
includes gather, layer norm, activation, residual and restoration.
The isolated graph used actual layer inputs, independently of
propagated errors. Maximum pair-state delta was 1.0.

The full scorer retained the finite mask, with a .0059209 nat
maximum scan delta against the stock wire control. This exceeds
1e-5 nat. The compact scorer requested Inductor precision cast
emulation and the stock wire control used its normal compiler
options. That comparison gates the complete alternative. It
does not isolate the reason for the score delta. The compact
treatment changes GEMM row dimension and lowering. No serving
change follows. Scope wall was 73.47 s, anon peak 2.62 GiB and
Torch reserve 3.21 GiB.

Job 29671 ran the full batch audit in 8.06 wall-s, using
6.42 CPU-s and .487 GiB peak anonymous memory. The measured
reuse and FFN cost establish which optimizations can still
deliver work reduction on this tape.

[Paired compact FFN receipt](../../data/tmp/makefast_eval_20261128/f0-pair-ffn-roofline.json).

### 2026-11-28 — F0 resident record projection and device packing

Stage the selected MolStore drawings in row order once. Project
F0's capped fragments into contiguous typed tables, then upload
the compact table and scan columns before matching. Send only
drawing/scan/instance descriptors to reconstruct a bucket.
Device gathers and scatters reconstruct the original wire
format. The searchsorted matcher supplies the native sorted edges
and item deltas, with fixed capacities and overflow counters.
The treatment does no per-batch page advice or CPU peak matching.
The cached Numba cut-side projection still runs once during
staging. The existing 39.60 ms CUDA trace covered four batches,
and its duration does not account for the full 6.50 s replay.

On the fixed CPU fixture, all 38 wire fields are bit-identical
except for equality of NaN padding. The seven scans exercise
395 edges, three charge cases, optional carriers, active F0
fragment capping and unused drawing and scan slots. Deliberately
undersized buffers report overflow.

Charge stage and upload for the full 8,238-drawing panel. For the
78-pair native 64-atom bucket, compare all wire fields and scores,
using identical instance order and matched precision. Time device
pack and F0 separately. The production batch planner's overflow
retry and full-panel graph schedule are separate gates.

The drawing tables are about 260 MB before upload. Predict
3–12 CPU-s for scan-independent projection and at most 0.3 s
upload, against a 260 MB payload and about 40 ms minimum from
local storage plus copies on warm pages. Expect 2–8 ms for a
device pack graph and 1–3 useful GPU-s across paired loops.
Predict 2.7 GiB host anon against a .8 GiB floor and 3.6 GiB
Torch reserve against a 1.6 GiB floor. Declare two CPUs, 4.5 GiB
host and 4.5 GiB device, with 125 s for two compile paths. Job 29678.

A CPU-only pass measures first and repeated projection on the same
8,238 drawings. Predict 3–12 CPU-s per pass, .85 GiB anon peak
against a .35 GiB typed-table floor, one CPU, 1.55 GiB declared
memory and 45 s for imports and page faults.

[Packed projection](../../data/tmp/makefast_eval_20261128/f0_resident_pack.py) ·
[CPU fixture verification](../../data/tmp/makefast_eval_20261128/verify_f0_resident_pack.py) ·
[CUDA probe](../../data/tmp/makefast_eval_20261128/profile_f0_resident_pack.py).

Job 29679 built a 345,886,903-byte table covering 8,238
drawings, 8,263,211 capped fragments and 3,122,991 formula
rows. The first pass took 8.30 wall-s and 3.48 CPU-s. The
repeat took 6.24 wall-s and 2.60 CPU-s. The scope peaked at
.920 GiB anon. The projection pays this wall cost once per
resident table. Its measured cold wall alone exceeds the
older 6.50 s repeated wire read, so a cold speed claim
requires the amortized reuse and GPU packing measurements.

Additional fixtures matched 12 edges with tied formula masses
and adjacent representable values around absolute, ppm and
precursor bounds. Descriptors check scan availability, peak
capacity, charge and wire integer widths. The full-panel
planner must use accepted edge counts for native batch
boundaries and raw search-window counts for device capacities.
Window candidates include rejected rows. Keep overflow checks
on every descriptor and verify slot coverage before returning
scores.

Job 29678 remains queued behind the controller's protected
job 29587, which waits on VRAM. The earlier CUDA matcher
already matched all 33,741 edges on the same 78-pair batch.
CUDA parity and elapsed time for the complete resident packer
remain pending.

[Full-panel stage receipt](../../data/tmp/makefast_eval_20261128/f0-resident-stage.json) ·
[Stage driver](../../data/tmp/makefast_eval_20261128/profile_f0_stage.py).

Job 29678 passed after admission. It projected the full drawing
table in 6.42 s and uploaded the table and spectra in 0.376 s.
On the 78-pair bucket all 38 wire fields matched the native
packer, with zero overflows. Resident device packing and matching
took 0.99–1.57 ms. Native scoring took 62.22–62.92 ms and
scoring the resident-produced wire tensors took 62.07–62.85 ms.
The repeated BF16 scores had the same finite mask and maximum
absolute delta 4.7684e-7 nat. The run peaked at 1.98 GiB
anonymous memory and 3.39 GiB Torch reserve.

Publish the packer as `casmi.one.fread_resident` with separate
tests for native wire equality and numerical boundary matching.
Replay the same GPU bucket against this module, including the
host-side descriptor checks and device overflow receipt. Use
the same resource declarations and a 75 s limit against the
29.15 s prototype attempt. Job 29684. The public F0 reader continues to
use its validated schedule until a resident schedule has
full-panel parity and timing.

[Resident packer](../../src/casmi/one/fread_resident.py) ·
[CUDA packing receipt](../../data/tmp/makefast_eval_20261128/f0-resident-pack.json) ·
[Library replay driver](../../data/tmp/makefast_eval_20261128/profile_f0_resident_pack_library.py).

### 2026-11-28 — Whole NP500 resident F0 replay

Reuse all 115 stock descriptors on the signed 21,151-pair NP500
tape and retain the original atom buckets. Stage the whole panel's
drawings and scans once. For each of the four shapes, compile
fixed-capacity device packing and stock F0 scoring. Require all 38
wire fields to match over the full tape, all overflow counts zero,
each pair ID scored once, matching finite masks and max 1e-5 nat
against the streamed raw-wire reference. Alternate stock resident
and compact resident graphs and time the streamed stock lane
separately. Record the cost of building the native reference
schedule separately. This profile amortizes an already-built
schedule and cannot qualify cold release planning.

Prior resident kernels used 9–10 GPU-s per pass on the shared
5090. Predict 35–75 useful GPU-s for timed loops and qualification,
and up to 75 s of compilation and staging. The stock wire reference
needs 1.365 GiB device payload, the compact table .322 GiB and the
one-bucket comparison took 3.39 GiB reserve. Allow 8.5 GiB device
for all four captured shapes, 5.5 GiB host against a 2 GiB floor,
two CPUs and 195 s including I/O and compile variance. Job 29693.

The library-bound fixed-batch replay 29684 passed all 38 wire
fields with zero overflows and max 7.15e-7 nat F0 error.
Packing took 1.005–1.080 ms. The full-panel run 29693 awaits
admission behind the protected GPU job.

[Library replay receipt](../../data/tmp/makefast_eval_20261128/f0-resident-pack-library.json) ·
[Full panel replay driver](../../data/tmp/makefast_eval_20261128/profile_f0_resident_full.py).

### 2026-11-28 — Persist unconditioned F0 states

F0 calls the trunk at t=0 with one learned null token and no
spectrum. Fragment states then use atoms, pair values, the
molecule token and capped drawing fragments. Spectrum
conditioning begins in `Forward.items` with acquisition and
FiLM. Mass interpolation, peak noise and likelihood depend on
the scan. Cache the BF16 fragment states before those operations.

The state store uses a digest of the checkpoint, MolStore
generation, encoder implementation and numeric runtime, bucket
layout and ordered drawing/fragment counts. It publishes only a
complete ragged mmap. Reopening and staging must never call
the encoder. Test bitwise state round trips and paired F0
likelihood on the signed 78-pair bucket. Apply the 1e-5 nat and
finite-mask gate there. Full-panel issued-byte qualification
remains a separate release replay.

For the fixed-batch test, expect 5–25 MB of real fragment
states, 1–5 useful GPU-s, .016 CPU-h including compile versus
.001 CPU-h for verified batch construction, 2.0 GiB anon
and 3.6 GiB device against 0.9 and 1.4 GiB floors. Declare
4.5 GiB host and 4.8 GiB device, two CPUs, 95 s. The full
NP500 tape would use 2.115 GB of BF16 state data. W1 requires
bounded staging if its state table exceeds device memory.

[State store](../../src/casmi/one/fread_states.py) ·
[State-cache CUDA driver](../../data/tmp/makefast_eval_20261128/profile_f0_cached_states.py).

The 78-pair test (29696) persisted 48 drawings in 25.81 MB.
Warm reopening skipped the encode function and returned
bit-identical fragment states. Encoding took 34.06–34.55 ms
in the same CUDA process. Resident gather and ragged
likelihood together took 1.54–1.73 ms, with a max score delta
of 1.43e-6 nat against stock F0 and matching finite masks.
Publishing took .302 s including data digests and sync,
reopening .46 ms, and uploading 5.79 ms. The attempt used
1.98 GiB anon and 2.41 GiB reserved device memory.

Build the signed NP500 panel store using each distinct drawing
once in the existing atom buckets, with no peak matching in
the encoder. Replay the unchanged native wire schedule with
stored states, so the consumer reads no drawing neural work
and preserves the likelihood law. Compare all 21,151 scan
scores to the native wire path with the adopted tolerance.
Charge preparation, hash verification, storage and reopen.
Alternate repeated native and cached reads to expose the
incremental warm wall. The first cache-only lane retains host
packing. Combining it with complete resident packing requires
that separate parity gate.

The 115-batch resident packing run 29693 had no capacity
overflows but failed the full wire equality assertion. Keep it
out of the panel cache comparison until the field and inputs
are isolated.

Expect 35–65 useful GPU-s across encoding and repeats, 2.115 GB
of BF16 disk payload, 4–5.5 GiB device reserve against a
3 GiB floor, and 2.8–3.5 GiB host anon against a 1.0 GiB floor.
Allow 185 s for four encoding and four likelihood compile
shapes, verification and I/O. Declare 5 GiB host, 6.5 GiB
device and two CPUs. Job 29707.

[Fixed-batch state cache receipt](../../data/tmp/makefast_eval_20261128/f0-state-cache-fixed-batch.json) ·
[Panel state-cache driver](../../data/tmp/makefast_eval_20261128/profile_f0_panel_states.py).

The first panel attempt built and published all 8,238 drawings
in 123.98 s including four cold encoder compiles. Increase the
attempt limit to 245 s to cover cold likelihood compile and
paired timing. This changes the admission time limit only.
A native padding audit (29711) also found stale values in masked
legacy edge slots of eight of the 115 batches, a likely contributor
to the raw wire mismatch in 29693. A future packing comparison
must require identical masks and compare valid edge payloads.

Job 29707 reopened the complete store in .195 s. All 21,151
pairs kept the native finite mask, but maximum score error was
.0113349 nat. This fails the qualification gate. The first
cached likelihood took 45.10 s including four cold compiles.
The replay stopped before warm timing. Keep the pinned release
path.

Isolate the result by running the same real batch through each
bucket's native scorer, freshly split encoder and likelihood,
disk-restored states, and a native compiled graph that also
returns its fragment tensor. Compare a dense and ragged likelihood
from the tapped state. No state-table rebuild is required.
Expect under 10 useful GPU-s, 2–3 CPU-min mostly compiling,
3.0 GiB anon against a 1.0 GiB floor and 3.5 GiB reserve against
a 1.5 GiB floor. Use two CPUs, 4.5 GiB host, 4.8 GiB device and
190 s. Job 29714.

[Full panel state receipt](../../data/tmp/makefast_eval_20261128/f0-state-cache-panel.json) ·
[State-split comparison driver](../../data/tmp/makefast_eval_20261128/check_f0_state_split.py).

### Keep the native packing when building the state store

29714 completed three buckets before the compile time limit.
On those native batches, the split encoder and tapped scorer
returned identical kept fragment states. The old disk store
differed by up to .03125 in BF16 state values in two buckets,
while fresh split likelihoods differed from the native joint
scorer by at most 8.35e-7 nat. The ragged likelihood on the
tapped states differed by at most 1.08e-6 nat.
[State split receipt](../../data/tmp/makefast_eval_20261128/f0-state-cache-split.json).

Build on the original native wire batches and bind candidate
and spectrum digests to the resulting store. Predict zero
retained BF16 bit differences against an independent tap of
the joint scorer across all 115 native batches, and maximum
score error at most 1e-5 nat with equal finite masks across
all 21,151 pairs. Compare warm native and cached wall in one
process before running the independent tap. The full unchanged
likelihood still includes padded work, and the read still
packs on the host. Keep the compact pair probe retired.

The audit needs one native encoding of each drawing plus the
usual likelihoods. Allow 30–60 useful GPU-s and 8 CPU-min
including cold compiles, and 430 s total including I/O. Expect
3.5 GiB peak anon against a 1.0 GiB floor and 5–6 GiB device
reserve against a 3 GiB floor. Declare 5.5 GiB host, 7.5 GiB
device and two CPUs.
[Native-layout state driver](../../data/tmp/makefast_eval_20261128/profile_f0_panel_native_states.py).

After 29762 passes, time score-only dense and ragged reads on
the same GPU-resident native tapes and state store. Transfer each
wire batch once at setup. Keep the original row/scan packing,
give each bucket enough fragment and formula rows for its
largest real batch, and capture both likelihoods. Require zero
capacity overflows, equal finite masks and at most 1e-5 nat
against the saved native control. Compare against the 0.3 s
target and report staging and compilation separately.

The 1.62 TFLOP of emission linears have an 8–11 ms ideal
arithmetic time at 150–200 TFLOP/s. The stored tensors, emission
and reductions incur memory traffic and the replay still makes
per-bucket static buffer copies. Predict 10–25 useful GPU-s
including compiles and interleaved repetitions, with about
1.37 GiB wire and 1.97 GiB state payloads. Expect 6–8 GiB
device reserve and 3.5 GiB host anon against those device
payloads and a 1.0 GiB host floor. Allow 250 s including eight
bucket compilations, declare 5.5 GiB host, 9 GiB device,
and request two CPUs.
[Device-resident scoring driver](../../data/tmp/makefast_eval_20261128/profile_f0_cached_device_panel.py).

Job 29779 depends on a successful 29762 full-tape parity audit.
