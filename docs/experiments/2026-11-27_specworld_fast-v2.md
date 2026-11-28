---
date: 2026-11-27
line: specworld
arm: fast-v2
status: completed
result: "Matched varied B16 joint warm wall fell from 622.69 ms to 177.06 ms with host read-ahead and 124.17 ms with exact resident molecules (8.267 GiB bank). The joint and judge epoch and cold-compile targets remain unmet."
---

## 2026-11-27: fast-v2 (specworld)

Joint and judge target one eligible training epoch per 720 s, 70% GPU busy over the lease, and less than 45 s cold compilation. This record begins with joint while the phase-two judge owner finishes its merge.

### Prediction and controls

Fast-v1 measured 54.42 ms warm wall with the monolithic B16 Inductor objective
(28296), but cold compilation took hundreds of seconds. The signed grouped eager
path used roughly 5,159 launches/update in the grouped trace and cut the isotope
matcher from 23.07 to 10.62 ms/update. Hypothesis: independent fullgraph regions
for encoders, fragment encoding, physics evidence and judge fuse most of the
launch-heavy work without paying to autotune one large joint graph. The baseline
is signed grouped eager at the same B16, cell budget, objective and training
flags. B16 retains the declared square-root LR scaling used in fast-v1.

Check both fixed signed B16 BF16 loss/gradients against independent-fragment
eager and varying tight-bucket training updates. Isolate Inductor cache for cold
training, and separately report compile-bearing update wall and warm kernel
interval union. Expect the cold profile to produce stable shapes before the warm
window and use <45 s in compile-bearing updates. The active-kernel floor from
28296 and the matcher delta suggest roughly 42 ms before loader overhead.
Measure eligible owners and wall separately from literal V4 coverage. No quality
read or held panel.

The cold training profile executes 17 optimizer updates, minimum ~.7 active GPU-s
at 42 ms each. Allow up to 12 GPU-s including instrumented kernels and first-use
Triton work, .15 CPU-h for compilation on four CPUs, expected 4 GiB peak anon
against a 6 GiB cap, and 12 GiB reserved device capacity as in 28296. The parity
read is two signed B16 forward/backward passes (<1 GPU-s minimum, up to 8 GPU-s
including first use), .15 CPU-h compilation allowance, same resource limits.

Measure host packing separately on 48 varying tight batches (no CUDA and no
pinning). The minimum is one slate and one graph/peak assembly per live row or
view. Budget .02 CPU-h, about 3 GiB anon expected with a 4 GiB cap.

Host profile 28371 measured 26.93 s for 688 owners over 48 varied updates.
Fragment reads and derived geometry consumed 21.75 s of that window. Time the
native parent search, complementary fragment lookup, and packed column reads
separately on 16 matching batches. Budget .01 CPU-h, 4 GiB, zero GPU-s.

Whole-component regional compilation missed the cold target. The first
update (28365) spanned 131.94 s, and a later shape entered a long compile
before the 180 s cap. Stable sampled CUDA stream spans were 64–109 ms and
varying-batch loader waits were 504–655 ms after the prefetch was consumed.
The fragment breakdown (28376, 228 owners) measured 0.68 s for parent search
and 0.85 s for complement lookup in 10.51 s of `read_fragments` wall. Native
slice lookup is cheap because it does not touch the mapped storage. This
rules out a parent-only sidecar as the primary fix. Measure ahead-of-use
reads using the existing packed-store readahead on 48 tight batches, under
.02 CPU-h, a 4 GiB host cap, and no GPU-s.

The smaller compilation arm reuses unbound attention, cascade and judge
block graphs across layers and regions, and compiles isotope preparation
independently. First isolate B16 cold and warm compute on one signed repeated
batch, with the same 17 updates and 4-CPU grant. Expect up to 45 s compilation,
7 GPU-s, .07 CPU-h, about 4 GiB host anon and 5 GiB allocated VRAM. Reserve
6 GiB host and 8 GiB VRAM. Follow with signed parity after the profile.

The read-ahead A-B-B-A comparison uses four non-overlapping windows from
separate permutations and reports major page faults, parent CPU and elapsed
wall (up to .04 CPU-h and zero GPU-s total). Separately count unique native
molecular rows and their bytes from existing offsets. This CPU estimate needs
one signed roster load and O(rows) offset lookups, .01 CPU-h and 3 GiB.

The repeated B16 probe of smaller blocks (28380) completed. First-update
compile-bearing wall was 50.46 s. The last three traced updates used 105.44
ms active kernels and the five warm update intervals had a 164.71 ms wall
median (64.0% warm active/wall). There were no warm recompiles on the repeated
shape. The card was shared, so run an interleaved treatment and control before
attributing warm deltas to compile. This cold and fixed warm arm missed both
targets. Check signed parity anyway to identify valid boundaries for the next
arm, using the same resource estimate as the prior signed parity prediction.

Raw offset accounting (28383) found 1,116,658 distinct signed truth or rival
rows and 30.18 GB in the existing columns. Staging the entire raw roster on
this card would leave inadequate activation memory. A future resident path
would need only the actual chosen K16 rows and compact storage or paging.

Packed read-ahead A-B-B-A (28381) ran 48 tight B16 batches per arm.
Baseline wall was 28.58 and 28.18 s for 672 and 638 owners. Read-ahead was
7.55 and 7.21 s for 671 and 701 owners (3.84x combined owners/s), and major
faults fell from 67,767 to 4,537 total. Different windows vary by work, but both
arms replicated the direction and most loader wall remains too high for the
training target. The collator now reuses `PackedStore.read_ahead`. Fragment
complements also use native lookup and all-cuts reads avoid a redundant copy.

Compare signed varied GPU profiles with and without read-ahead. Each arm performs
33 updates with existing BF16 eager and B16 tight planning, under 5 GPU-s
and .04 CPU-h. Minimum work is 33 forward/backward/AdamW updates and the
native graph/peak bytes for the emitted owners. Reserve 6 GiB host with 4 GiB
anon expected and 8 GiB device with 5 GiB expected allocator reserve.

Test whether two or four shared collation threads improve the residual
read-ahead CPU path. Run 48 varying tight batches per arm with one existing
packed mmap, no duplicated graph store and distinct workload windows.
Expect 1,920–2,100 total owners, up to .04 CPU-h, 4 GiB host and zero GPU-s.

Measure the lower bound from launch removal alone on matched repeated BF16
B16 with shared `BucketStep` CUDA capture. Eager and replay alternate within
one lease with the same weights and optimizer buffers, with dropout and truth
deletion active. This is a kernel feasibility read. It does not represent the
varying-geometry loader. Minimum is 38 exact optimizer updates (~4 GPU-s at
prior active time). Allow up to 10 GPU-s, .02 CPU-h, peak host anon 4 GiB and
peak allocated 6 GiB, reserved 6 GiB host and 8 GiB GPU.

Signed B16 smaller-region BF16 parity passed (28389). Total loss was
5.39987755 eager independent versus 5.40012741 compiled grouped, and max
parameter-gradient absolute delta was .001953125. The first parity pass
with an already populated disk cache took 14.05 s.

The production-shaped read-ahead eager profile (28393) processed 464 owners
in 33 updates. Nine warm intervals had a 187.70 ms median, with 145.37 ms
CUDA stream span and 108.64 ms active kernels in the three-step trace. The
warm wall and trace windows differ. Mean logging-window loader wait was
20.38 ms, peak GPU reserve 6.13 GiB, and full profile process busy was 10.37%
including setup. This is evidence of residual GPU and host cost even after
reducing I/O. Move the packed read before both spectral collations to overlap
it with their CPU work. The paired update cost and reservations are unchanged.

Count only the selected signed K16 union, once per eligible owner. Estimate
.01 CPU-h and 3 GiB host, with zero GPU-s. Use row counts and existing
columns to predict the exact lossless compact input size before considering
any new persistent payload.

Selected K16 accounting (28398) found 408,470 rows serving 2,701,604
roles, 233.04M fragments and 10.72 GB raw columns. Half of all role
occurrences address 42,997 rows. This smaller exact row set changes the device
residency decision. Packed residency is plausible after accounting for derived
geometry and peak storage, with room to measure an 8 GiB activation envelope.

The two-thread host preload control (28394) packed 700 owners in 5.56 s,
compared with 685 in 7.31 s and 669 in 8.12 s on one thread. Four threads
were slower (691 in 8.58 s). Readahead alone misses the host throughput target.

CUDA replay probe 28397 stopped at a host scalar creation in analog peak
alignment. Allocate the same scalar on the precursor's device using
`new_full`, preserving its dtype and threshold. Retry the same signed workload
and resource bound. This addresses a capture blocker independently of the
regional compiler.

Replay retry 28401 captured after .89 s of warmup and replay setup. The
alternating B16 eager arms took 173.86 and 175.50 ms/update, and replay took
168.95 and 170.98 ms. Active kernel intervals were 151–163 ms in the same
contended lease. Launch removal alone saved about 3% of warm wall there.
The repeated-block compile and fixed CUDA replay are both diagnostic arms.
Production retains its existing execution modes while we land packed
read-ahead and the capture-safe scalar operation.

Retest SpecWorld CPU and CUDA fixtures on the merge candidate. The CUDA
minimum is the existing four fixture calls and compilation probes, under
20 GPU-s and .03 CPU-h, expected peak host anon 1.7 GiB with a 3.5 GiB cap
and 3 GiB device reservation. A final paired varied profile uses the
previous 33-step arms and caps. The sequential arms see shared page cache.

### Formula-axis ion preparation prediction

The previous grouping sped up the matcher but still built dense carrier
counts, eligibility, mass and envelopes at F fragments. Prepare those
fixed quantities once on U neutral formulas. Gather only eligibility back
before the original per-fragment softmax, apply each fragment live mask
there, and pass the compact masses and envelopes straight to the matcher.
A masked representative must still supply physical geometry for live
members. Predict signed parity and a reduction in geometry memory traffic
at matched B16, with no recipe or probability change. Measure two signed
passes and focused CPU/CUDA fixture coverage. Parity needs <1 GPU-s for the
passes, <8 GPU-s with first-use kernels, .02 CPU-h, 5 GiB host and 8 GiB
reserved device. The CPU fixtures use .01 CPU-h and a 3 GiB cap.

### Joint read-ahead merge evidence

Matched varied-eager profile 28412 processed the same 464 signed owners and
33 updates in each ordered arm. Packed prefetch reduced warm wall median from
622.69 to 177.06 ms and mean loader wait in the nine-update measurement
window from 320.09 to 36.45 ms. Warm CUDA stream medians were 192.16 and
128.05 ms. Active kernels were 90.77 and 72.35 ms/update in the three-step
trace, with profiled full-process busy 6.75% and 11.69%. Both peaks were
6.13 GiB reserved. The windows and wall statistics differ, and neighbouring
GPU work varied. Both arms missed the full-epoch throughput target. The first
arm used prefetch and the second could reuse its cached pages.

Tests passed on the loader change (169 CPU tests, 28406, and four CUDA tests,
28409). The regional code remains a measured prototype, not a production
switch. Use the [results, scripts and regional patch](../../data/tmp/specworld_fast_20261127/regional-v2/).

### Resident molecule plan

Retain the exact native K16 trees and formula IDs. Stream 10.72 GB of selected
source columns into device storage once, preserving the original square
pair-code stride and two membership bit words. Persist only new WL hashes,
local parent and complement slots, and first formula representatives. Expected
sidecar about 2.8 GB. Assemble only the current atom/fragment kernel widths on
the device with identical live masks, and keep the existing signed spectrum
collator for this first isolation. Expected device bank about 12.6 GiB before
activations. Minimum prep work is 408,470 derived molecule geometries and a
write of the sidecar bytes. Predict .12 CPU-h and about 2 GiB peak anon for
six workers with a 6 GiB scope. First verify exact tensors from a small native
fixture including a >64-atom molecule and an absent candidate lane.

The native-row fixture passed exact comparison of every molecular field,
counts and representatives on a wide molecule, duplicate row positions and
an absent candidate (28420). The full sidecar uses the CPU queue's default
four-worker ceiling, 6 GiB cap and the same expected work. The capsule
records the source native row and column identities. No new spectra,
chemistry records or held rows are prepared.

After the full sidecar build, compare a resident signed B16 batch directly
with the original CPU-packed batch and then compare fixed-batch BF16 loss and
gradients against the independent-fragment eager reference. The GPU lease
must load the 10.72 GB native bank and derived geometry once. At 24 GB/s
sustained PCIe that transfer alone would take about .57 s, with host mmap
reads and startup measured separately. Allow under 8 GPU-s for the two passes
and setup kernels, .05 CPU-h, 6 GiB host and 21 GiB GPU including activations.
Then profile varying buckets through the same normal trainer entry point.

Formula-axis preparation passed the signed B16 check (28416). Total loss
was 5.39987421 dense reference versus 5.39987612 grouped, with maximum
parameter-gradient absolute delta .00048828. The focused CPU suite passed
34 tests (28415). Profile a fixed B16 A-B-B-A pair at identical inputs to
separate the U-axis geometry cost from shape changes and GPU contention.
Minimum is four groups of 13 optimizer steps. Estimate up to 9 GPU-s,
.04 CPU-h, 5 GiB peak host and 6 GiB device with 6/8 GiB reservations.

Resident staging fuses signed bitword expansion to a bool Triton output,
so memory does not grow by a full int64 molecule mask temporary. Bind
all derived file identities and shape/dtypes in the sidecar receipt.
Run a CUDA fixture for the 66-atom mask, using <2 GPU-s, a 3.5 GiB host cap
and a 3 GiB device reservation to include first-use kernel startup.

The full K16 geometry build succeeded (28421). It wrote 2,767,676,813 bytes
including the strengthened receipt for 408,470 native rows. Its reported
CPU work was 270.58 s with 1.05 GiB peak anon. The already-completed build's
native identities were rechecked before sealing its derived file identities.

After exact signed inputs and BF16 checks, measure 33 varying resident
updates through `train_joint` (24 warm, nine measured). Expect the same
scope and device bank as resident parity, under 7 GPU-s for the model
updates, .06 CPU-h for mapped gather and host spectral packing, and
6 GiB host / 21 GiB GPU caps. Compare with 28412's measured warm windows.

Formula-axis preparation A-B-B-A (28424) held signed B16 and the matcher
slots constant. Warm wall medians were 125.17/99.45 ms before and
118.88/96.10 ms after, a 4.3% average reduction on the shared card. The
reserved peak fell from 3.90 to 3.75 GiB in both paired comparisons.
GPU trace times varied with neighbour load. Ship the exact, localized
geometry reduction and rerun the shared fixtures. The production regional
compile and full-epoch threshold remain open.

The wide-atom CUDA fixture passed (28425). The queued full-bank probes were
replaced with leaner reservations. Keep the high mask word only on the 1.44M
fragments whose molecules exceed 64 atoms, saving 1.73 GiB versus the
233.04M-fragment dense high column. Expected molecule residency is 10.85 GiB.
Reserve 18 GiB for signed parity and 19 GiB for the varying profile, including
headroom beyond the earlier 6.13 GiB model allocator peak.

Narrow the next compile probe to the three physics methods for ions,
continuous evidence and calibrated likelihood, sharing each graph across
right and wrong views. Exclude repeated attention block compilation and
use the newer formula-axis geometry. Run 13 repeated signed B16 updates
with a fresh local Inductor cache. Predict first-update compile under 45 s
without a warm slowdown. Minimum is 13 real updates, roughly 1 GPU-s.
Budget <7 GPU-s, .06 CPU-h, 6 GiB host and 8 GiB device.

Audit exact per-owner molecular shape widths before selecting static regional
buckets. Use all eligible owners and the signed K16 policy. An optimal four-way
one-dimensional fragment partition provides a lower bound on additional
fragment padding before imposing atom and peak widths. Compare to the exact
current window planner on the same owners. Estimate .01 CPU-h, 3 GiB cap and
zero GPU-s.

Before any further device dtype narrowing, audit value bounds once over the
selected native formula and cut-bond columns. The read uses exact native
columns without training. Minimum reads only those selected columns.
Budget .02 CPU-h, 2 GiB host and zero GPU-s.

The selected native values fit exact smaller device dtypes (28444). The
neutral formula counts range from 0 to 120 and local cut bonds from -1 to 87.
Use uint8 and int8 respectively, and int16 native fragment formula IDs. Check
all staged ranges before narrowing and restore the original batch dtypes.

Shape census 28442 found 12,079 tight updates and 1,057 distinct B/A/F
signatures for the complete 169,998-owner permutation. With four static
fragment caps, even the optimal fragment-only partition increases padded
fragment cells by 22.66% before static atoms, peaks or tail slots. Its F624
and F928 classes cover 162,800 owners (95.8%) at B16. The long-tail caps are
F2224/B7 and F8192/B2. These are possible compiler contracts and no caps are
imposed on the live data by this audit.

The three-method physics regional probe (28439) took 53.43 s in the first
compile-bearing update and 148.94 ms warm median on repeated signed B16.
Trace active kernels were 105.84 ms, with 3.51 GiB peak reserve. This probe
also missed the cold and warm requirements and stays outside production.

Full signed resident parity passed (28436). The original CPU pack and resident
pack were exactly equal field by field on B16, including the real and wrong
views and repeated neutral geometry. BF16 total loss was 5.39987755 dense
reference versus 5.39987564 grouped with maximum parameter-gradient absolute
delta .00041199. The full molecule bank occupied 8.267 GiB on device and
loaded in 19.21 s, including signed row selection and uploads. The scope
reported 2.4 GiB peak anon. The resident spectrum path remains the existing
CPU prefetch and was preserved exactly in this read.

Final fixture coverage for the compact resident paths uses the same SpecWorld
CPU and CUDA commands as the previous suite, with one additional wide-atom
GPU check and an identity-replacement guard. Expected peak anon under 2 GiB,
3 GiB device reservation and under 20 GPU-s including compiler fixtures.

Varying signed resident profile 28437 used the same 464 owners and 33 updates
as 28412. Median warm wall was 124.17 ms and mean measured loader wait 1.53
ms, compared with 177.06 and 36.45 ms for host-packed read-ahead. Warm CUDA
stream median was 117.28 ms, active kernels 58.72 ms in the distinct trace
window, peak reserve 13.46 GiB, and bank initialization 19.09 s. The full
short job reported 4.78% NVML process busy including setup. This profile
misses the eligible epoch target. Its remaining wall is dominated by model
computation and dispatch. Atom and fragment masks still use dense bucket
extents at the kernel boundary.

Try the larger B32 recipe using measured resident memory headroom. Set the
cell bound to 524,288 and use square-root B16-to-B32 LR scaling from 4.46e-4
to 6.31e-4. Batch composition and optimizer trajectory change. A clean
wall profile without profiler tracing avoids the trace enrollment cost seen
on B16. Use 24 warm and 12 measured signed varying updates. Minimum is 36
model updates, roughly 6 GPU-s. Allow <12 GPU-s including setup kernels and
.06 CPU-h for bank read and spectra. Reserve 6 GiB host and 21.5 GiB device.
Keep actual full-epoch training separate from this throughput projection.

The combined compact resident and formula-axis stack passed 170 SpecWorld
CPU tests (28454), five CUDA tests (28455), and `casmi.records check`.

The resident B32 varying probe (28456) measured 140.13 warm owners/s over
12 intervals from one 1,024-owner, 36-update profile. Median warm wall and
CUDA stream were 197.95 and 183.85 ms. The throughput alone projects 1,213 s
for the eligible roster, excluding startup, so it misses the epoch target.
Initialization was 17.35 s, mean logged loader wait 2.19 ms, and the profile
GPU-busy reading 15.81% including setup. Reserved peak was 22.06 GiB and the
queue observed 22.7 GiB process VRAM against 21.5 GiB reserved. Future B32
measurements should reserve from the observed device peak.

To isolate compiler work from GPU fusion, test a static, default-mode joint
outer graph with nested reusable attention and cascade blocks on the same
signed B16. This differs from the prior independent regions by retaining
fusion in forward/backward code outside the marked blocks. Expect lower
cold work than the earlier autotuned dynamic full graph. The fixed-shape
pass needs nine optimizer updates (about one GPU-s), with up to eight GPU-s
and .12 CPU-h for first use, 6 GiB host and 8 GiB device reservations. A
warm fixed shape can verify the fusion direction only.

Static outer compilation with nested repeated blocks (28458) succeeded on
one signed B16 shape. Its first update spanned 111.03 s and the four warm
intervals were 78.43 ms wall median and 64.01 ms CUDA stream median (202.58
warm owners/s, excluding startup and varying shapes). Peak reserve was
3.33 GiB. New compile tests used the current joint physics head, while the
planned e2e-v4 integration uses Physics v5 and Judge v2. The compile arm
remains experimental.

Judge v2's in-flight branch was assessed from its own signed component job
28413. It processed 12,000 of 79,054 eligible owners in 434.77 s at 5.64%
process GPU busy. Median judge update was 5.88 ms versus 141.46 ms for the
whole pipeline. This identifies frozen input generation as the remaining
judge bottleneck. The trainer merge was pending at the read, and this record
made no changes to the judge owner's code or quality fits.

### Exact reverse mass index follow-up

The resident trace ran 18 sparse matcher kernels for three B16 updates.
Forward, atom credit and backward repeatedly search the same signed spectrum.
Precompute lower bounds at 8 Da edges from 0 to 2,048 per scan, and use that
interval to bound the existing FP64 search. Queries outside the grid retain
the full exact search. Predict fewer reverse-index probes and a 15% reduction
in sparse matcher time including bracket construction, with unchanged
centroid, attribution and gradient semantics. Test edge and out-of-grid
queries in both scans, eager and fullgraph CUDA, then compare interleaved
fixed signed B16 arms. Estimate <20 GPU-s and .04 CPU-h for the CUDA fixtures,
with 3.5 GiB host and 3 GiB VRAM. The four 13-update profile arms need roughly
5 active GPU-s and up to 12 GPU-s with first use, .05 CPU-h, 6 GiB host and
8 GiB VRAM. No quality fit.

The independent review confirmed the FP64 bracketing argument and identified
that the edge check must exercise the CUDA kernel. Run the full CUDA suite
with explicit signed-stride edge queries and the full-range fallback, at the
same fixture limits, before any merge request.

The bracket arm passed three original CUDA matcher tests (28463), followed
by all five CUDA tests with the revised edge fixture (28466). It missed the
speed prediction (28464). Mean sparse matcher time was 8.22 ms/update for the
control windows and 9.55 ms/update with brackets, before their construction
cost. Warm wall medians were 87.85/109.58 ms control and 104.28/90.35 ms
bracketed on the shared card. The bracket implementation is archived as
`reverse-grid.patch` and stays outside production.

Test a different reuse boundary. Keep the current search in grouped forward,
save its first admitted reverse index as an int16 cursor (int32 only if
needed), and skip both the repeated search and initial window test for backward
and atom credit. Cache -1 when the forward search yields no possible edge.
Two reads and one write of the cursor cost roughly 82 MB per signed B16
update at 13.69M slots. Predict a 15% sparse matcher improvement and unchanged
edge and gradient parity. Use the previous CUDA fixture and 4-arm profile
budgets, plus a signed B16 BF16 parity on two passes, under 8 GPU-s and .02
CPU-h with 5 GiB host and 8 GiB device.

The cursor passed signed B16 BF16 parity (28469, loss delta 2.38e-6,
maximum parameter-gradient delta .00048828) and five CUDA fixtures (28467).
The subprocess A-B-B-A trace (28468) did not improve the matcher. Resolve
possible contention by alternating the two operator versions each step in
one process on the exact two signed right/wrong CUDA inputs. Time forward,
credit and calibrated backward with CUDA events. Estimate the analytic
work of 38 six-kernel trials at ~.3 GPU-s plus the fixed parity passes, up
to 8 GPU-s including compile, .02 CPU-h, 5 GiB host and 8 GiB device.

The full-step cursor trace measured 7.86 ms/update for the control matcher
windows and 10.57 ms/update for the cursor windows (28468). Same-process
interleaving on both signed views measured 8.95 ms median with the original
search and 8.64 ms with the cursor (28471, 16 windows each). The isolated
reduction was 0.32 ms, while the two end-to-end warm wall medians were
110.54/91.93 ms control and 123.00/93.25 ms with cursors. The cursor also
raised fixed B16 peak reserve from 3.75 to 3.79 GiB. Keep the original
search for production. The prototype is archived as `reverse-cursor.patch`.
The CPU suite passed 170 tests (28470). These exact optimizations preserve
loss parity but do not solve the joint step bottleneck.

### B16 wall throughput without tracing

The 28437 B16 median included profiler tracing and a slow tail shape. Run
96 varied signed resident updates, with 24 warm and 72 measured, through
the entry point without Torch Profiler. Report the measured warm owner
rate, mean elapsed update time, and loader wait. Compare the actual rate
to 236.11 and 283.33 owners/s for a 12- or 10-minute eligible epoch before
startup. At B16, even 100 ms with every lane live is only 160 owners/s.
Minimum is 96 exact updates, about 6 GPU-s at the prior active-kernel
measurement. Budget up to 20 GPU-s, .05 CPU-h, 6 GiB host, and 16 GiB
VRAM using the observed 13.46 GiB allocator reserve plus context and
headroom for additional varying widths. No quality fit.

### Candidate-side atom work across acquisition views

Joint real and wrong evidence already share fragment states. Test sharing
the FP32 atom attribution matrix and the continuous head's atom keys,
values and safe mask, all independent of acquisition. Apply only where
the existing exact fragment reuse condition holds. Predict unchanged signed
gradients within BF16 tolerance and at least 2 ms less warm work at B16.
The parity path clones wrong-side counts for its independent reference.
Use the paired 4×13 signed B16 update protocol and its 6 GiB host / 8 GiB
VRAM reservations (<12 GPU-s, .05 CPU-h). The two signed parity passes
need <8 GPU-s, .02 CPU-h and 5 GiB host / 8 GiB VRAM. The continuous
head is specific to physics v3, while the shared attribution also applies
to later heads that request atom maps.

The shared atom arm passed signed B16 parity (28476, loss delta 1.43e-6,
maximum gradient delta .00061035). Early separate-process warm and trace
results disagree in direction, so alternate the reuse switch every update
in the same process on one signed repeated B16 shape. Compare CUDA update
spans without profiler tracing. Minimum is 44 exact updates, about 3 active
GPU-s. Budget up to 10 GPU-s, .03 CPU-h, 5 GiB host and 8 GiB device.

Clean B16 resident profile 28474 processed 1,365 owners in 96 updates.
Across the 72 measured intervals it visited 1,013 owners at 135.20 owners/s.
Median and mean warm wall were 87.02 and 104.06 ms respectively, with 72.67
ms median CUDA stream time and 2.19 ms mean loader wait. The warm rate
projects 1,257 s for the 169,998 eligible owners, excluding startup. The
profile reported 21.89% GPU-busy from fit entry, 15.60 GiB allocator peak,
and 16.2 GiB process peak against the 16 GiB reservation. Future profiles
should budget from the process peak. The sub-100-ms median is compatible
with missing both epoch thresholds.

The separate-process shared atom arm (28477) reduced fixed-batch allocator
reserve from 3.75 to 3.72 GiB, with mixed wall and active-kernel results.
Same-process B16 alternation (28479) showed no speedup. CUDA medians were
56.99 ms control and 75.30 ms reuse, with both clustered near 55 ms in the
faster intervals. The shared card also had longer intervals in both arms.
The candidate passed 170 CPU tests (28478) and signed parity, but stays
outside production. Reproducer `atom-reuse-interleaved.py` and candidate
`atom-reuse.patch` are retained with the profile artifacts.
