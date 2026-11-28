---
date: 2026-11-27
line: specworld
arm: fast-v2
status: running
result: "Packed read-ahead cut matched varied B16 median warm wall from 622.69 to 177.06 ms. Shared block compilation passed signed BF16 parity but needed 50.46 s on the first shape. The joint epoch, lease and cold targets remain unmet."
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
