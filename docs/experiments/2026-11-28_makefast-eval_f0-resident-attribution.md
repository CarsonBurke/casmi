---
date: 2026-11-28
line: makefast-eval
arm: f0-resident-attribution
status: running
result: On 21,151 NP500 pairs, host-only collation took 12.09 s including 5.64 s read-ahead, 3.82 s match and pack, and 2.39 s record projection. Unpadded trunk FFNs require 17.16 TFLOP. The 7-pair fixture passed ragged parity. Paired CUDA profiling is queued.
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
