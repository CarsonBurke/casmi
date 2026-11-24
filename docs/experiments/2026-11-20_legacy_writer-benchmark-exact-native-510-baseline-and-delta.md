---
date: 2026-11-20
line: legacy
arm: writer-benchmark-exact-native-510-baseline-and-delta
status: legacy
result: exact native .510 baseline: C3 nn_lib<.7 (524 queries) conditional RR .291184 vs W1 .199865; full .510 lacks 151 of 2,750 truths (.089127 weight), 96 headline truths (.080998 weight); no benchmark writer run
topics: eval-protocol, c3-absent-truth, generation
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16941 at b2b89c7b
---
### Writer benchmark · Exact native .510 baseline and delta accounting (2026-11-20)

Signed 2,750 queries from Astra's joint incumbents build. Joined exact physical
competition truth keys to the complete .510 issued order and reproduced
every archived rank-derived RR. For the 524 C3 nn_lib<.7 queries, conditional
native .510 RR is .291184, W1 .199865, weight .304212. Uniform .510/W1 is
.397473/.185577. The initial .361 forecast mixed in the NP W1 cell.
The full .510 order lacks 96 headline truths (57 public, 1 NP, 38 E180), carrying
.080998 total native weight. On all 2,750, full .510 lacks 151 truths with
.089127 native weight. 523 of the 524 headline rows are unexposed under the
recorded replay, and the remaining copy has weight zero.

The paired scorer takes an already-issued overlay, separates novel .510-stock
recovery from every incumbent RR gain/loss, and reports net vs the literal
baseline. It uses source breakdowns, paired formula intervals and existing
mix24 weights. No second issuer. C3 is a diagnostic slice; full 2,750-row issued
evaluation is needed for release claims. Planned comparison 512 draws and
32 F keys per arm, projected 415–535 GPU-s for 524 and .12–.35 CPU-h. Production
flags, exact formulation and source exposure must stay bound. The baseline
CPU read used 1.47 scoped CPU-s and .200 GiB process RSS. No benchmark writer
decode or fit queued.

The current lead reassigned correction of c2/F network precision to f0fast.
Native teacher and sample score reduction already use FP32; D7/D12 gaps
include BF16 network or kernel differences. Paused the automatic post-parity
steering submission. The continuation head remains separate from this benchmark
and has no measured gain.
[Preregistered protocol and price](data/tmp/denovo_writer_bench_20261120/PREDICTIONS.md) ·
[Exact baseline](data/tmp/denovo_writer_bench_20261120/baseline.json) ·
[Binding and evaluator](scripts/denovo/writer_benchmark.py).

