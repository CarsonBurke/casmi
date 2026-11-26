---
date: 2026-11-25
line: iso-rag
arm: e2e-route-throughput
status: completed
result: "On a co-resident RTX 5090, the sparse join adds 15.51–15.64 ms on supported batches and 2.27–2.28 ms on null controls; the three dynamic operations account for 92–94% of supported host span."
topics: library-matching, analogs, speed, eval-protocol
code: scripts/iso_rag/route_profile_cuda.py
scratch: data/tmp/iso_rag_20261125/e2e-route-throughput
---

## 2026-11-25

Measure the GPU cost of the existing sparse drawn-route join on
the 64 fixed signed V4 route-dose batches, 16 each in fit, held,
NP500 and H1. Reuse their exact count-authorized physical edges,
native route coordinates, signed complete-mask geometry, and
alignment eligibility. The source replay found actual ion-gradient
support on 44.6–61.6% of signed retained intensity.
[Route-dose record](2026-11-25_iso-rag_e2e-route-gradient-dose.md)

Export just the geometry and conditional weights on CPU. On GPU
compare the live production join plus event contraction and backward
with the same contraction and backward using its already assembled
trace. Replay the same resident tensors in interleaved blocks.
Measure synchronized wall time, CUDA elapsed time and allocated
device memory. Check forward and posterior-gradient parity. The
prebuilt trace arm is a contraction floor. Include a counterfactual
zero-support timing on the same resident geometry if natural null
cases are sparse. Count the upper bound of sampled fit batches
with any signed site from the sealed first-epoch plan.

Use a separate instrumented pass over the same batches to attribute
inclusive host time to `nonzero`, `repeat_interleave` and `unique`,
and report synchronization counts where the profiler supplies them.
Keep instrumented attribution separate from uninstrumented latency.
Predict meaningful host overhead from dynamic shape queries, with
the three operations accounting for at least a quarter of the
instrumented sparse-join host span. A faster join could only save
the measured join component. This isolates the library section after
native emission. It does not estimate the entire E2E update or run
the learned energy/fragment posterior. The CE-FiLM job source and
inputs stay in their separate pinned snapshot.

CPU export does one native frozen emission replay of 705,427
counted edges and writes compact tensor cases. Forecast 0.04–0.11
CPU-h (analytic minimum ~0.03 CPU-h), 1.3–3.3 GiB anonymous peak
(minimum 1.2 GiB) and below 200 MiB of written tensors. Declare
5G, 4 slots, no GPU, and 240 s. GPU replays independent realized
sparse contractions after the checked host export. Forecast 1–6
useful GPU-s (analytic minimum 0.6 GPU-s for the repeated observed
sparse spans), 6–35 wall seconds including warmup and attribution,
0.002–0.012 CPU-h and a 0.9–1.5 GiB process device peak (minimum
GPU runtime plus resident tensor bytes). Declare 2 GiB VRAM, 3G
host, two slots and a 90 s limit. No extra emission, fit or scoring.


### Bounded timing recovery

26502 stopped before CUDA because the snapshot's relative data
link did not point to the CPU export. Use the independently
pinned absolute artifact path. 26505 reached CUDA and timed
out at 90 s while consuming 91 CPU-s, with 1.23 GiB anonymous
peak. The original 12 repeats per window overran the forecast.
Keep all 64 cases and four alternated blocks, reduce repeats
to two per window, add stage markers and allow a 120 s limit
under the same declared host/device caps.


### Measured CUDA attribution

CPU 26497 sealed 64 cases in a 105 MiB weights-only tensor
archive. It used 160.5 CPU-s and 2.11 GiB peak anonymous
memory while replaying 705,427 native edges. CPU 26498 found
signed site evidence in at most 501 of the first 2,400 counted
fit updates (20.9%, 540 distinct bags). The proportion with a
compatible retained peak can be lower.

CUDA job 26508 completed the paired timing on the RTX 5090
with mlq 26276 co-resident. The 63 observed supported cases
and one observed null came from the signed archive. Four
matched masked-null controls used the same real tensors.
All forward values and VJPs to the supplied posterior matched
bitwise across the native and prebuilt-trace arms. Timings are
medians over four alternating blocks of two calls per case.

| Supported lane | Native forward + VJP | Prebuilt-trace forward + VJP | Paired join wall | Dynamic operations' share of instrumented join host span |
| --- | ---: | ---: | ---: | ---: |
| Fit | 16.16 ms | .631 ms | 15.54 ms | 92.9% |
| Held | 16.13 ms | .619 ms | 15.51 ms | 93.7% |
| NP500 | 16.23 ms | .608 ms | 15.62 ms | 93.3% |
| H1 | 16.23 ms | .584 ms | 15.64 ms | 92.4% |

The join accounts for 96.1–96.4% of the paired section wall
time. Every supported join used seven observed runtime synchronizations.
Two `nonzero` calls account for 3.69–3.86 ms and two syncs.
Two default `repeat_interleave` calls account for 8.96–8.99 ms
and four syncs. One `unique` accounts for 2.21–2.26 ms and one
sync. Operator times are instrumented inclusive host spans and
are kept separate from the paired wall estimate. The observed
and masked-null controls pay one sync and 2.27–2.28 ms of join
wall. The duration of each synchronization depends on the
co-resident load. These are post-emission, sparse-candidate
measurements, with no claim on isolated or full-step E2E latency.

The bounded run took 29 s and 30 CPU-s at 1.4 GiB host anon
and .8 GiB process VRAM. Torch peak allocated and reserved
were 114.4 and 136.0 MiB. Measured GPU busy time was 5%.
CPU 26506 passed 39 tests. This establishes a cost baseline
and keeps the queued FiLM snapshot independent.

[CPU geometry receipt](../../data/tmp/iso_rag_20261125/e2e-route-throughput/geometry.json) ·
[Fit support ceiling](../../data/tmp/iso_rag_20261125/e2e-route-throughput/fit-dose.json) ·
[CUDA profile receipt](../../data/tmp/iso_rag_20261125/e2e-route-throughput/cuda.json)
