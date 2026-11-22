---
date: 2026-11-20
line: legacy
arm: c2-token-table-reader-latency
status: legacy
result: c2 token-table reader: bounded input/output overlap cut eval read 142.23 -> 131.04 s scoped (scorer 120.74 s) with bit-identical FP16 outputs on 65,874,554 targets; adopted as default
topics: speed, compute-infra
moved_from: ABLATIONS.md line 17347 at b2b89c7b
---
## c2 token-table reader latency

Replay job 21666's full eval panel, with 1,382,499 pairs, 65,874,554 targets, and
the published step-3000 per-token outputs as reference. Profile the original
3,253-batch schedule without publishing token tables. The historical 221.6 s
`gpu_s` was host loop time after each batch was packed. It included initial
compilation, capture, GPU service, synchronized D2H and CPU scatter. The
historical read took 233.6 s. This predicts at most ~12 s of packing plus plan
when the filesystem and compiler conditions are comparable.

Prediction before queueing the profile. Device service floor ~95 GPU-s, CPU
minimum ~0.004 CPU-h for plan, packing and scatter, expected ~0.060 CPU-h.
Predict 190–280 s occupied with the prior compile behavior and up to 2.1 GiB
scope anon (minimum ~0.35 GiB for final outputs and live input/work buffers).
Peak device forecast 1.3 GiB (minimum ~0.6 GiB for the model and live shape).
Use 315 s from the 271 s previous wrapper and observed startup/compile variance.

Warm control 21903 matched the historical values at all 65,874,554 targets
and reproduced the offsets. The read and reference check took 131.07 s, with
142.23 s scoped wall and 147 s at the wrapper. The three bucket sample medians
were 35.40, 33.13 and 32.82 ms across 2,079, 776 and 398 batches. Their weighted
sum is 112.4 GPU-s for the existing fixed schedule. The batches equal the
row-count packing bound. First calls took 5.83 s in total, capture .13 s, the
plan 2.08 s and timed serial packing 7.25 s. The steady loop, including each
synchronous output transfer and scatter, took 114.13 s. There is no phase
trace for the 21666 cold-to-warm difference. Scope CPU was 140.19 s, anon
peak 2.28 GiB and device peak 1.23 GiB.

Overlap contrast. Keep order, bucket dimensions, model graph and packed input
contents. Pin a single batch ahead in a CPU thread. Put the FP32-to-FP16 copy
inside capture, then asynchronously copy to two pinned output slots and
retire each after the next replay has been enqueued. Forecast 118–130 s for the
scorer (warm cache), 112.4 GPU-s at current shapes, and .036 CPU-h (minimum
.004). Forecast 2.0 GiB anon (minimum ~.35, no whole-output float64 copy) and
1.3 GiB device (minimum ~.6). Wrapper limit 172 s includes the original 147 s
and filesystem variance. Require identical offsets and all FP16 payload bits.

Job 21917 passed exact offsets and both FP16 columns at all 65,874,554
targets. Both readers used c2 step 3000, checkpoint SHA-256
`b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450`.
The candidate scored the full panel in 120.74 s and took 131.04 s scoped
including the reference scan and summary. The wrapper took 135 s.

| Eval read | Scoped wall with reference check (s) | Read plus reference scan (s) | Wait for input (s) | First calls (s) | Capture (s) | Static device service estimate (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm serial, 21903 | 142.23 | 131.07 | 7.25 | 5.83 | .13 | 112.4 |
| Warm overlap, 21917 | 131.04 | 121.96 | 1.47 | 6.22 | .17 | 110.0 |

The overlap reader had three local FX cache hits. Its 120.74 s scorer time
is 1.10× its sampled fixed-schedule service estimate. The ~95 s analytic
estimate remains a separate target. The schedule processes 91,426,208
static target slots per condition for 65,874,554 actual targets. It already
uses the row-count bound of 3,253 batches. Output waits include waiting for
replay and overlap the loop intervals. The original cold lease had no
separate trace to assign its additional wall time.

Use bounded input and output overlap as the default. Keep the existing
Inductor cache and compiled model. Use FP64 reduction directly over the FP16
token table for the report, keeping the original reduction and parity
statistics. The optimized run used 143.31 CPU-s, 2.32 GiB whole-scope anon and
1.23 GiB device peak. The control starts sampling after opening the input
tables. Both readers use the existing scoring table and compiler cache. The profile command reads the published table and
writes only a receipt. This run covers the complete eval side. The other
sides share the same reader.

[Warm serial receipt](data/tmp/c2_read_fast_20261119/baseline.json) ·
[Warm overlap receipt](data/tmp/c2_read_fast_20261119/overlap.json)

