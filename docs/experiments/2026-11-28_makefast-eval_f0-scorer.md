---
date: 2026-11-28
line: makefast-eval
arm: f0-scorer
status: completed
result: "On 21,151 fixed NP500 F0 pairs, BF16 wire graphs lowered repeated scoring from 9.08 s to 6.50 s (3,256 pairs/s), with 1.43e-6 nat maximum paired error. Public entry-point parity passed."
topics: speed, forward-model, kaggle-serving
---

## 2026-11-28 — Static wire for F0 serving

The [tracked offline F0 reader](2026-11-20_legacy_frozen-f0-tracked-fread-integration.md)
qualifies static wire batches on its own holdout. The active slot-fill reader
still uses plain per-bucket dispatch. Compare its plain path to the existing
wire/graph library before integrating it into serving. Select 16 owner IDs
at equal intervals from the signed NP500-right native base slots. Both arms
use the same prepared instance order, checkpoint, precision, and bucket plan.
Profile one warm plain window with CPU and CUDA activities. Time A/B/A/B
without the profiler, including first compile and then in-process reuse.
Require matching finite masks and <=.006 nat maximum per-scan error, the
offline reader's qualification limit, with exact served slot changes checked
separately if the graph path wins.

Estimate 55k pairs. The 450 s full replay implies a roughly 12 GPU-s floor
per pass at existing bucket service. Expect 50–100 useful GPU-s across all
passes, 0.03–0.08 CPU-h, and 2.8–4.4 GiB scoped anon versus a 1.25 GiB
minimum for the model, input projection and two collation workers. Expect
3–4 GiB reserved device memory versus a 1.3 GiB minimum for one timed
bucket and the weights. Use 5.5 GiB host, 4.5 GiB device, two CPUs and
a 215 s wall cap to include warm compile and contention.

[Profile driver](../../data/tmp/makefast_eval_20261128/profile_f0.py) · mlq 29451.

### Cold profile and retry

29451 timed out after sealing the plain lane on 21,151 pairs. Preparation
took 55.25 s, including first use of the current molecule store for the
tape. Plain scoring took 136.16 s, of which 121.49 s were four first calls.
The warm device medians for the three sampled buckets were 26.18, 27.06 and
37.15 ms. The wire lane completed its first calls for buckets 0 and 1 before
the cap. Peak measured anon was 3.0 GiB.

Retry the identical pairs and require the instance file to match as a
byte stream. Use the now-populated store and compiler cache. Collect the
plain trace immediately after its first completed timing lane. Compare
A/B/A/B and print both per-scan and aggregated score differences against
the repeated plain control. Expect 12–25 GPU-s useful across the lanes
plus up to 85 s of remaining compile, 0.03 CPU-h against a floor of
0.006 CPU-h, 3.2 GiB anon against a 1.25 GiB floor and 3–4 GiB device
reserved against a 1.3 GiB floor. Use 5 GiB host, 4.5 GiB device, two CPUs
and 155 s.

### Paired profile

29476 verified the same 21,151 candidate–scan pairs byte-for-byte.
Preparation fell to 2.27 s after the molecule store had the rows. First
plain and graph lanes took 26.14 and 14.70 s. In-process repeated lanes
took 9.08 and 6.50 s (2,330 and 3,256 pairs/s). The finite mask matched
exactly, maximum pair delta was 1.43e-6 nat and maximum bag sum delta
was 3.81e-6 nat. The current plain and graph runs both differed from
the archived aggregate by up to .02815 nat under the current runtime.
The profile peaked at 3.14 GiB anon and 2.875 GiB Torch reserve.

The plain trace covered four warm batches. It recorded 39.60 ms of GPU
kernels and 2.39 ms across 132 host-to-device copies. CUTLASS GEMMs
accounted for 17.85 ms across the four largest named kernels.
On the repeated lane, graph capture and the wire loader lowered measured
input wait from 7.70 to 5.55 s. Median GPU service by bucket stayed within
2.2% of the repeated plain lane.

Run the public `fserve.read` entry point against the plain implementation
on the same prepared view order before merge. Predict 5 useful GPU-s
across both arms, up to 55 s wall including compilation and collation,
0.012 CPU-h (minimum .003), 3.14 GiB anon (minimum 1.25) and 2.9 GiB
Torch reserve (minimum 1.3). Use a 4.2 GiB host cap, 3.6 GiB device
declaration, two CPUs and a 75 s lease. Retain the current FP16 reader
pending a parity profile on its device.

The public entry point enters `no_grad`. The earlier plain benchmark let
grad mode stay enabled even though F0 weights were frozen. The first two
public-control calls recompiled in 25.36 and 22.04 s under the different
Dynamo signature. Four calls at that rate plus graph setup warrant a
145 s lease. The pair tape and useful GPU work are unchanged.

29480 timed out after its third compile. Retry 29483 compared the public
reader with the original per-bucket dispatch under `no_grad`. The public
entry point read all 21,151 pairs with the same finite mask and a maximum
delta of 1.43e-6 nat. Its 22.70 s included 9.30 s of first calls and
2.02 s of graph captures. The plain control took 70.94 s including two
cold bucket compilations. Use the repeated timings above for the steady
comparison. The verification peak was 2.66 GiB anonymous and 2.16 GiB
Torch reserved.

The tracked BF16 slot-fill reader now uses the wire path. The 1M pairs/s
gate failed this sample, and the 500-query release gate remains open.
FP16 qualification and the frozen release's absolute score parity require
their own matched verification.

[Timing and parity](../../data/tmp/makefast_eval_20261128/f0-profile.json) ·
[torch.profiler trace](../../data/tmp/makefast_eval_20261128/f0-trace.json) ·
[Retry driver](../../data/tmp/makefast_eval_20261128/profile_f0_retry.py) ·
[Public entry-point receipt](../../data/tmp/makefast_eval_20261128/f0-read-verification.json) ·
[Verification driver](../../data/tmp/makefast_eval_20261128/verify_f0_read.py).
