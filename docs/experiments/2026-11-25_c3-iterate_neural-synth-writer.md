---
date: 2026-11-25
line: c3-iterate
arm: neural-synth-writer
status: completed
result: "Blind fitted-K5 v3 nominated 6/204 z_np and 18/534 z_other outside-direct truths vs 5 and 27 for v2. Its z_other MRR ceiling .03933 is below v2's .04423, so the promotion gate is unreachable."
topics: generation, writer, c3-absent-truth, shortcut-leakage, eval-protocol
code: scripts/editsearch/c3_neural_synth.py, scripts/editsearch/c3_neural_synth_run.sh, src/casmi/aligned/writer_synth.py
scratch: data/tmp/c3_neural_synth_20261125
---

## 2026-11-25 · Guarded synthetic writer in the blind portfolio

The [measured blind replay](2026-11-25_c3-iterate_neural-formula-writer.md)
and [independent scorer](2026-11-25_c3-iterate_neural-formula-scorer.md)
established 27/204 z_np and 30/534 z_other Top-25 at fitted K5.
The writer team's supplied-formula read (`writer-analog` commit `57fb34de`)
found 105 vs 88 truths in the top-48 candidate pools and .0247
vs .0316 writer-ranked clean-z MRR@25. A richer proposal set
can help a fixed external verifier even if writer ranking falls.

Compare the released analog_v3_synth bundle against the frozen
analog_v2_clean release at the same 330,800 physical attempts,
Q64 kernel and original wave seeds, with both formulas and
measured analog slots taken from the unchanged 3,816 prompts.
Primary endpoint is paired fitted-K5 MRR@25 over all 738 clean-z
queries with fixed direct MSG slots and the exact E2E verifier
from 26528. Report z_np and z_other separately, exact outside-
direct recovery and net Top-25 hits. Keep the precursor-only
writer arm as a diagnostic. Use 2,000 family bootstraps. For
promotion require positive pooled MRR and no subgroup MRR
decrease. Predict +3 to +12 net outside-direct raw recoveries
pooled and +.003 to +.015 pooled MRR@25, with greater uncertainty
on z_np. This is a comparison of released bundles. V3 uses an
additional source embedding alongside its synthetic fit stream.

Pin the producer release SHA-256
`e8055b617a09b7846eee0c5f4068040d811fc5e735d55c3920db796e4dabcc0c`.
Require the same panel, joint key/series/copy guard and measured
analog guard as v2. Validate the exact completed V4 teacher,
both closure bindings and all eleven compact arrays during CPU
admission. Build and teacher digests were captured at build
time. Array digests were reconstructed after training. Their
recorded modification times predate the first fit job, which
provides weaker evidence than a contemporaneous array digest.
The measured-only contract remains in use by the earlier
two-round and preference protocols.

CPU admission scans about 2.7 GB of fixed input bytes once.
Forecast 4–18 CPU-s (floor 3) and .5 GiB anonymous, with 2,200
MiB and 80 s cap. CPU tests are bounded to the two touched
files plus existing feedback tests (forecast 3–12 CPU-s, floor
2, .7 GiB anonymous). The representative GPU profile uses
real wide waves to check log-probability parity and at least
80% steady activity. Forecast 50–140 lease-s (floor 40 useful
GPU-s), 13.25 GiB VRAM from 26442, 3,900 MiB host and 3 min
cap. Full GPU execution has one required autoregressive pass
per exact position in the 104 grouped rounds. Forecast 120–285
lease-s (floor 110 useful GPU-s), 3,900 MiB host and 6 min cap.
Declare VRAM from the profile's measured peak times 1.25.

CPU assembly checks and writes one complete 330,800-attempt
tape. Forecast 4–16 CPU-s (floor 3), under 1.2 GiB anonymous,
1,500 MiB cap. Chemistry parses each unique spelling per
prompt and keys only globally novel canonical drawings. Reuse
the measured writer's exact identity mapping and shared key
cache. Forecast .3–.65 CPU-h (floor .22) and 3–4 GiB anonymous
at four CPUs, 5,200 MiB cap and 14 min. Native geometry reuses
exact ordered v2 bags, packed graph rows and counted pairs.
Forecast 35–110 CPU-s (floor 25) and under 4.3 GiB anonymous
with 5,300 MiB cap. Score changed native bags at the frozen
units=2, then combine all scores on the signed order. Forecast
55–160 lease-s (floor 30 useful GPU-s), 6 GiB VRAM and 5.5 GiB
host. Final CPU reads need one signed roster join and paired
family bootstrap. Forecast 4–20 CPU-s total (floor 3) and
under 1.4 GiB anonymous.

## 2026-11-25 · Release admission and frozen comparison

CPU 26617 passed 26 tests in 4.33 pytest seconds at .64 GB peak
anonymous. CPU 26618 verified all thirteen roles and eleven
arrays in six wall seconds at .65 GB peak anonymous. The
archived v2 read opens on 3,690 result rows and the expected
330,800-attempt tape. The previous expanded score archive
contains 118,225 rows available for exact ordered-bag reuse.
[CPU admission](../../data/tmp/c3_neural_synth_20261125/admission.json).

Before GPU qualification, independent code review identified
two additional consumer checks. The GPU load checks the actual
checkpoint step and source count. The paired read follows the
assembled tape to the exact CPU admission via the decode seal.
Update the queued snapshot before GPU execution. The registered
draws, checkpoints, scorers and forecasts are the same.

## 2026-11-25 · Contended decoder qualification

GPU 26624 matched every sampled prefix log-probability
term exactly (108,420 terms). It took 42 lease-s at 10.2 GiB
device and 2.3 GiB anonymous. Its steady process activity was
60.0%, with a projected full pass of 279.6 seconds. Concurrent
job 26575 occupied 18.8–45.4% process SM in the two 100%-busy
card windows that overlap the steady read. The full decode
was gated by the registered 80% criterion.
[First qualification](../../data/tmp/c3_neural_synth_20261125/profile-26624.json).

Repeat the unchanged representative Q64 profile after the
observed co-tenant leaves, using the same snapshot, prompts,
release, and parity/activity thresholds at priority 2. The
prior v2 result on this graph was 98.5% steady activity. The
contended v3 timings scaled by process share imply about 168
seconds of work for the full tape. Forecast 50–140 lease-s
for qualification, floor 40 useful GPU-s, with the original
host/device caps. No exclusive reservation is required.

## 2026-11-26 · Retry dispatch correction

The retry controller's transient unit expanded Bash variables
before Bash parsed the arguments. The original queue ticket also
represented scheduler success for a profile that failed its
scientific gate. The service failed to submit a second GPU job.
The rejected receipt and its job ticket are archived separately.
The controller now preserves Bash arguments and waits for the
observed 26883 GPU co-tenant before submitting against the
original source snapshot and the registered thresholds.

## 2026-11-26 · Completed tape and chemistry recovery

GPU 26947 passed Q64 at 92.6% steady activity and projected
170.2 seconds. The controller sealed the 330,800-draw tape.
CPU 26974 reached 1,701 of 2,146 chunks of novel metric keys
before the 14-minute cap. Resume exact chemistry using its
persisted cache checkpoints and the same untouched writer
mapping. The retry cap is 16 minutes, four CPUs and 5,200 MiB.
The minimum work is the remaining uncommitted keys plus one
scan of the tape. Forecast .15–.45 CPU-h and 3.1 GiB peak anon.
[Qualified profile](../../data/tmp/c3_neural_synth_20261125/profile.json),
[sealed tape](../../data/tmp/c3_neural_synth_20261125/tape/draws.json).

CPU 27069 finished certification and CPU 27077 staged the
75,490 changed native rows. GPU 27080 stopped before CUDA
because the verifier checkpoint names its base EMA by an
expired absolute snapshot path. The canonical v4-joint EMA
matches the archived verifier's exact 28,158,750 bytes and
SHA-256 `7660bfeccb70370476c9bdc0d5981cc9cd834995916d6bdedb14e337aa93f691`.
Restore that single path with a file symlink and rerun the
unchanged verifier at the original CPU, GPU and memory
forecast. The v4 blind arm uses this same verified model.

While the submitted verifier waits for VRAM, run the existing
raw writer read on the sealed v3 attempts and the same direct
catalogue tape. This obtains the registered outside-direct and
issued endpoints independently of rank. The v2 read used
under one CPU-s in the join at .75 GiB anon. Forecast 4–12
CPU-s end to end, floor one ordered projection and exact join,
under 1 GiB anonymous at two CPUs and a 1,600 MiB cap.

CPU 27103 sealed the raw read in 12 wall seconds at .68 GiB
anonymous. The signed v2 and v3 endpoints share identical
truth and outside-direct query rows.

| Cohort | Outside-direct raw v2 → v3 | V3 raw gains / losses | Outside-direct issued v2 → v3 | V3 issued gains / losses |
|---|---:|---:|---:|---:|
| z_np (204) | 6 → 10 | 6 / 2 | 5 → 6 | 4 / 3 |
| z_other (534) | 44 → 35 | 15 / 24 | 27 → 18 | 7 / 16 |

The fixed fitted-MSG slate contains three z_other truths.
Even with a rank of one for every available truth, v3's
18 additional nominees cap z_other MRR at 21/534 = .03933,
below v2's verified .04423. The registered requirement for
no subgroup loss therefore fails before reranking. GPU 27090
remains queued for the exact diagnostic MRR and Top-25 read.
[V3 raw read](../../data/tmp/c3_neural_synth_20261125/writer-read/read.json),
[v2 raw read](../../data/tmp/c3_neural_portfolio_20261125/writer-read/read.json).

## 2026-11-26 · Promotion closed at the verified support bound

GPU 27090 counted all 66 staged batches and timed out at the
six-minute lease limit during native scoring of 75,490 rows.
It logged 400 of 733 scoring batches at 223 seconds. The
archived v2 comparison completed 75,310 rows in 78 lease
seconds. Late 27090 process activity averaged only a few
percent despite similar batch counts. GPU telemetry also
shows low device activity during that phase, so contention
from another GPU process alone cannot explain the slowdown.

Close the experiment on the sealed .03933 z_other MRR upper
bound against v2's measured .04423. There is no measured v3
reranked MRR. The new writer's replay is the next comparison.
