---
date: 2026-11-24
line: hostfix
arm: gpu-idle-after-measurement
status: completed
result: "card idle while GPU work was queued fell from 63% (11-23 15:02-18:34) to 29% (11-23 18:39 to 11-24 00:38, 5.20 h queued, 0.78 h of sampler stalls apart); the prediction (within ~2 points of 63%) missed by ~34 points; not attributable to admission: the workload changed (fitted per-job busy share .23 -> .55) and the replay, exact before (63% vs 63%), reads 53% against the measured 29% after; of the 1.49 h idle, leases held idle 1.08 h (72%), memory 0.26 h, IO 0.14 h, VRAM 0, queue empty 0; external host storms (desktop memory 0.23 h, IO 0.12 h, no job scope stalling) about a quarter of it; admission tuning parked"
topics: compute-infra, speed
code: scripts/host/gpulog, scripts/host/admission_replay.py
scratch: data/tmp/hostfix_20261123/
---

## 2026-11-24: gpu-idle-after-measurement (hostfix)

**Question (lead).** After the 11-23 host changes (mlqd controlled admission, declared `--memory`/`--vram`, capwatch,
gpulog's gate and stall attribution, the history-key fix 61094289), how much of the time with GPU work queued is the
card idle, and why: queue empty, waiting on memory, waiting on VRAM, or a lease held but idle?

**Prediction recorded before the window (11-23, at the gpulog restart).** Idle share within about 2 points of the
63% measured before, unless the kaggle, inverse2 and omni jobs stopped holding the card while it sat idle; kaggle
and inverse2 each under 20% lease busy. The history-key change touches about 2% of jobs and should move the share
less than 1 point; no admission change should move it beyond about 2 points.

**Method.** Two reads, no jobs run.
- `scripts/host/gpulog report --hours 6`, read 2026-11-24 00:38 MST: idle is the card under 120 W while a GPU job
  (one declaring VRAM) is queued; each idle sample is put on the gate holding starts and on whether jobs ran.
- `scripts/host/admission_replay.py --since 1795484366` (11-23 18:39:26 MST): replays mlqd over the mlq and gpulog
  record (verbatim in data/tmp/hostfix_20261123/after_6h_replay.txt).
- Before: the validated replay over 11-23 15:02-18:34 (job 24357) and gpulog's saved reports
  (data/tmp/hostfix_20261123/before.txt, 24 h to 17:36; after.txt, 3 h to 18:02).

**Observation.**

| | before | after |
|---|---|---|
| window | 11-23 15:02-18:34 (replay) | 11-23 18:39 to 11-24 00:38 |
| GPU work queued | 2.67 h | 5.20 h (100% of sampled time) |
| card idle while queued, measured | 63% (gpulog 64% over 3 h, 67% over 24 h) | 29% |
| replay's power model on the real schedule | 63% | 53% |
| GPU jobs with a fitted busy share (mean) | 103 (.24) | 55 (.55) |
| GPU starts, median wait | 106, 2 min | 59, 10 min |

Sampling, after: 5.21 h sampled and 0.78 h of gaps. Uptime was continuous (the lead checked), so the gaps are the
sampler's stream stalling, not a suspend; gpulog reports them apart and they are in neither side of the share.
Mean power 183 W of 575 W; the card was busy 3.71 h.

Idle by cause:

| cause | before (gpulog, 3 h to 18:02; 1.82 h idle) | after (1.49 h idle) |
|---|---|---|
| lease held, card idle, gate open | 1.15 h (host-mem room 0.55, one fits 0.32, VRAM room 0.28) | 1.08 h (72%) |
| lease held, gate closed | 0.67 h (jobs memory full 0.64) | 0.21 h desktop memory-some, 0.13 h desktop io-full, 0.02 h jobs memory-full |
| nothing running, gate held | not split | 0.03 h desktop memory, 0.01 h io |
| ramping | not split | 0.01 h |
| waiting on VRAM | 0.28 h (in the open-gate row) | 0 |
| queue empty | 0.16 h with no GPU job queued (outside the share) | 0 |

By cause after: lease held but idle 1.08 h, memory 0.26 h, IO 0.14 h, VRAM 0, queue empty 0.

Pressure: the desktop memory-some gate held 0.23 h and the desktop io-full gate 0.12 h with no job scope stalling,
so this pressure came from outside mlq and cost about a quarter of the idle time. The only job-attributed gate time
was 0.02 h of io gate on 24439 (the e2e split's parity). Before, the closed-gate time was the jobs' own (jobs memory
full 0.64 h, desktop 0.02 h).

Lease busy by line, after (SM %, nvidia-smi pmon; `gpulog busy` per job):

| line | jobs | lease h | busy |
|---|---|---|---|
| writer | 4 | 0.60 | 17% |
| inverse2 | 14 | 1.33 | 12% |
| kaggle | 7 | 1.26 | 5% |
| omni | 17 | 1.04 | 5% |
| bench | | 0.01 | 0% |
| genrank | | 0.01 | 0% |

Replay counterfactuals, after: mlqd as is 54% [51%-64%]; gpu-first 55%; reservation off 53%; jobs gate off 52%;
VRAM reserve 1.5G 52%; measured peaks x1.25 46%; measured + VRAM reserve 1.5G 45%; gpu-first + measured 44%; all
combined 44% [40%-50%]. The ceiling row prints nan%: with every job started when ready no time has GPU work queued,
so the share's denominator is 0 (its busy 3.20 h stands).

**Interpretation.**
- The prediction missed by about 34 points. The per-line part held (kaggle 5%, inverse2 12%).
- The drop is not attributable to admission. The only admission-relevant change in the window was the history key
  (61094289, about 2% of jobs). The workload changed: half the starts, twice the fitted per-job busy share (.23 to
  .55), and a median wait of 10 min against 2. The replay's mlqd row on this window models 54%.
- The replay is miscalibrated on this window: exact before (63% against 63%), 53% against 29% after. Its fitted job
  model misses most of what kept the card busy, so its counterfactuals are relative only here. Their ~10-point gain
  for measured peaks with gpu-first or a VRAM reserve is a ranking, not a forecast.
- Unresolved: what kept the card busy beyond the fitted jobs. Candidates are long GPU-heavy runs with too few
  samples to fit, and power above 120 W at low SM % (lease SM busy is 5-17% per line, while the card drew over
  120 W 71% of the time); this window doesn't separate them.
- The idle left is mostly leases held idle (72%). In w1 that is the compile and CPU stages (triton, writer first
  batches, omni graphs, featurisation), where X4's compile caches are the lever, not admission.

**Decision at 2026-11-24.** Admission tuning parked (lead): leases held idle in compile and CPU stages are 72% of the
idle, the compile caches already address them, as does keeping GPU-light work off the GPU. The hostfix line closes
after this record's merge; no further host work.
