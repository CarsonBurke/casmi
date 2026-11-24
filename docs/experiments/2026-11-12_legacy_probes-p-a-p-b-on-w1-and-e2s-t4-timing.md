---
date: 2026-11-12
line: legacy
arm: probes-p-a-p-b-on-w1-and-e2s-t4-timing
status: legacy
result: leaderboard probes on W1: P-A top-1 only .417, P-B ranks 26-50 .012 (under .02 bar): hidden loss is truths absent from lists, not ranked low; E2S on 2xT4 fp16 517 s, serving ~9 min vs 9 h limit, CPU-bound
topics: board-probes, kaggle-serving, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10854 at b2b89c7b
---
### Probes P-A/P-B on W1 and E2S T4 timing (2026-11-12, agent kaggle-ops; `data/tmp/kaggle_ops_20261112/`)

P-A top-1 only (58262076) 0.417 vs pred 0.39-0.41; ranking-level reading (<0.33) not met; top1/MRR 0.862 vs
offline 0.856. P-B ranks 26-50 (58262078) 0.012 vs pred 0.004-0.009, under the 0.02 bar. Neither
design-changing reading triggered: the hidden loss is truths absent from the lists, not ranked low. P-C not
submitted (dominated by ranks 20-25; does not bound hit@25).
T4 timing (kernel marvintmb/casmi-e2s-timing-run v1, 66 min vs pred 40-80): `all` step fp16 on 2xT4 517 s
(pred 5-10 min); tower 24.9k structures/s on both GPUs (pred 35-70k, low: 4 slow vCPUs shared); single T4
17.2k/s alone; generation 1.2 CPU-s/query (3x local); fp32 only 1.08x slower; bf16 emulated (3-5x slower,
skipped); peak GPU 2.8 GiB fp16. Serving ~9 min vs 9 h limit. CPU is the T4 bottleneck; cold gcsfuse read
of the 21.6 GiB pack unmeasured in the timed step (estimated minutes). Fix: kernel slug must differ from the
dataset slug (409 otherwise; `kaggle/e2s/build.py`).

