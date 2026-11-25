---
date: 2026-11-24
line: hwopt
arm: writer-list-overlap
status: completed
result: "One-ahead writer fill is bit-exact on 99,508 W1 rows and cuts warm no-prior read wall 1.1% in production, 4.9% in its prototype; 3.37 GiB VRAM; opt-in in the panel scorer"
topics: compute-infra, speed, writer
---

## 2026-11-24 · prediction before the representative W1 panel profiler

`records find 'writer prefetch'` found the per-token read's streaming path. The regular `ListReader.read`
still advances its CPU packer on the GPU caller thread, then synchronously drains the output on each batch.
Historical control scorers 24747/24748 consumed the same W1 and clean-z panels concurrently, jointly reading
approximately 78% SM in per-process samples (37.5/40.9%) and 83% device utilization in shared samples.
Job 24747 logged 29 s to the first W1 batch, another 47 s to batch 500 and 23–26 s per 500 thereafter.
That log cannot separate model warmup and input packing. Check whether filling one batch ahead improves the
ordinary list scorer before adding a persisted tape. No re-parsing candidates or spectra.

Prepare 100,000 or fewer W1 rows in complete query groups using existing W1 candidate and spectrum stores.
CPU prediction 3–35 wall s, 8–55 CPU-s, 0.5–2.7 GiB anon, no VRAM or GPU work. Minimum one row lookup
and one spectrum mapping per selected group. This is an evaluation sample, without complete W1 scoring.

GPU A/B/C/A uses the same warm CUDA graphs and a fresh ordered `Plan` per read. A is the current synchronous
input iterator, B produces one batch in a background thread without pinning and C uses the existing
TokenReader's pinned prefetch. Require identical score bits and null positions. Prediction 70–240 wall s,
80–250 CPU-s, 1.5–5 GiB anon, 4–8 GiB VRAM, 25–63% SM. Four CPUs, 8 GiB host, 9 GiB VRAM, priority 2,
limit 6m. The analytic minimum is exactly the same token reads and one fill per batch for all arms.
No CPU yield may reorder buckets, change precision or change adding per-spelling scores.

CPU job 25130 selected 99,508 rows in 200 complete groups. The preparation itself took 0.139 s;
the Python process used 4.50 CPU-s including imports, with 0.56 GiB peak charged anon from mlq.
The queued GPU job 25135 is replaced before admission because its interpreter path was relative to
the worktree instead of the snapshot. The A/B/C/A setup and resource predictions are unchanged.

## 2026-11-24 · input overlap result and prediction for output overlap

25136 passed, with all four columns and each arm's 233 batches identical across 99,508 candidate rows.
Warm synchronous controls took 9.638 and 9.727 s; one-ahead background fill took 9.219 s unpinned
and 9.211 s with pinning (4.8–4.9% lower than the bracket mean). Pinned input alone recovered about
0.6 s of time outside the writer steps. The 67 s lease used 72 CPU-s, 1.6 GiB anon and 3.4 GiB VRAM.
RSS measured 32% SM. Warmup included Numba/graph work and took 22.6 s in the scorer.

With the same model, pack and 200 query groups, alternate the direct path with one-ahead input fill and
two pipelined pinned score copies (A D A D A after warmup). The staging stream used by `StaticBatch` and
the order of GPU model calls stay the same. Compare all output bits. The minimum is the same 233 steps
per arm and one emission per score, with no forced host synchronization before the next call.
Predict 60–140 s wall, 55–130 CPU-s, 1.3–3 GiB anon, 3.4–4.2 GiB VRAM and 28–54% SM. Four CPUs,
5 GiB host, 5 GiB VRAM, priority 2, 4m limit. Expect 4–18% lower warm wall at most, with zero bit drift.

The trial of additional asynchronous output copies (25158) recovered approximately the same overlap
as input prefetch alone. Keep the existing output transfer. The panel scorer will opt in to the
existing one-ahead pinned iterator, keeping the native scanner and aggregations.

Production path check on the same inputs and warm graphs (A B A with one optional-pipeline reader
setting, plus a warmup). Predict 45–130 wall s, 45–130 CPU-s, 1.3–3 GiB anon, 3.4–4.2 GiB VRAM,
25–50% SM, and all score bits equal. The minimum is one bundle load across the arms, the same 233
batches in each and an ordered merge of the returned values. Four CPUs, 5 GiB host, 5 GiB VRAM and
priority 2. CPU unit test prediction under 15 wall s, 10 CPU-s, 0.75 GiB anon, zero VRAM and GPU work.

## 2026-11-24 · production read and scope

The asynchronous-output prototype 25158 ran A in 14.90, 14.97 and 14.64 s and D in 14.26, 14.28 s
(3.8% lower than the control mean), with all output bits equal. Lease 102.5 s, 108.1 CPU-s,
1.60 GiB anon and 3.37 GiB VRAM, 24.7% gpulog SM and no MemoryHigh events.

Job 25165 read production `ListReader` on the exact same inputs and model in 14.83, 14.71, 14.90 s (A/B/A).
The 1.1% improvement over the warm bracket mean was smaller than the 4.9% of the prototype bracket.
The lease used 79.8 s, 83.1 CPU-s, 1.66 GiB anon and 3.37 GiB VRAM, 23.3% gpulog SM and 85 MemoryHigh
events. Across 99,508 rows every populated canonical and summed score is bit-equal and the prior/PMI
columns have the same nulls. These GPU runs used `prior=False`. Enable the one-ahead path for the
no-prior reader of `score_lossless_panels.py`; other callers keep their existing setting. Parallel
GPU load differs across leases, so compare times within each bracket. This small improvement did
not bring the scorer close to 80% SM busy.

Three focused CPU tests passed in 3.09 s, including a fixture with populated prior values and
unscored rows. Independent review confirmed batch and GPU replay order. Logs, input plan,
scripts, JSON timings and RSS are under `data/tmp/hwopt_20261124/writer-list-overlap/`.
