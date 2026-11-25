---
date: 2026-11-25
line: iso-kaggle
arm: cached-plan-edge-reads
status: completed
topics: training-recipe, compute-infra, speed
code: src/casmi/e2s/ktrain.py
result: "Cached Stage 2 plan startup 11.27 to 7.23 s (−35.8%) and max child RSS 2.56 to 1.78 GiB. Avoided materializing 946,155,840 edge-count bytes with exact shapes and rebalance order. 47 CPU tests passed."
---

## 2026-11-25: cached-plan-edge-reads (iso-kaggle)

The [warm Stage 2 profile](2026-11-25_iso-kaggle_stage2-phase-attribution.md) found host prefetch wait near 1% of update wall time. The accepted cached-plan load still materializes the 903 MiB Stage 2 count archive, which the trainer's cached path does not consult. This can raise anonymous RSS and consume startup time before kernel work. `CostTables` verifies that the archive exists and advertises both named arrays, then loads them together on first access. Replanning keeps the exact array and instance lookup semantics. No store is rebuilt.

CPU tests exercise the `CostTables` exact count fixture and focused Stage 2 planning/path checks. Forecast 7–25 wall s, 7–25 CPU-s, .6–1.3 GiB RSS, zero VRAM and 0% busy. The minimum is 5 CPU-s and .45 GiB RSS for imports and packing. Use two CPUs, 3 GiB and 50 s via `cpujob`.

Run A/B/B/A in four fresh CPU processes. A eagerly reads the same arrays once, B leaves them deferred. Reuse the actual clean Stage 2 training inputs and all accepted cached train and validation batches. Assert identical plan/order, rebalance, and graph geometry identity per arm. Compare process and lease CPU-s, peak RSS, wall and count bytes materialized. Forecast 48–110 wall s, 47–130 CPU-s, 3.5–5.8 GiB control peak RSS, 2.6–4.9 GiB treatment peak RSS, zero VRAM and 0% busy. Lower bounds are 30 CPU-s and 2.2 GiB resident for loading four inputs. Use two CPUs, 7 GiB and 155 s with no GPU allocation. The CPU startup profile stops before model initialization and makes no steady-state training speed claim.

## 2026-11-25 · Exact startup and reads

CPU 25696 passed 47 tests and skipped five GPU cases. It took 29.39 wall s, 30.79 CPU-s and 1.20 GiB peak RSS with zero MemoryHigh, VRAM and GPU busy. The count fixture observes no array lookup on construction and exactly two reads on first use, then checks repeated instance counts and both column values.

CPU 25697 matched the packed shape, batch-end and rebalance order digest for the validation and all three train epochs across four fresh processes. A path times were 12.01 and 10.53 s, B was 6.90 and 7.57 s. Mean per-process CPU time was 16.17 versus 12.81 s. Maximum per-child RSS was 2.56 GiB for A and 1.78 GiB for B. The two B processes left all 946,155,840 payload bytes unread by NumPy. The cgroup sample for the whole four-arm CPU job reported 61.79 wall s, 63.59 CPU-s and 1.92 GiB peak RSS with zero MemoryHigh, GPU busy and VRAM. Child peaks use `casmi.usage.process()` and include shared resident pages. The change benefits cached startup and anonymous memory pressure. Steady GPU utilization has a separate gate. [Comparison receipt](../../data/tmp/iso_kaggle_20261124/cached-plan-costs.json) · [Driver](../../data/tmp/iso_kaggle_20261124/profile-cached-plan-costs.py)
