---
date: 2026-11-23
line: inverse2
arm: score-fast-pinned-ring
status: running
result: unknown
topics: speed, inverse, compute-infra
brief: make-fast X3 (data/tmp/lead/makefast/TARGETS.md): pinned H2D and one upload ring in casmi.inverse.score; inverse2 via scorefast/scorefast2
code: branch inverse-score-fast (parts in BatchRing workers, BatchRing.uploads, captured calls on cuda_graph); branch inverse-score-dynamic (dynamic part claims)
scratch: data/tmp/inverse2_20261121/scorefast/ (PLAN.md: profile, design, predictions, measurements)
---

## 2026-11-23: score-fast-pinned-ring (inverse2)

Question. Where does the inverse batch scorer's (`casmi.inverse.score.score_joint`) wall go on the np500 gate's
workload, and how close can the loop get to the GPU's kernel time? X3 named pageable H2D (2.79 s against 1.36 s of
kernels, GPU busy 16.8 %) as the defect.

Workload: the np500 gate's scorer as `scripts/inverse2/s1b/np500.sh` runs it (f844f216 =
runs/inverse/guarded-w1-whole-source-v2/best.pt, right spectra), its first 100 queries: 220,445 candidates, 14
blocks of 16,384. Tool: `scripts/bench/inverse_score_profile.py` (compile pass on 4 queries, a measured pass, a
profiled pass, CUDA activity only).

### Before [M] (PLAN.md §1, mlq 23444; cpujob 23487)
- Wall 45.7 s default (39.2 capture); CUDA kernels 8.34 s; GPU busy 18.8 %; main-process CPU 75.8 s.
- H2D was 0.205 s of device time, not 2.79 s: the inventory's figure was host time inside pageable `.to()`, which
  waits out every kernel queued before it. The device was idle because the loop waited on collation: 8 threads
  under the GIL (1.66 cores) collated 8 whole blocks at once, and the first (heaviest, ~24 s) gated the loop.
- Capture (extraction) path: 3,235 cudagraph-tree D2D input copies, 0.41 s.

### Treatment (branch inverse-score-fast)
Blocks are planned once per chunk and collated as parts (tower batches; pair ranges of 8,192 pairs) in forked
`BatchRing` workers into page-locked slots, uploaded by `BatchRing.uploads()` on a copy stream into two device
buffers (item j + 1's copy beside item j's kernels). Per-candidate means and maxima are segment reductions (bitwise
repeatable) in place of `index_add_` atomics. The private reduce-overhead path is gone: three compiled bodies
through `compile_static` (variants declared) and, with capture, `GraphedForward`s sharing one pool, the pair inputs
gathered in place. Collation workers and planning threads are sized to the CPU grant.

### After, static part deal [M] (PLAN.md §5; mlq 23586 cpu8, 23587 cpu4, 23588/23589 parity)
- Parity: every per-pair column (inv, xe, joint, final cross states) bitwise equal before vs after in both modes,
  and bitwise across fresh processes. `*_max` bitwise; `*_mean` differ at p99 2 ulps, max 9.5e-6, inside the before
  path's own run-to-run drift (1.5e-5, `index_add_`). The after path is bitwise at cpu4 vs cpu8.
- cpu8 (13G cap): default wall 39.9 / 51.2 (before, before-again) → 32.3 s; loop 33.0 / 40.6 → 25.5 s (predicted
  9 ± 2: a miss); main-process CPU 74 → 27 s (capture 71 → 19); first item 25 → 4-6 s; VRAM reserved 9.89 → 7.89
  GiB; capture D2D 3,235 → 536 copies; recompiles 0.
- The loop miss: early parts arrive at 2-6/s against the GPU's ~24/s, with ≤ 1.6 of 8 workers busy. cpujob 23731
  (fragsplit) shows tower parts read-bound (cold 50 s wall for 19 CPU-s over the 3 heavy blocks), and the static
  deal (part j to worker j mod W) leaves a few workers behind them.

### Predictions for the dynamic part queue and the timing job (before running)
Change (branch inverse-score-dynamic): ring workers claim the next part from a shared counter as they come free;
a per-slot turn counter keeps slot reuse in order; the consumer takes parts in order, so outputs do not depend on
who filled what. CPU tests: ring items identical dynamic vs static; `score_joint` bitwise equal dynamic vs static vs
one worker with a slow first part that the dynamic workers overtake.

Job (abd.sh, mlq 23831, one GPU job at --cpus 4 (the host's new cap; 4 ring workers), --memory-max 6G = 1.25 x
the measured 4.45 GB anon peak of the whole scope, workers included, so page cache has ~1.5 GB): before (main's
scorer, snapshot 4726de054037), static (--static-ring), dynamic, palindrome B S D D S B, default path, then capture
once each for S and D. Code: inverse-score-dynamic f6b3daa0 (windowed planning included; this slice is one window).
Reference from the cpu4/6G A/B (mlq 23587): before-again loop 35.3 s, static after 43.9 s, both read-bound.
- Loop (wall - init - plan - encode), default: before 40 ± 12 s, static 42 ± 10 s, dynamic 30 ± 10 s. Dynamic over
  static: 0.72 [0.5, 0.95]. If it is near 1, the reads are bandwidth-bound at this cap, not head-of-line blocked.
- Wall: before 55 ± 20 (its init is read-bound and varies most), static 60 ± 15 (plan 7-11 s at cpu4), dynamic
  48 ± 15 s.
- Main-process CPU: before 65-150 s (151.6 in the cold run at cpu4); static and dynamic 18-28 s. Children CPU:
  dynamic within 10 % of static.
- H2D: before ~0.2 s pageable; after ~0.19 s pinned on the copy stream. GPU busy: before 0.10-0.15; static
  0.09-0.13; dynamic 0.12-0.20.
- Timeline: summed claim-to-turn wait lower for dynamic; summed fill wall about equal.
- Outputs: S and D measured-pass scores bitwise equal; B vs D means within the before path's drift (<= 1.5e-5).
- Job: anon peak <= 4.6 GB; VRAM reserved <= 9.9 GiB; ~8 x 170 s ~ 23 min of lease (limit 30m). Its analytic
  minimum on the GPU is the kernels: ~8.3 s x (3 passes profiled, 2 not) x 8 runs ~ 150 GPU-s; the rest is setup,
  compile and collation at this grant, which is what the job measures.
