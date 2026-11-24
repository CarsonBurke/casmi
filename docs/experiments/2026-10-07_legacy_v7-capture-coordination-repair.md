---
date: 2026-10-07
line: legacy
arm: v7-capture-coordination-repair
status: legacy
result: V7 OOM traced to mismatched CUDA-graph warmup between ordinary and statistics variants; repair coordinates both warmups before capture, adds OOM diagnostics; no quality result, jobs 12000/12001 queued
topics: omni, compute-infra
moved_from: ABLATIONS.md line 1540 at b2b89c7b
---
### V7 capture coordination repair (2026-10-07)

The failed V7 check (11993) combined a retained training CUDA graph pool with the statistics
variant's later eager warmup. Each variant required three warmup calls independently; with statistics
scheduled every 50 steps, the ordinary graph captured around step 4 while statistics still warmed
at steps 50 and 100. The traceback entered the eager path with 17.22 GiB already in private pools.
This scheduling mismatch explains the failure; the exact old failing global step was not logged.

Repair in `omni/src/casmi/critic/seven_train.py` (relative to the worktree): both variants finish their
configured warmups before either captures. Ordinary training now captures at step 101 and statistics
at step 150, sharing the first captured variant's pool. The coordination also handles statistics
capturing first, disabled statistics and disabled capture. OOM errors now print the exact global step,
variant, phase, call counts and allocated/reserved memory. Model, batch shapes, losses, precision,
statistics cadence and optimizer schedule are unchanged; only capture readiness is coordinated.

Regression tests cover the real 50-step statistics schedule, reversed capture order, disabled variants
and OOM diagnostics. CPU tests: 22 passed, one CUDA test skipped; Ruff passed. CUDA test job **12000**
includes `test_critic_seven.py` and `test_critic_one.py`, including actual graph-pool equality and
captured-versus-eager evaluation parity. Full run **12001** depends on successful completion of 12000:
4,000 steps, original evaluation schedule, final EMA checkpoint in `runs/critic/v7_a`, then production
checkpoint loading/scoring on the held-out top-150 lists and finite-output/key-coverage verification.
No reduced training run is used as quality evidence. Both jobs require exclusive GPU admission and
priority 1 to resolve this user-requested operational failure ahead of queued background experiments;
no running job was preempted.

Launch: `data/tmp/v7/run_full.sh`. Logs: `train_v7_a.log`, `score_v7_a.log`; successful completion writes
`data/tmp/v7/completion.json`. These jobs belong to the persistent mlq daemon, independently of the
agent session. At queue time, full-shape memory readiness and training quality remain unverified;
CPU scheduling regressions alone do not establish either. No V7 adoption or submission is concluded.

