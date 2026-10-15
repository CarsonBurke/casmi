# Future inverse job naming: reviewed handoff

Checked 2026-10-15 01:59 UTC (Oct 14 Vancouver). This is a source-maintenance
handoff and read-only recovery of existing experiment evidence; no experiment was
launched or queue state changed for this task.

## Ownership and application boundary

- Holistic owner: cagents session `41b9301e-9b6b-427d-b228-dd5b3e10562b`, original
  channel `22a11e40-a0a7-4149-a4cc-1a8921ef49e1`; native thread
  `01a13d45-b4c3-7262-8b95-789c4c346243`. Its saved `turn_context.model` is
  `gpt-6.1-sol`.
- Packed inverse belongs to cagents session `dee87699-7b84-4055-bb32-44e2ff3b85c8`.
  Its execution child `/root/inverse_execution`, native thread
  `01a12762-9db6-7bd0-968e-95a6dbe5ceb9`, has saved model `gpt-6.1-sol` and
  recent activity through 01:57 UTC. This does not refresh its stale parent
  `01a126f6-5e30-77e2-b440-3ad256049a05`.
- Child source: under
  `/home/marvin/.local/share/cagents/accounts/codex/e1aab7cd-ad37-4ac6-b62d-961b3108c7e7/`
  `sessions/2026/10/10/rollout-2026-10-10T12-55-36-01a12762-9db6-7bd0-968e-95a6dbe5ceb9.jsonl`.
- No supported direct messaging route to that foreign native child was exposed
  here. No stale parent or Claude session was woken. No execution ownership was
  assumed. Independent review used only this conversation's native child
  `/root/naming_review`.
- Source changes are isolated in `.worktrees/future-job-names`, branch
  `fix/future-job-names`, based on `d5fbec6`. Main's mutable files remain with
  their existing owners. Apply the local commit after source ownership is
  reconciled, then include these scripts in a **new** reviewed-source snapshot.
  Existing `source_ready` packets and frozen snapshots retain old names; copying
  this patch into them would violate their bindings. This handoff authorizes no
  launch, restart, release, or requeue.

## Source change and audit

`scripts/inverse_architecture/execute.py` now labels future submissions
`casmi-{experiment.id}-{arm}-s{session}`. For the currently observed identity the
format would be `casmi-inverse-alternatives-5fd675342d6098f5-control-s1`.
The descriptive `inverse-alternatives` prefix and exact existing source identity
come from `freeze.py`; no identity is guessed from `code_snapshot` or its parents.

`scripts/inverse_architecture/run.py` labels pre-freeze and report stages
`casmi-inverse-architecture-{identity}-{stage}`, using the same existing
16-character output-directory identity as its idempotency key. This covers
frozen-correctness, profile arms, freeze and development-report stages before
an experiment manifest necessarily exists.

Only these two submission expressions change. Names do not affect idempotency
keys, journal counts, pending-job reuse, commands, environments, paths or budgets.
The other inverse submitters were audited: `acquisition_pipeline.py` uses
`acquisition-{stage}` and the separate owner has an untracked `bounded_run.py`
using `inverse-fast-v3-{stage}`. The packed controller's frozen local derivative
uses `inverse-packed-v1-{stage}`. Those separate/frozen flows were left to their
owner; no broad renaming was done.

CPU validation: 22 tests pass in `tests/test_inverse_job_names.py` and
`tests/test_inverse_driver.py`, independently reproduced by the native reviewer.
CUDA was hidden; OMP and Polars each used one thread. Tests intercept every
subprocess boundary, check labels and unchanged scheduling/worker arguments,
verify frozen fixture bytes, and resume a pending generically named job without
resubmission. Ruff passes on both test files; `git diff --check` passes.

## Packed inverse evidence recovered

Paths below are relative to the original repository, not this worktree.

- `data/tmp/inverse_architecture_packed_v1/parity/packed.json`: complete exact
  full-list representation parity across 415 queries, 161,716 candidates and
  365,271 pairs, using the nonzero-initialized diagnostic state. This is numerical
  parity evidence, not quality evidence.
- `data/tmp/inverse_architecture_packed_v1/experiment/feasibility.json`: passes;
  production training ratio 1.384688, ranking ratio 0.430475, original 1.5 limits.
  Its coverage measurement covers four epoch-zero buffers. These measurements
  did not guarantee later training memory feasibility.
- Frozen arm configs retain 7 epochs / 7,182 steps, batch 256, 25-minute soft
  sessions with an 8-minute evaluation reserve, 29-minute hard leases, ranking
  macro MRR@25 selection, cull warmup/patience 4/4. The development continuation
  gate in the bound `run.py` is macro uplift >= .01 and each pool >= -.01;
  realized matched-exposure cost must also pass 1.5. No clean outer/adoption
  claim follows from this historical fixed-list development comparison.
- Job 13590 succeeded; `runs/inverse/architecture_packed_v1_control/run_state.json`
  confirms 7,182/7,182 steps. `best_metrics.json`: EMA, step 7,182, 0.1839468952.
- Job 13591 failed exit 1; attempt 10844 `stderr.log` shows CUDA OOM during graph
  capture/backward (requested 1 GiB). `stdout.log` reached evaluation step 4,104.
  Alternatives `best_metrics.json` stores EMA 0.1755942718 at step 4,104, while
  `run_state.json` still says running at 4,103 with an older best. The state file
  is stale and cannot establish a live process or completed experiment.
- `experiment/bounded_state_v2.json` is `blocked_with_evidence`; its coordinator
  log shows the failed executor and exit. Launch PID 2101508 is absent. No
  comparative conclusion or recovery action is authorized by this check-in.
- Acquisition continuation 13576 remains held, priority 0, zero attempts.
  Watcher PID 945620 remains present with its original deadline; it was untouched.

Preserved frozen controller SHA256 values:

| Original file under packed `experiment/` | SHA256 |
| --- | --- |
| `code_snapshot/scripts/inverse_architecture/execute.py` | `678804bc9698920c83788b60fb7b57c80f39c2c10a8790d70f22a87e5615cdae` |
| `execute_operational.py` | `58a23abf95051b30e8918aed225fe49b2ee2175fd5c8c3be05c2761ed9bdd17e` |
| `coordinator_v2.py` | `47d0ceca26dcb941b16a876d83b18f2510218e8deaa2ebc5decb599c85ceb857` |
