---
date: 2026-11-12
line: legacy
arm: november-7-prospective-phase-2-3-protocol-gated-and-unrun
status: legacy
result: pre-registration only: Phase 2/3 forward/chimera controls and inverse objectives gated on Phase 1 synthesis, unrun; records queue/lease policy (CASMI max-parallel-runs=1, CleanRL exclusive)
topics: compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7778 at b2b89c7b
---
### November 7: prospective Phase 2/3 protocol — gated and unrun

The [canonical continuation draft](docs/history/codex_phase2_global_optimum.md) records the
forward/chimera controls and proposed inverse objectives. It is not a frozen launch protocol
or a result. No Phase 2/3 source edits, shared-model changes or heavy compute precede completion
of the queued Phase 1 arms and synthesis. Outstanding definitions/exposure audits remain explicit.

CleanRL `18294` was made exclusive (managed limit 1). Overlapping CSLS
`18155` was stopped, exit 143, retaining two converged fold checkpoints solely for exact recovery; there
is no complete OOF quality result. Deferred resume `18298` was submitted at priority 0, max2,
15-minute limit, after-terminal `18294`, which has since ended. All pending CASMI work remains default priority, with
no priority promotions. Read-only inspection/documentation is allowed during the exclusive run;
no model/shared-source changes or compute are authorized during a declared resource stop.
Subsequently **all pending CASMI leases were set to max-parallel-runs=1**, priority 0 unchanged,
so later CleanRL jobs cannot overlap CASMI even if their own declaration permits three.
Standalone CPU fits are serialized; only explicit bounded internal batching can use up to two
heavy children within an exclusive CASMI lease. No external job was modified or preempted.

Later November 7 operational snapshot: the queue was paused=True, with active CleanRL
`18302`/`18306`, no active CASMI and 15 pending CASMI. This records observed state without
attributing the pause to a user instruction. Do not unpause or modify external workloads.
The continuation draft remains prospective; no Phase 2/3 implementation or compute was run.

