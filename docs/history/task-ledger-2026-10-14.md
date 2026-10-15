# CASMI task ledger, 2026-10-14

Holistic reconciliation by the lead session (df300cbd), started 14:22 PDT. Sources: the saved Codex
transcripts of sessions dee87699, 175b4d42, 95fcd1b9 and 765e3a37 (mapped through the cagents session
database to rollouts 01a126f6, 01a123e4, 01a12c01 and 01a132db), the smaller Oct 9–11 Casmi sessions,
`mlq show`/`mlq logs`, systemd units, artifacts and ABLATIONS.md. **Verified** means the lead checked
it in queue state or artifacts; **reported** means a session said it and the lead did not re-check it.

Standing goal (AGENTS.md): maximise the Kaggle CASMI 2026 leaderboard score. Best submitted system is
W1 (public LB 0.484). Data rules: never NIST/NPAtlas/NPASS/HMDB.

## Constraints in force

- The GPU is used by other workloads, so the lead submits no new GPU work. Existing queued Casmi GPU
  intent belongs to its owners and is listed below as a decision for the user. Nothing is cancelled or
  re-prioritised.
- CPU-only preparation, ranking and reporting stay out of mlq. The queue's single lease reserves the
  GPU, and session c98367ba reported cancelling FCP CPU jobs 13539/13548 for that reason (reported).
  Bounded systemd CPU scopes are used instead.
- Profiles are capped at two minutes. GPU sessions are capped at 25 min soft / 29 min hard, with
  resumable checkpoints and compile threads 2 (after the Oct 13 22:14 oomd kill of mlqd, reported by 469199b5).
- User decisions: no more v13 B1 baseline generation (Oct 13; `stop_requested.json` remains). Compare
  against DiffMS eventually. Released DiffMS/FRIGID weights are disallowed because of HMDB/UniChem provenance.
  Use TensorBoard only for run monitoring. Make runs fast before running them.
- Team visibility (user, ~14:38 PDT today): one visible lead pane; internal work goes to native subagents.

## Tracks

### 1. Inverse architecture critique: acquisition-set readout and fragment alternatives

- **Intent** (user to dee87699, Oct 10): "Execute the inverse architecture critique plan through audits, matched
  implementations and controls, correctness and compute validation, full justified experiments,
  ranking/fusion evaluation, and evidence-based adoption decisions."
  Protocol: [inverse-architecture-critique-plan.md](inverse-architecture-critique-plan.md).
- **Owner:** dee87699 (Codex, *Working*; last turn 21:25 UTC today). This track is active, so the lead does not touch it.
- **State:** **Verified:** 13560 `acquisition-end-to-end-fit-0` is running (pri 11, 29 min; attempt 10814
  started 14:17 PDT), and 13561 `inverse-fragment-packing-subphase-v2` is queued (2 min). **Reported:** extraction of all 30.85M
  candidate–acquisition pairs is complete. Two set-readout optimisations failed BF16 parity, so the
  original readout was restored. The warmed end-to-end cost gate passed and acquisition learning
  started; its first epoch/dev eval is saved, with no matched quality result yet. The fragment
  alternatives failed the 1.5× cost gate (training 1.26×, development ranking 3.16×, loader waits 4.03×),
  and a CPU sub-phase diagnosis is in progress.
- **Next:** matched acquisition-arm quality, then ranking/fusion. The fragment track needs its packing cost fixed before learning.

### 2. FCP (fragment-conditioned pooling, forward model): stage-2 transfer

- **Intent:** user to 175b4d42 (Oct 11): "see how this transfers over to score with stage 2". The Oct 11
  protocol clarification requires transfer even though the development gate failed (selected dev diff
  −0.002934, CI [−0.026, +0.021]). Protocol: [fcp-transfer-2026-10-12.md](fcp-transfer-2026-10-12.md).
  It compares five systems (W1, ctl/query × replace/add) with nested readouts, 8 paired jitter fits and
  reserved outer IDs only.
- **Owner:** 175b4d42 (Codex, idle; last turn 21:25 UTC). Its durable executor is
  `fcp-v3-transfer-coordinator.service` (**verified** active, PID 2203498, following 13562).
- **State:** **Verified:** cache `COMPLETED` equals the SHA256 of `transfer_cache.json` (5b049674…),
  covering 1,252,264 molecules. Posterior 13526 and readout contract 13533 succeeded. 13562 export contract (pri 0, 29 min) is queued behind
  cb-bc2 13563 (pri 50). No transfer quality fit exists yet.
- **Next (owner automation):** 13562, then two full exports, then 45 nested readout fits (GPU, mlq), then
  ranker fits/report (CPU scope). Total GPU time is unmeasured until 13562 completes.

### 3. v13 learned de novo generation, and what replaces B1

- **Intent:** user to 95fcd1b9 (Oct 11): take over the blocked Claude session's v13 work. Oct 12: "it's
  important that we see how useful it is for lb score/mrr uplift and C3 effectiveness … we need a
  baseline". Oct 13 to 765e3a37: "no more baseline b1s … Go on to the next things. We have to compare it
  against diffms and such at some point".
- **Owners:** 95fcd1b9 (B1/baseline and recovery; idle, fresh) and 765e3a37 (two-day run review,
  next-method implementation; idle, last real turn Oct 13 06:45 UTC, so stale; it should not be messaged).
- **State:** **Verified:** B1 is stopped; 444 of 682 partial B1 shards are retained. Measured-alignment
  preparation 13036 succeeded. **Reported:** 260,145 identities, 1,845,775 acquisitions and 26,326 adapter-dev identities. The G2
  condition-factorial certificate 13034 failed on CUDA-init order; the fix is applied but it has not been requeued.
  The DiffMS clean input adapter and comparison harness exist (21 CPU tests). No clean DiffMS retraining
  or inference has run.
- **Evidence so far:** on the 321-shard B1 snapshot, learned reach@512 was 77/321, with 27 truths absent from
  edit products. On the 83-identity dev prefix, reach was 8/83 with measured conditions and 30/83 with the clean molecular embedding.
- **Next:** measured-alignment audit and protocol (taken by the lead, CPU only; see below). Then a
  GPU-priced adapter contrast and the G2 certificate and factorial. The clean-DiffMS comparator is
  substantive multi-stage training.

### 4. RL-lens Phase 2a: `v3_mined8x` through the chain

- **Intent:** [rl-lens-plan-2026-10-12.md](rl-lens-plan-2026-10-12.md), Step 2a. Its owner session is
  unidentified: 175b4d42 and dee87699 both denied owning it, and no transcript containing the submit commands was found.
- **State:** **Verified:** all jobs succeeded. Stage 1 was a recorded tie. The **stage-2 result was unrecorded**:
  ctl 0.5195 vs arm 0.5286, diff +0.0091, 90% CI [−0.0025, +0.0212], p_better 0.898 (`mlq logs 12991`).
  On a single fit this sits between the adoption gate (CI excludes 0, or ≥ 0.01) and the falsifier (≤ +0.005).
  The plan requires stage-2 jitter means, which the lead has taken (CPU only; see below).

### 5. Completed Q&A sessions (no open work found)

Oct 9–11 sessions covered these topics, all closed by their final answers:
- public/private LB bias and agnostic selection;
- the analytical ceiling (~0.79–0.8, model-dependent);
- reliance on GLACIER/DreaMS-style solutions;
- validation cadence;
- the shared-actions plan (written to `docs/shared-actions-plan.md`, not executed);
- parameter counts;
- NIST licensing;
- the Kaggle DiffMS search (no public evidence that DiffMS gains on the leaderboard);
- W1 as the best system.

## Lead-owned analysis this session

| Analysis | Scope | Output |
|---|---|---|
| RL-lens 2a close-out | reproduce stage 2, 8-fit paired jitter, rescue/loss, apply the frozen gate | ABLATIONS entry; `data/tmp/p2_mined8x/s2_jitter*` |
| Measured-alignment audit | lineage/holdout/coverage of the 13036 packet, priced adapter protocol | `docs/history/measured-alignment-protocol-2026-10-14.md`; `…/measured_alignment_v1/audit/` |

Results: see the sections appended below when complete.

## Queue decision for the user (as of 14:36 PDT, verified)

| Job | Owner | Pri | State | Note |
|---|---|---|---|---|
| 13560 acquisition fit | dee87699 | 11 | running | ends by ~14:47 at the latest (29 min hard limit) |
| 13563 cb-bc2 tests | cb-bc2 | 50 | queued, protected | runs next |
| 13561 fragment packing | dee87699 | 11 | queued | 2 min |
| 13562 FCP export contract | 175b4d42 coordinator | 0 | queued | 29 min; more stages follow automatically |

Both Casmi supervisors auto-submit further GPU leases. They lose to any pri-50 job already queued. They do
not pause for cb-bc2 jobs that have not been submitted yet. The decision is whether to let them continue
or to ask the owners to pause new submissions.

## Loose ends

- `lose_c7.npy`, `lose_c9d.npy`, `win_c7.npy`, `win_c9d.npy` (Oct 8) are untracked at the repo root. Their origin is unknown; they were left alone.
- The large uncommitted working tree spans all tracks. Commits belong to the owners or need a user request.

## Update 15:25 PDT (verified)

- **Inverse acquisition learning:** fit-0 13560 (14:17–14:42) and fit-1 13564 (14:44–15:09) succeeded.
  fit-2 13565 started 15:11 under supervisor `learn.py` (PID 1971988; owner dee87699).
  Set-arm dev equal-cell MRR@25 by epoch 1–8:
  .1384 / .1463 / .1399 / .1447 / .1409 / .1428 / .1402 / .1393.
  The best is epoch 2, and train loss is flat from epoch 4 (0.1550 → 0.1541). The control arm is untrained.
  The cull rule (`acquisitions.py:1094-1100`) compares only epochs > 6 and needs 9 of them, so the
  earliest cull is epoch 15 (~16:05). Epoch 2's best never enters the comparison, so dev noise can
  carry the run to the 30-epoch cap (~17:50). Each epoch takes ~7 min including session restarts.
  User feedback (via cagents, ~15:20): the run "seems to produce no new information"; the owner should
  be mindful of resources. Cancelling or stopping it is not authorized. The owner was not messaged
  because its transcript has been silent since 14:25. Recommended amendment for the owner/user: stop
  the set arm at its epoch-15 check or now, select epoch 2, run the control arm on the same amended
  budget, and record the warmup-exclusion flaw.
- **FCP:** export contract 13562 failed parity. `spec_ll` max abs diff was 0.00265 nats against a 2e-5
  tolerance, with 395/2,496 elements mismatched (`executor/transfer_check.py:179`).
  `fcp-v3-transfer-coordinator.service` failed and stopped, so FCP submits no GPU work. The owner
  (175b4d42, idle since 14:25) needs to diagnose the export numerics (precision/compile path versus the
  reference) before any further transfer stage.
- **Other jobs:** cb-bc2 13563 succeeded. Inverse fragment-packing diagnostic 13561 succeeded.
- **Measured-alignment audit:** complete; see
  [measured-alignment-protocol-2026-10-14.md](measured-alignment-protocol-2026-10-14.md) and
  ABLATIONS ("measured-alignment supervision audit"). It was red-teamed and the high-severity findings
  were applied. The proposed decisive path is ≈18 GPU-h (extrapolated), with G2 first. It needs user approval.

## Update 15:52 PDT: acquisition learning, resource-aware recommendation (verified artifacts)

- **Run state:** fit-2 13565 succeeded. The supervisor submitted fit-3 13571 (running).
  dee87699's subagents Archimedes (`/root/acquisition_readout`, rollout 01a12761, polling
  every 60 s) and Plato (`/root/inverse_execution`, 01a12762) were writing at 15:51 PDT. The root
  rollout 01a126f6 last wrote at 14:25 because it is waiting on them. The owning team is live, but its
  root is not idle, so a cagents message would not be read until the root next becomes idle.
  The user directed: no stale wakeups. The user's resource feedback has **not** been consumed by the owner.
- **Same subtree, newly queued:** inverse-packed audits 13569/13570/13572 (2-min, pri 11, from
  `data/tmp/inverse_architecture_packed_v1`), submitted 15:26–15:40.
- **Set-arm dev MRR@25 by epoch:**

  | Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | MRR@25 | .138 | .146 | .140 | .145 | .141 | .143 | .140 | .139 | .143 | **.150** | .146 |

  The epoch-10 best (`set.pt` 15:44) is +0.0037 over epoch 2. It comes mostly from npC2
  (0.143 versus ~0.12–0.13 elsewhere), the smallest and noisiest cell, so it is within epoch-to-epoch
  noise. Train loss is 0.1541 → 0.1537 (epochs 7–10).
- **Projected cull from the frozen rule:** eligible epochs are those > 6. prior_best is the maximum of
  eligible[:-8] and recent_best the maximum of the last 8. The rule cannot fire at epochs 15–17,
  because epoch 10 sits in the recent window and beats prior_best by ≥0.003. At epoch 18,
  prior_best = 0.150, so it culls unless one of epochs 11–18 reaches ≥ 0.153. Expected cull is
  epoch 18, about 16:45–17:00 PDT (~7 min/epoch). The control arm then needs its own budget.
  Nothing in the trajectory predicts the set arm reaching ≥ 0.153.
- **Within the lead's recovered scope (done):** artifact analysis, the cull projection, and this
  record. The lead sends no messages to stale owners, submits no new GPU work, and does not touch
  queues.
- **Needs owner or user authority:** stopping the set arm before its frozen cull, or changing its
  budget. Either is a protocol amendment, because the preregistered policy is "maximum 30 epochs
  per arm, identical development plateau policy".
- **Recommendation:**
  - (a) Either stop the set arm now, selecting the epoch-10 checkpoint (`set.pt`), and run the
    control arm to the *same* actual exposure (11 epochs plus the identical cull rule), or let it
    reach the epoch-18 cull (~1 h more GPU).
  - (b) Whichever is chosen, make the decisive readout set versus control at matched exposure. No
    single-arm curve can answer the adoption question.
  - (c) Record that the cull rule excludes the warmup peak from prior_best. That is why it cannot
    fire before epoch 18.
  - (d) Archimedes's 60-s poll loop spends tokens without adding information. A blocking
    `mlq follow` on each session would be cheaper.

## Update 15:55 PDT: acquisition budget reassessed (supersedes the stop framing above)

- **Correction:** the run has three arms, `ARMS = ('set', 'independent', 'scalar')` (`acquisitions.py:44`), not a set/control pair. Every "control arm" above means the independent and scalar arms, which train after set under the same recipe. Outer prediction for each arm follows.
- **Epoch 10 (0.15004) is a new set best,** +0.0037 over epoch 2, and `set.pt` was rewritten at 15:44. "No gain since epoch 2" is withdrawn. Epoch 11 fell back to 0.1461. The gain is still a single-epoch excursion inside the 0.138–0.150 range, carried mostly by npC2, and it is not a stable uplift.
- **Lease bounds** (`learn.py:151-173`):
  - Each lease is 25 min soft / 29 min hard.
  - The supervisor resubmits `fit-N` until `report.json` exists. It stops early on a no-progress lease, a failed/held/cancelled job, or any change to the frozen recipe/protocol/source hash. A hash change holds the supervisor, so a protocol amendment requires a deliberate re-freeze and restart.
  - The stages are finite only through the per-arm 30-epoch cap and the plateau cull.
- **Budget** at a measured ~8.5 min/epoch including restarts:

  | Arm | Expected | Worst case | Notes |
  |---|---|---|---|
  | set | cull at epoch 18 unless an epoch in 11–18 reaches ≥ 0.1530; ~1 h, ~16:50 | ~2.7 h | |
  | independent | 15 epochs, ~2.1 h | 30 epochs, ~4.2 h | profiled wall ratio set/independent 0.95 |
  | scalar | 15 epochs | 30 epochs | per-epoch cost unprofiled |

  Remaining total is ≈5–6 h at minimum and ≈11 h at maximum, plus outer prediction.
- **Recommendation** (replied f0356c94):
  - Let set reach its frozen epoch-18 cull. No authority is needed, and stopping now saves at most ~1 h.
  - The real decision belongs to the owner/user: accept up to ~11 h serial (recommended unless contention has a concrete cost), or re-freeze to a matched cap of ~18 epochs per arm (roughly halves the worst case).
  - Cancelling after set loses the comparison and needs cancel authority.
  - Checkpoint: the epoch-18 outcome around 16:50.

## Update 16:56 PDT: replacement lead, reconciliation and close-outs (verified unless marked)

- **Ownership (checked by process table, queue and transcripts).**
  - The old lead a9e5983c (PID 2311598) is out of quota. Its child 4109223 has exited. 100540/100557 is a `pgrep` waiter that matches itself; it idles at 0 CPU and is harmless.
  - 48971/48987 runs `data/tmp/acq_redesign/neutral_priority.py`, a 12 h loop from 16:02. It forces CASMI-cwd queued/held mlq jobs to priority 0. It is authorized by the user's 22:59 UTC message "Also dropping your run priority to be neutral". It made its only change at 16:06:22: 13574 went from 11 to 0. This explains the priority change. No other actor changed it.
  - All 16 RL-lens fit files exist and no fit process is alive. The old native subagents have terminated.
  - **Safe quiescence point: now.** Retiring the old lead loses only the watcher. The new lead re-owns the watcher as an independent user unit after retirement, and not before.
- **Queue (16:56):**
  - 13573 cb-bc2 is running (other repo).
  - 13569 is protected_drain. 13572 and 13574 are blocked by its backfill window. 13570 waits on 13569.
  - Fit-4 13574 has **not started**, so the "~16:50 epoch-18 cull" checkpoint above did not happen.
  - Supervisor 1971988 is alive and waiting.
- **RL-lens 2a:** closed out in ABLATIONS ("8-fit jitter close-out"). The frozen gate was not passed and the falsifier was not triggered. Bagged +0.0112, 90% CI [−0.0007, +0.0242]. More fits of the same design cannot resolve this; step 2b does not run.
- **Acquisition:** see [acquisition-readout-redesign-2026-10-14.md](acquisition-readout-redesign-2026-10-14.md).
  - On outer, set epoch 10 (CPU BF16, GPU dev parity .999996) ties untrained mean_joint at −.0024 [−.0106, +.0054].
  - GBM readouts trail mean_joint whether trained in-sample or cross-fitted.
  - The remaining v2 compute (≈5–11 GPU-h) cannot change any next action. The proposal is `mlq hold 13574` (reversible), which needs owner/user authority. It supersedes the keep-vs-18-cap framing above.
- **FCP export parity 13562:** diagnosed on CPU as atomic-add nondeterminism amplified by BF16, compared at an unjustified 2e-5 tolerance (inference, see ABLATIONS). The proposed contract amendment and the base-vs-base GPU check belong to the owner. No FCP GPU work was started.
- **Measured alignment:** a cheaper staged plan (S0–S3, hard caps 1.5 h and 4.3 h before the futility gate) was appended to the protocol. It is not approved and nothing is queued.
- **17:15 amendment after red team:** acquisition reading changed to "v2 uninformative for interaction; no gain beyond calibration". Fit noise (≥ .013) dominates the single-checkpoint CI. The optional GPU confirmation was dropped, so the hard budget is 0 GPU-h. The next step is a CPU test of `fit_oof` with acquisition summaries. Old-lead retirement: watcher 48987 is protected by the transient `casmi-neutral-priority-handoff.service`, armed 16:59, which takes over only if 48987 exits before 04:02:31. Retirement point reported to the coordinator: now.

## Update 17:45 PDT: acquisition continuation held; W1 stacker (verified)

- **Coordinator clearance** (cagents fcd93fc3 / 906569fb) covers queued continuations of the v2 acquisition supervisor, under any job ID. At the 17:20 recheck 13574 was already **running** (started 17:17). `mlq hold` applies only to queued jobs, so I left 13574 alone.
- **Hold guard:** `data/tmp/acq_redesign/hold_continuation.py`, run as a transient unit. It acts only on a journal entry fit-N (N > 4) whose name and cwd match and which is still queued.
- **What happened:** 13574 succeeded at about 17:42, reaching set epoch 16 (dev at epochs 13–16: .1455, .1500, .1464, .1486). `set.pt` stayed at epoch 10. The supervisor submitted fit-5 **13576**, and the guard held it at 17:42:27 while it was queued. The supervisor 1971988 then recorded `state: held` ("job 13576: held") and exited cleanly.
- **Preserved:** `last.pt` (set, epoch 16 + 64,544 batches), `set.pt`, `training.json` and the prediction caches. No other job or priority changed.
- **To undo:** `mlq release 13576`, then rerun the unchanged `learn.py`.
- **Neutral-priority watcher:** exactly one, PID 945620 in `casmi-neutral-priority-handoff.service`, deadline 04:02:31.
- **W1 stacker** (ABLATIONS, "Acquisition summaries on top of production W1"): acquisition summaries, cross-acquisition features and the neural set readout add nothing detectable beyond W1. Pooled Δ ranges from −.0012 to +.0032 and every CI spans 0.
- **Final verification (17:50, after coordinator confirmation cec70b8f):**
  - Artifacts preserved:
    - `last.pt`: sha256 5c5f11013a3c0c2f…, arm 0 (set), epoch 16, batch 64,544.
    - `set.pt`: 29be62cdefb78977…, epoch 10.
    - `training.json`: a63067cb5a6cf66d….
    - `prediction_progress`: 16 dev epochs (json + npy).
  - Journal `learning.json`: state `held`, error "job 13576: held", `jobs['fit-5'] = 13576`.
  - Supervisor 1971988: exited. 13576: held, priority 0, 0 attempts.
  - The guard unit has finished (result success). No automatic release exists.

## Remaining gates (as of 17:50 PDT)

1. **Acquisition v2:** no action needed. Priority 2 is recorded as "uninformative for interaction; no gain beyond W1 or calibration". `mlq release 13576` would resume the run, but nothing supports doing so.
2. **FCP export contract 13562 (owner 175b4d42, stale):**
   - The owner or user should decide on the tolerance amendment: exact checks within a single run, and a base-vs-base envelope across runs.
   - One short GPU job (base graph ×2, wrapper ×2) would confirm the BF16 atomic-order diagnosis.
   - Not queued. The coordinator service stays stopped.
3. **Measured alignment:** decide whether to approve the staged plan (S0+S1 ≤1.5 GPU-h, futility gate at ≤4.3 h). Fix its in-sample adapter confound first; it is the same confound as the acquisition readout's. Nothing is queued.
4. **RL-lens 2a:** closed, inconclusive-positive. Step 2b does not run. Re-opening would need a different design, not more fits.
5. **Neutral-priority watcher:** PID 945620 runs until 04:02:31 and exits on its own. Nothing to do.

## Update from 20:21 PDT: holistic Sol lead reconciliation

The lead is session `41b9301e-9b6b-427d-b228-dd5b3e10562b`, native thread
`01a13d45-b4c3-7262-8b95-789c4c346243`, in the original channel
`22a11e40-a0a7-4149-a4cc-1a8921ef49e1`. Its current saved runtime model is
`gpt-6.1-sol`. No new visible session or Claude work was created. Two native
reviewers independently checked closure evidence and the remaining protocol.

This append is prepared in `.worktrees/holistic-status-20261014`, preserving the
original ledger bytes before it. It is not yet applied to main. The user-facing
status must distinguish current artifacts and dirty source from integrated
documentation or committed implementation. No experiment, fit, queue mutation,
service restart, held-job release or deployment was performed by this recovery.

### Fresh state, original obligations and ownership

| Track | Verified state and conclusion | Owner / remaining obligation |
| --- | --- | --- |
| Selected system | Staged W1 manifest still names inverse v3_frag, forward v2 and the guided rankers/readout; recorded public score .484. No new submission was checked or made. | Holistic lead; best recorded submitted artifact, not a new leaderboard query. |
| Packed inverse alternatives | Both arms completed 7,182 updates. Control .1839468952; alternatives .1877242081; paired macro delta +.003777313, 90% interval [-.023344542, +.030312878]. NP pool -.024986496, pub +.032541122. Continuation false. | Existing `/root/inverse_execution` child `01a12762-9db6-7bd0-968e-95a6dbe5ceb9` completed its report at 20:04. No promotion, outer evaluation or fusion. Parent dee87699 was not woken. |
| Acquisition readout v2 | 13574 succeeded. Exactly 16 set-arm epochs; best epoch 10. 13576 still held, priority 0, zero attempts; journal held; PID 1971988 absent. Independent/scalar neural arms never completed. CPU W1 stacker detected no gain from the tested added evidence. | Original dee87699 team execution; lead-owned authorized hold and CPU close-out. This recipe stopped for decision value, not because its original three-arm experiment finished or the wider mechanism was refuted. |
| RL-lens 2a | Sixteen fit artifacts; bagged delta +.011168, 90% interval [-.000723, +.024160]; C1 down in every fit. Adoption gate failed, falsifier not triggered. | Original submitting session unresolved; lead completed close-out. Contrast closed/inconclusive-positive. No 2b or repeated fits. |
| FCP transfer | `fcp_transfer_v3/execution.json` remains failed at export contract 13562; coordinator unit failed/inactive. Cache preparation and merge completed; no nested stage-2 transfer quality result. | Session 175b4d42 / native root 01a123e4, stale. Original selected-recipe stage-2 transfer remains unfinished. CPU atomic-order/BF16 diagnosis is an inference; no replacement GPU tolerance is validated. |
| v13 generation / alignment | B1 remains stopped under the user instruction. Preparation 13036 succeeded; measured packet contains no paired embeddings or trained adapter. G2 production-context certificate and clean DiffMS runtime/retraining comparison remain unfinished. | 95fcd1b9 handled B1/recovery; 765e3a37 handled next-method scaffold; saved sources confirm the audit/proposal was handed to the holistic lead. No stale peer was woken. |
| Future job names | Clean isolated branch `fix/future-job-names`, commits 7713e29 **and** c1ccfd0, previously verified 40 CPU tests and independent review. Final packed labels are `casmi-inverse-packed-control-s1` / `casmi-inverse-packed-alternatives-s1`. | Lead-owned patch; not applied to main or frozen execution. Needs actual source-owner handoff, including readable-name propagation into new freezes. Do not apply only 7713e29. |
| Legacy ensemble validation | Job 11343 remains held, priority 0, zero attempts. It validates old v3_frag + joint_x2 ensemble, not this packed/acquisition contrast. | Origin/holding authority not established. Leave held; do not silently treat it as a current continuation. |

Fresh queue inspection at 20:21 PDT found zero active mlq leases and no runnable
Casmi continuation; Casmi entries 11343 and 13576 were held. This is not a claim
that the physical GPU had no unmanaged clients. The neutral-priority watcher
PID 945620 and its unit were still active, with the original 04:02:31 UTC
deadline; they were untouched. The v13 TensorBoard exporter was active and also
untouched. The original backfill account in the older 16:56 section must not be
reused: the later coordinator audit reported backfill disabled and readiness
FIFO ordering, not a backfill exception (recovered user handoff).

### What the new packed result resolves

Final artifact: `data/tmp/inverse_architecture_packed_resume_v2/development_report.json`.
The original `inverse_architecture_packed_v1/experiment/bounded_state_v2.json`
still records its failed controller; that is preserved history, not current
experiment incompletion. Both final run states now confirm 7,182 updates.
Selected EMA steps are control 7,182 and alternatives 6,156 under the same
selection rule. Actual wall-time ratio 1.196377484 includes the failed OOM
attempt; cost passes, quality continuation does not.

All four cell signs are consistent by pool: both NP cells decline, both pub
cells improve. There are 33 rank-25 rescues and 23 losses, but macro top-1
declines .006631591. These statistics do not justify promotion on rescue count
alone. As an arithmetic sensitivity, holding the report's within-pool C2/C3
weights fixed, the observed gain changes sign at NP mixture weight .56566;
that is not an estimated hidden-test mixture or a new adoption criterion.
Ambiguity strata do not establish the original causal prediction: chemistry,
acquisition domain and small NP sample size remain entangled.

The execution owner reports a successful full-shape lifecycle proof and retained
packed masks plus deferred evaluation capture. Dirty main source reflects those
changes; it is not a published clean implementation. This lead's earlier CPU
diagnosis did not prove memory sufficiency and did not perform the later GPU
recovery. The owner did. No source ownership is inferred from its terminal status.

### Useful analytical work completed in this reconciliation

The original measured-alignment proposal's base and cheaper-staging sections
contradict each other: E0 changes from diagnostic to mandatory branch, and a
full 436-identity oracle gate is replaced by an ordered 83-prefix result under
different aggregation/budget. Calling those gates unchanged was incorrect.

[A coherent draft amendment](measured-alignment-reconciliation-2026-10-14.md)
now distinguishes upstream exposure from leakage, makes direct A-U/A-F decoded
utility the controlled question, labels the 150-query screen as futility only,
and explicitly removes the full oracle gap as a prerequisite in that cheaper
proposal. Its ceilings remain unapproved; no new packet or implementation was
made. It does not repair pre-existing B1 cap exposure by pruning the adapter.

Independent closure audit also found an inconsistent secondary RL log aggregate:
the printed jitter-mean headline +.019121 cannot equal the eight single-fit
mean +.009933 under the stated averaging. Grouping by floating weights may be
responsible, but the cause has not been established. Do not cite that secondary
aggregate/interval. The separately computed canonical bagged result and failed
gate remain the basis of the close-out. Earlier ABLATIONS wording “not closed”
is superseded by the lead's later closure, not an instruction to continue.

### Still unfinished, in priority order under the compute restriction

1. Reconcile the alignment draft and exact selection/gate/source contracts before
   any new prepared packet. This is lead-owned CPU design, not an invitation to
   embed/train or an automatic cross-fitting requirement.
2. Obtain explicit source-owner handoff for reviewed naming and engineering
   integration. Preserve all dirty main changes, original failed snapshots and
   final artifacts; no broad cleanup, cherry-pick or publication around owners.
3. Keep FCP's selected-recipe transfer, v13 decoded/full-chain utility and clean
   DiffMS comparison as open original obligations with explicit compute/contract
   blockers. New GPU work remains prohibited in this continuation.
4. Original inverse critique priority 3 (atom weighting) has not been tested;
   do not equate closed priority-1/2 recipes with completion of the whole critique
   plan. Earlier peak/energy audits and their deferrals also retain their scopes.

Casmi is not finished. The recent work resolved finite contrasts and improved
engineering, while new leaderboard improvement is still unproven. W1 remains
the selected reference in the checked local manifest.

## Update 21:35 PDT: analytical integration and exact contract recovery

Replacement lead session `e9b00b3b-6b70-4975-b739-75a9a662c197` remains in channel
`22a11e40-a0a7-4149-a4cc-1a8921ef49e1`. The cagents project listing showed only
this lead active; prior lead and inverse parent were idle. Neither was woken.
Native internal `gpt-6.1-sol` source, methodology and integration reviewers were
used; no additional visible pane or channel was created. CLI help exposes no
session-title rename, so no desktop or direct metadata-store workaround was used.
The prior lead was not closed: absence of useful native children/tools was not
established by the project session listing alone.

### Integration

Starting main was `d5fbec6fbcd18841c195f01a571c5b47e9b9611d`, already four commits
ahead of `origin/main`, with 75 dirty/untracked files. The reviewed paths had no
competing editor or dirty code overlap. Integration is staged in local ignored
`.worktrees/analytical-integration-20261014`, branch
`fix/casmi-analytical-integration`:

- `7713e29` -> `5d4b7af`; `c1ccfd0` -> `7e4013a` (both naming changes).
- `675421c` -> `ac4bc43` (ledger and analytical amendment).
- This follow-up adds the source/selection contract and preserves the original
  proposed protocol byte for byte, with historical contradictions explicitly
  superseded by the prospective reconciliation rather than silently erased.

Independent integration review reproduced 40 focused CPU tests, verified identical
naming patch content, checked the original document bytes, and found no actionable
code defect. No model, freeze, queue submission or frozen-source execution was
tested. Subsequent edits are analytical documentation/data only. The main-before
byte manifest and original untracked ledger are preserved under
`data/tmp/holistic_integration_20261014/`; main integration must preserve all
unrelated files and the entire old ledger prefix.

Remote publication is deferred: remote main lacks the inverse/v13 implementation
prerequisites in the four pre-existing local commits. A PR from this branch would
also publish those broader changes. This task finishes local integration without
silently publishing that accumulated implementation or pushing shared main.

### Source and selection outcome

[The exact analytical contract](measured-alignment-contract-2026-10-14.md) binds
recovered source registries, checkpoints, candidate-universe artifacts, all 900
validation identities, acquisition indices, the 436/428 gate and 464/458 selection
populations, a label-independent prospective 150-ID screen, and explicit selection,
aggregation and paired-resampling operators. All four original source registries
(482 copied files) and both checkpoint hashes match. Large raw/corpus arrays remain
declared-only where the bounded audit did not rehash them. The original inverse
source is recoverable; runtime enforcement is still absent.

The existing pruning masks reproduce 7,970 excluded identities but do not implement
maximum similarity over a declared metric-equivalent spelling universe. Final
pruning counts, A/F recipe/implementation, common new-U relatives, the production
correctness certificate and execution authority remain genuine blockers. No paired
adapter-training embeddings or trained adapter were created. This is a concrete
analytical packet, not a new ML study or an executable training freeze.

### Neutral-priority helper: corrected timezone interpretation

Read-only checks at about 21:29 PDT found PID 945620 sleeping under the existing
user unit `casmi-neutral-priority-handoff.service`, PPID 1058. Its unit began at
16:57:38 PDT, initially waiting for PID 48987. The handoff log records 17:09:21;
Python then runs with argument `10.8861`, interpreted as **hours from its own
monotonic start**, not an absolute time. 17:09:21 + 10.8861 hours is approximately
04:02:30.96 PDT on Oct 15, or **11:02:30.96 UTC**. The unit's embedded epoch
`1792062151` independently decodes to 11:02:31 UTC. Its bare description
"04:02:31" had been incorrectly labeled UTC in the earlier update.

Thus the observed 21:03/21:29 sleeping state is consistent with the configured
deadline. `RuntimeMaxUSec=infinity`; the Python loop supplies the finite deadline,
with up to its normal ten-second polling sleep around exit. This is a prediction
from source/arguments, not an observed future exit. The existing user-authorized
helper was neither extended, stopped, replaced nor reprioritized. Its log records
more neutralizations after fit-4; the old "only change" statement was time-scoped.

Fresh queue inspection found other projects active. Casmi 13576 and 11343 remain
held, priority 0, zero attempts. No queue, priority, supervisor, watcher or artifact
mutation was performed. W1 remains the recorded reference; the packed continuation
gate remains failed, FCP transfer remains unfinished, B1 remains stopped, and no
new leaderboard improvement is established.

### Completed local integration verification

Main was fast-forwarded to `a7f5b078cd421dd73c2d9ff82a662942997cfa0e`, containing
the three reviewed integration commits above and the exact contract follow-up.
All 73 unrelated dirty/untracked file hashes remain identical to the before
manifest. The original untracked ledger survives as an exact prefix of the
integrated ledger and as a backup; the original proposed protocol bytes are
unchanged. The integration worktree is clean. Nothing was pushed.

The same focused 40 CPU tests also pass **on integrated main with its preserved
mixed source** (7.33 s, CUDA hidden and OMP/Polars limited to one thread). This
second check covers the actual mixed checkout rather than merely repeating the
isolated-branch check. The integrated commit-range whitespace check passes.
Independent source/integration and methodological reviews found no actionable
remaining issue in the analytical packet; they did not validate a model runtime.
The exact final HEAD is the commit containing this completion entry; the local
machine-readable result is `data/tmp/holistic_integration_20261014/integration_result.json`.

### Watcher authority follow-through: preserve the finite original scope

The coordinator clarified that verified-owned, purposeless helper-only cleanup is
allowed; stopping was not requested. Saved original lead source establishes:

- `/home/marvin/.local/share/cagents/accounts/claude/d67d88ca-dded-45f9-882c-fd5d96064159/projects/-home-marvin-Documents-repositories-casmi/a9e5983c-de89-40a8-9520-58c95e120bdc.jsonl`,
  attachment line 1330, 22:59:40.820 UTC: user "Also dropping your run priority to be neutral".
  Attachment line 1396, 23:01:13.738 UTC: "that includes current runs, drop prio to neutral".
  Lines 1414/1429/1457 record packed-job neutralization, script creation and the
  successful 12-hour scope launch at 23:02:31.424 UTC. Twelve hours gives
  11:02:31 UTC the following day, not 04:02:31 UTC.
- Saved replacement source
  `/home/marvin/.claude/projects/-home-marvin-Documents-repositories-casmi/39494bde-eb15-405c-acbf-5df5e27b84c0.jsonl`,
  user lines 902 and 1280, explicitly preserves the same deadline, including
  **after** fit-5 was held and its supervisor exited. This is not authority scoped
  solely to the acquisition comparison. The later packed neutralizations agree
  with that broader implementation, but observed actions alone are not authority.

The helper belongs to the lead's handoff lineage, not the inverse supervisor or
another project's service. Exactly one matching helper was observed: PID 945620
in `casmi-neutral-priority-handoff.service`. Its script SHA256 remains
`78ac88fc67b1ccc2643fd1737df03fea305853c7c959598af1aa99d4ea8a301b`.
The actual predicate is queued/held, positive priority, cwd **string prefix**
`/home/marvin/Documents/repositories/casmi`; there is no experiment-ID or completion
test. Running jobs are not touched. The service has no finite systemd runtime
limit; Python's monotonic duration supplies the end condition, with normal
ten-second polling sleep. No guarantee of a wall-clock exact-second exit is made.

**Decision: leave the existing helper until its original deadline.** Current held
jobs at priority zero give it no immediate matching action, but do not establish
that the explicitly preserved, finite neutral-priority safeguard is purposeless.
Independent native source review reached the same conclusion. No helper stop,
extension, replacement, new monitor, queue mutation or supervisor change occurred.
Both 13576 and 11343 were rechecked held, priority 0, zero attempts. This decision
does not authorize new work or extend the watcher beyond 11:02:31 UTC / 04:02:31 PDT
on Oct 15.
