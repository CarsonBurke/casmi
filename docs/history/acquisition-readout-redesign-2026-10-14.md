# Acquisition readout: decision value of the remaining v2 compute and a cheaper design (2026-10-14)

Status: **proposed protocol amendment, red-teamed, not executed.** No mlq job, supervisor or queue state was
changed. Stopping v2 needs the authority in the last section. Question source:
[critique plan, Priority 2](inverse-architecture-critique-plan.md) and its gates table. Frozen run:
packet `data/inverse_architecture/acquisition_cost_execution_20261014_v2`, outputs
`runs/inverse/acquisition_cost_20261014_v2`, evidence `data/inverse_architecture/acquisition_evidence_d6f2edb066a5`.
Scratch evidence: `data/tmp/acq_redesign/` (all CPU).

## What the remaining compute buys

The recipe itself scopes v2 as "historical W1 dependencies; fixed-list engineering evaluation, no
adoption claim". Its decision role in the plan is a sequencing gate: "if the frozen-state treatment
helps", test end-to-end query-group training. State at 16:30 PDT: set arm 12 epochs (dev MRR@25
.138–.150, best epoch 10 = .15004, `set.pt`). Fit-4 13574 is queued and has not started. Remaining under the frozen
recipe: set to its cull (expected epoch 18), then independent and scalar from scratch to ≤30 epochs
each, then outer predictions. Remaining compute is ≈5–6 GPU-h expected and ≈11 h worst case at the earlier ≈8.5 min/epoch; the red team measured 455 s/epoch and gets ≈4.5–8.3 GPU-h.

Training evidence is the frozen baseline's **in-sample** output (manifest field
`baseline_training_state`). Same-formula top-1 is .93 on train versus .33 on dev and .43 on outer
(`review_method/insample.json`). Train groups are positive + ≤31 baseline decoys with ≤4
acquisitions. Dev/outer groups are ~500-candidate W1 lists with 1–7 acquisitions.

## Evidence gathered instead (CPU, ≈15 min total)

Metric: frozen `metrics` (equal-cell MRR@25, metric-key dedup). Uncertainty: cell-stratified query
bootstrap.

| Readout on outer (1,159) | MRR@25 | − mean_joint, 90% CI |
|---|---|---|
| untrained mean_joint (= mean inv + mean xe) | .1823 | reference (preregistered primary) |
| untrained mean_xe (selected post hoc on dev) | .1745 | −.0078 [−.018, +.002] |
| **neural set, epoch 10, CPU BF16 (protocol precision)** | .1800 | **−.0024 [−.0106, +.0054]** |
| neural set, epoch 10, CPU FP32 | .1839 | +.0015 [−.0051, +.0081] |
| neural set, mid-epoch 13 (`last.pt`), CPU FP32 (red team) | .1652 | −.0172 (−.0184 [−.027, −.009] vs epoch 10) |
| untrained mean inv + 3·mean xe (w selected on dev, red team) | .1860 | +.0037 |
| set epoch 10, outer queries with ≥2 acquisitions (n = 745) | — | +.0005 ± .0039 FP32, −.0006 ± .0040 BF16 |
| GBM scalar / independent / interaction, in-sample trained | .1617 / .1772 / .1787 | −.021 / −.005 / −.004 |
| GBM scalar / independent / interaction, cross-fitted OOS | .1700 / .1756 / .1684 | −.012 / −.007 / −.014 |

- **Neural set readout:** `oos_screen/set_outer_cpu.py`. Dev parity against the run's own GPU
  predictions for the same checkpoint: score corr .999996; dev MRR CPU-BF16 .1499 vs GPU .1500.
  Precision alone (FP32 vs BF16) flips 104/1,159 outer queries and moves outer MRR by +.0039
  [+.0006, +.0088]. That is a numerical noise floor about half the +.008 adoption threshold.
- **GBM screen:** `oos_screen/screen.py`. LightGBM lambdarank with one fixed setting and 300
  preregistered rounds; 100/600 are reported as sensitivity only. Features: mean/max of inv and xe
  (scalar); plus symmetric pools of scores, PCA-8 of states and query metadata (independent); plus
  cross-acquisition features (interaction). Fitted either on 20k in-sample train groups or by 5-fold
  cross-fitting on dev+outer, grouped by truth molecule. Every learned arm sits below mean_joint on
  outer. Cross-fit minus in-sample shows no systematic sign (+.008/−.002/−.010). Interaction minus
  independent is −.007 [−.021, +.006] outer and −.002 dev. On dev the independent/interaction arms sit
  above mean_joint (+.006 to +.012, CIs span 0) but below mean_xe; the scalar arms sit below both. Dev (415) and outer disagree in level and ordering, consistent
  with noise (dev SE .010–.014).
- **Production ranker:** `src/casmi/rank.py` `fit_oof` already learns a cross-fitted LambdaRank over
  inv/xe/joint mean and max with the other system features. A readout's LB value is only what it adds
  beyond that.

- **Checkpoint noise (red team, `review_lead/check2.json`).** The set intervals above hold only for
  the epoch-10 checkpoint; they exclude training variance. Mid-epoch-13 weights lose .018 outer and
  .013 dev against epoch 10, and dev and outer move together. 7 of 12 epoch-end dev values sit below
  mean_joint's dev .1447. Epoch 10 is therefore the dev-selected high point of a trajectory that
  usually sits below mean_joint. Fit-to-fit variation (≥ .013) exceeds the outer MDE.
- **Output offset (design defect).** set10's raw scores sit near −268 (p1 −282, p99 −254). The
  softmax loss is invariant to a constant, and biases are excluded from weight decay, so rankings ride
  on small differences atop a large offset. That plausibly explains why BF16 versus FP32 flips 104
  queries. Any future readout should centre its output or compute the scalar head in FP32.
- **GBM screen limits (red team).** The cross-fit scalar GBM, given only the four inputs that sum to
  mean_joint, lands .012 below that sum. Varying only the round count moves it over .150–.170. The
  screen is learner-limited and underpowered, so it is weak evidence. A one-parameter reweighting
  says more: mean inv + 3·mean xe, selected on dev, gains +.0037 on outer, more than set10.

**Interpretation (revisable).** v2 is **uninformative about the Priority 2 hypothesis**. Its training
evidence is in-sample (train top-1 .93 vs dev .33). Train groups have ≤4 acquisitions and ≤31
same-formula decoys. Evaluation lists have ~500 candidates, ~22% of them from other formulas, and up
to 7 acquisitions. What the data do show: a readout trained on this evidence gives no fixed-list gain
over mean_joint beyond what score calibration provides. That holds for one checkpoint, at an MDE of
.010–.012 that excludes fit variance. There is also no gain on the multi-acquisition subset, where an
interaction effect should appear. None of this tests cross-acquisition interaction trained out of
sample, or end-to-end query-group training.

## Can the remaining v2 compute change the next action?

Next actions it could gate: (a) adopting a readout into the pipeline, (b) end-to-end query-group
training, (c) LB.
- **Set to its cull.** Changes the selected checkpoint only if an epoch in 13–18 reaches ≥ .1530 dev.
  The trajectory (.139–.150) gives no reason to expect that. Even then its outer would be judged against
  a tie whose upper bound is ≈ the gate.
- **Independent and scalar arms.** These attribute *between* learned arms. The adoption, sequencing
  and LB questions need a learned arm to beat the untrained reduction and add beyond the ranker. Set
  does not beat mean_joint. A set − independent win would therefore mean a worse control, not a useful
  readout.
- **Lost by stopping:** neural in-sample numbers for independent/scalar, a realized-throughput cost
  record, and the protocol's GPU-BF16 confirmatory outer number for set. CPU BF16 reproduces GPU
  on dev to .0002, so dropping that number loses little.

Conclusion: no plausible v2 outcome changes (a)–(c). Its expected information per GPU-hour is near zero for the user's LB goal.

## Amended design (replaces the remaining v2 stages)

1. **Stop v2 at its current safe point.** Hold queued 13574. Do not restart the supervisor. Preserve
   `last.pt` (set, epoch 12 + 65,808 batches), `set.pt`, `training.json` and the prediction caches as
   the record. Do not resume under v2, so the old lead's v3 span-read packet
   (`data/tmp/acq_redesign/packet_v3`, prepared, unreviewed) is not needed.
2. **No GPU confirmation (dropped after review).** CPU BF16 matched GPU on dev to .0002 (corr
   .999998). The expected GPU outer number is therefore near −.0027 (inference). Fit noise of
   ≥ .013 makes even a favourable value uninterpretable.
3. **Record, do not close:** "v2 uninformative for interaction. No fixed-list readout gain detected
   beyond calibration. Hypothesis untested with out-of-sample training evidence." End-to-end
   query-group training remains **gated, not refuted**: the plan's gate requires a frozen-readout
   gain first.
4. **The one follow-up worth funding (CPU, owner of `rank.py`).** Add per-candidate acquisition
   summaries to `fit_oof`'s cross-fitted pool: inv/xe min/std, n_acq and a few unlabelled state PCs.
   Measure the change in full-system MRR. This asks the useful version of the
   independent-arm question on the real pool, and at the margin that matters for LB.
5. **Not proposed:** a cross-fitted neural Stage B. At n ≈ 1.26k truth-present queries, fit noise
   would dominate. Also not proposed: a pool from the 3,474 `baseline_heldout_keys`, which roughly
   doubles n at best; spectrum and list availability is unchecked.

**Hard total budget of this amendment:** 0 GPU-h. CPU used ≈25 min including the review, against
≈4.5–8.3 GPU-h of v2 training plus prediction (red-team estimate at 455 s/epoch).

**Review:** an independent red team re-derived every headline number with its own metric code. It
found no bug in `screen.py` or `set_outer_cpu.py` and agreed with stopping. It corrected the framing
from "closed, no gain" to "uninformative" and added the checkpoint-noise, reweighting and
multi-acquisition results above. Scratch: `data/tmp/acq_redesign/review_lead/`.

**Claims supported:** readouts trained on in-sample frozen evidence show no detectable fixed-list
gain over mean_joint beyond calibration. For the neural arm, this is a single checkpoint and fit
variance is larger than the MDE. The remaining v2 compute cannot produce adoption evidence.
**Claims not supported:** anything about cross-acquisition interaction trained out of sample,
end-to-end query-group training, or the ordering of the set, independent and scalar neural arms.
**What would change the next action:** the `fit_oof` acquisition-summary test showing a full-system
gain, or a new population with out-of-sample training evidence at several times the current n.

## Authority needed

Only `mlq hold 13574` (reversible: `mlq release 13574` and re-running the unchanged `learn.py`
resumes with the same job and checkpoint, because the supervisor's `submit` is idempotent on
`jobs['fit-4']`). The supervisor (PID 1971988, owner dee87699 under a cagents-native holder) then
records state `held` and exits. Nothing running is killed and no GPU work is added.

## Follow-up result: acquisition summaries on top of W1 (2026-10-14, CPU)

Run after coordinator clearance (`data/tmp/acq_redesign/fitoof/stack.py`; details in ABLATIONS). The
1,573 development+outer queries were scored with a cross-fitted conditional logit on W1's out-of-fold
score plus acquisition features. No added feature set beats W1 on pooled MRR@25. The differences run
from −.0012 to +.0032, all 90% CIs span 0, and the MDE is ≈ .011. The preregistered primary contrast,
summaries − known, is −.0034 [−.0068, −.0005]. Development and outer disagree in sign for every arm,
including the control that only re-adds features W1 already has. The step-4 follow-up therefore
gives no reason to re-open Priority 2 at this evidence scale.
