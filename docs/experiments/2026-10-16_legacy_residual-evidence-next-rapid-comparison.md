---
date: 2026-10-16
line: legacy
arm: residual-evidence-next-rapid-comparison
status: completed
result: forward fusion (alpha .5, v2 + FCP control head) on reserved fold1 RR25 .247 -> .326 (+.079; NP35 +.214, Pub208 +.035), conditional not W1; residual fits read in 2026-10-16_legacy_october16-fast-ablation-correction
topics: forward-model, neural-ranker
moved_from: ABLATIONS.md line 5276 at b2b89c7b
---
### 2026-10-16 — residual evidence, next rapid comparison (running)

Question: does learned fragment–peak evidence improve a frozen forward scorer when it is trained
as an incremental correction, rather than as a replacement trained on 1,024 identities?

- Fixed task: existing 1,024 training identities and 128 evaluation queries; at most four training
  acquisitions per identity, all evaluation acquisitions, eight epochs, B4, one matched initialization.
- Arms: exact full-fragment FCP-control LL; LL plus zero-initialized full-interaction residual;
  LL plus zero-initialized summary-only residual. Summary-only retains chemical states, eight evidence
  summaries, atom-relation summaries and dense fragment attention. Only peak↔fragment messages differ.
- Freeze baseline coefficient at one. Initial scores, support and tie ordering must match the baseline.
  Missing residual evidence contributes zero; it must never remove a valid baseline candidate.
- Export only per-acquisition LL/support, with exact query/candidate/SMILES/acquisition-occurrence
  bindings. Reuse the existing full MolStore. The baseline must not use the residual's 128-fragment cap.
- Prospective scientific bet: +0.02–0.05 RR25 over this FCP scalar, with 0–0.02 additional from full
  interactions versus summaries. These are subjective predictions, not intervals or W1/LB uplift.
- Both old dev64 and test64 are now inspected exploratory populations. Report them separately with
  paired rescues/losses, cells, learning curves and cost; do not select checkpoints on their results.
- Escalation: incremental, distributed rescues earn a small independent rescoring/repair experiment.
  No useful increment means redesign the evidence or objective, rather than expand the 24k recipe.

In parallel, prepare a separate 24-query C3 marginal-reach test (12 NP / 12 Pub), joined by metric
identity to exact completed edit support. New U/A/F output will be compared as unions with those
edits. Old B1 sources, stop request and 444 shards remain untouched. No result or job yet.

Execution preparation: exact scalar export13830 and new native residual parity/gradient proof13832
are queued with finite five-minute leases; fits are gated on that actual proof. The121-file frozen
runtime manifest is1fc50f7f…; baseline implementationbf7a1359… is independently approved twice.
Model479e7b35…/runtime6c22a0e8… and proofc4fc92bf… were independently reviewed;33 focused CPU
contracts passed, plus CLI produce/train/prove-residual help checks. The proof deliberately uses a
baseline requires-grad sentinel to reject any gradient leak; it is not a training-throughput price.

Forward fusion is a separate short contrast: exact20-epoch v2/control heads exclude folds1/4
(jobs13827/13828). Frozen protocolfdb1e69d… chooses alpha from{0,.25,.5,.75,1} using fold4 only,
with rank-percentile scores and smallest-alpha tie rule; reserved fold1 is the readout. Inference13831
has a four-minute lease. Support masks must match exactly rather than intersecting away candidates.
Native implementation and methodology reviews passed;11 focused fusion/helper tests passed.

**Forward fusion completed:**13827/13828/13831 succeeded. Fold4 selected alpha=.5;
reserved fold1 (243 queries) RR25 v2=.24705485/control=.29567706/blend=.32576285.
Blend−v2 +.07870800 (15 top25 rescues/4 losses); blend−control +.03008579
(19/1). Pub208 blend−v2 +.03480115; NP35 +.21424785, with NP/C3 only12 queries
and Pub/C3 −.0243456. This exceeds the prospective +.005–.02 bet but is conditional
forward-head evidence, not a W1 or leaderboard gain. Calibration grid and exact support/end-point
guards are in data/tmp/fcp_fusion_20261016_v1/report.json; inference/report took17.397s.
The useful next question is incremental value to the existing ranker, with a genuinely disjoint
calibration/readout contract, rather than enlarging a plain-forward mixture grid.

Exact full-fragment LL export13830 also succeeded in22.505s:39,527 supported candidate-acquisition
rows, payload SHA46a93a52…. Native proof13832 still gates both eight-epoch residual fits13834/13836;
scores13833/13835/13837 gate independently reviewed report13845. Reporter9a9f274f… and sibling
718a828f… are frozen separately. Its baseline numerical audit uses an explicit FP32 operation-error
bound against FP64 means, without changing ranking or relaxing the candidate/support contract.

**New marginal generation test queued:** prepare/export/decode13842–13844, each finite5m lease,
normal priority, one managed workload at a time. Reviewed runner1c3c3480…/config947a0469… are
frozen under data/tmp/alignment_marginal_launcher_20261016_v1. Output is a NEW namespace
data/tmp/measured_alignment_marginal_first3_20261016. Hash selection fixes12 NP/12 Pub C3
identities before checking E support:16 already have edit truth, leaving8 marginal opportunities
(5 NP/3 Pub). Preserve55 listed eligible acquisitions; adapt then normalize/average first3 per
identity (50 used,5 omitted). Common U relatives use the exact original per-query exclusion masks.
Prospective target: at least2 net new truths over E∪U, including1 NP, earns independent rescoring;
this is an ambitious decision threshold, not a prediction of leaderboard gain. No extra support
would argue for changing decoder/objective/search rather than buying more unconditional draws.
Both native reviewers approved source/mask provenance and E-union accounting;11 CPU tests pass.
Inherited decoder tautomer-cap and initializer exposure remain explicit limitations. No historical
B1 shard, source packet, stopped job, hold or queue priority was changed.

**Prospective incremental ranker protocol frozen:**
data/tmp/fcp_rank_increment_20261016_v1/protocol.json SHA3af8fc9371868dadb418a99164ff0698ef2a377b71b72fc3ea7833be864f5620.
Exactly two600-round fits on fold4 only, fold1 readout; use completed exclude-(1,4) heads.
Both feature_fraction=1, no jitter/tuning. Frozen W1-style inherited evidence plus fresh v2
summary/readout is the baseline; treatment adds control.fwd_readout and its six frozen relative/
ensemble transforms. Saved stage1 scores select the original top500/tail only, never a feature.
Retain unsupported-head candidates with null new features and existing ranker evidence; missing
truth counts zero. Use original .78/.22 default/NP-cleared worlds. Primary reservedfold1=243;
full fold1/cells and paired rank/top25 changes are descriptive. Subjective incremental prediction
+.01–.025RR25, with zero/loss plausible from W1 redundancy. This is a newly matched exploratory
fit, not archived bag8 W1 reproduction or untouched upstream validation.

Increment candidate021140e8… independently approved by methodology and implementation reviewers;
root7 focused tests/Ruff passed. Frozen runner/helper under the new packet's source/ directory.
Candidate readout export13846 and dependent two-ranker fit13847 are queued, normal priority,
exclusive finite5m/8m leases. The unstarted fit lease was extended from5m to8m after the worker's
2–4min fit plus preparation forecast; model rounds and scope are unchanged. Original forward-fusion
packet/results are untouched. As of submission,
an unrelated managed workload still occupied the slot; native residual proof13832 was protected
and queued. Submission is not an execution or scientific result.

