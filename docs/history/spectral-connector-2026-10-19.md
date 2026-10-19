# Matched spectral connector: prospective test, October 19

The completed14081/14085 records remain final. This is a new decoder-facing interface test, with
CPU qualification **MLQ14094/attempt11263** completed once in72.891s (exit0). Complete model study
**MLQ14095/attempt11264** failed its mandatory exact zero-offset memory
check before fitting, exit1 in99.407s. This is an engineering admission failure, not a scientific
comparison. The prospective protocol and initial queued receipts below remain historical. The user
authorized ordinary finite, source-bound, independently reviewed scientific iteration; no new root-permission gate is required.

## Contrast and exposure

Freeze the existing inverse encoder and generator. Both connector arms receive normalized U and
the final global spectrum-condition state after inverse LayerNorm, before projection and unit-vector
normalization from the SAME chosen acquisition. Direct also receives128 padded contextual peak states; pooled replaces each valid peak slot with the
pre-projection global state. Preserve slot type/index, peak-count covariate, masks, connector parameters and
four output condition tokens. Both add zero-initialized residuals to original generator condition
outputs. This tests incremental localized-state access above an already contextual global state;
it does not confound that access with recovery of information discarded by normalization/projection.
Zero initialization is algebraically intended to preserve the initial route. Exact compiled numerical
equivalence is a separate admission requirement; it subsequently failed as recorded below.

A fresh census found189863 original training and21386 original development identities absent from
EVERY frozen decoder-gradient-eligible corpus row. These are eligibility-absence claims, not a
reconstruction of the decoder's stochastic draw history. The inverse encoder has been trained on
this permitted pool, and earlier adapter diagnostics used its development population. This is a
conditional C1 feasibility test, not a pristine outer population or unseen-chemistry claim.
Validation900 is unsuitable as a pristine outer alternative: the decoder selected on its development
half and used residuals from the complementary half during training. None of those900 identities
or the previously inspected24 truth keys enter this new target/rival pool.

Complete intentional task:1024 training identities,128 development,128 checkpoint-selection,
128 evaluation, one prospectively chosen acquisition each. Original-development identities are
reserved for evaluation; original-training identities partition by a fixed SHA namespace into
training/development/selection. Target roles are metric-identity disjoint. Held roles contain64
mutual wrong-identity donor pairs each. Donors match full formula, library, adduct, mode, domain,
resolution, exact six-value CE pattern with at least one finite CE, and actual retained peak count.
Swap only peak-state values, retaining target U/pre-projection global state/masks/covariates.

Qualification deterministically rejects unsupported graphs BEFORE choosing targets, donor pairs or
rivals. Freeze canonical plus three unique legal spellings, full formula/heavy schedule, vocabulary
and max length162. Same-formula fixed rivals comprise the donor plus up to seven lexicographic
qualified peers from the full clean retained pool. No model features, losses or success-selected
aliases influence these choices. Report counts and reasons for graph exclusions. Cross-role rival
graphs never become training targets merely through candidate membership; report their exposure.

## Recipe, readout and falsifiers

Each arm completes12 epochs at batch64:192 optimizer updates and12288 target strings. Cycle the
four fixed spellings uniformly with a fixed identity phase, three visits each. Same acquisition,
identity order, spellings, initialization and exposure for both arms; fused AdamW lr.0003,
weight decay.01. Train ordinary unconstrained token-mean cross-entropy through frozen generator
weights; only the connector updates. No independently fitted feature scaler or additional objective fit; both connectors contain matched
learned LayerNorms.

After every epoch, select using ONLY128 selection identities and their four target spellings:
mean over identities of mean over four strings of unconstrained sum NLL / active prediction count.
Choose the minimum across epochs1–12, exact ties earliest. Development/evaluation/rival scores
never select weights. Training loss, selection curves and selected epochs remain separate facts.

End evaluation scores all three held roles, each declared identity and four strings, in five views:
original U, direct genuine, direct swapped, pooled genuine, pooled swapped. Primary margins use
truth logmeanexp(K4 constrained first-EOS SUM likelihoods) minus the strongest declared wrong
identity's equal-K4 score. No token-length normalization in margins; finite support is not complete
identity probability. Pooled swap invariance is checked directly. Score all declared cases; no
outcome-dependent shrinkage, new queries, sampling or full-chain step.

Subjective mechanism forecast on128 evaluation queries requires ALL: mean direct-genuine minus
pooled-genuine margin≥1nat; positive difference on≥72/128; mean direct-genuine minus direct-swapped
margin≥1nat. Failure of any component falsifies this recipe's forecast. Report all query cells,
paired donor gains/discordances, library/domain/e180 composition and threshold distances. The64
mutual pairs and shared formula rivals make128 outcomes dependent; no claim of128 independent units.

A separate practical safeguard requires nonnegative mean direct−U margin and rescues−losses≥0
before considering continuation on practical grounds. This is a no-regression safeguard; equality
is not evidence of improvement. The mechanism forecast alone can pass when both
heads damage U. Report direct−U and pooled−U margins, target NLL and rescues/losses. Neither gate
licenses deployment or an MRR claim. The original14081 four-rescue gate stays failed regardless.

## Resource and source admission

Aggregate ceiling **1800 seconds**, including startup, failures and compilation: one CPU
qualification attempt≤300s (independent SIGKILL290s), then one complete model-study attempt≤1500s
(SIGKILL1490s). Both use normal priority0, max_parallel_runs1, max_attempts1. Queue waits and human
review are not compute time. Unused CPU allowance does not increase the model cap. No retry,
reset, downsize or fallback. CPU qualification uses empty CUDA_VISIBLE_DEVICES and no neural imports.

The model lease includes source reconstruction, full1408-row inverse export, both full fits,
checkpoint selection, full scoring and publication. Native BF16 CUDA, fullgraph compilation, no
CPU/eager/precision fallback. In the same lease, first64 training memories must match original U
exactly at zero offset, and the first real optimizer step must show finite nonzero connector gradients
with no generator gradients. These are mandatory admission checks, not separate smoke runs.
Full/factorized/cached numerical parity remains unproven; selected target NLL permits a narrow
full-versus-factorized diagnostic without additional model passes.

Cost must be assessed against actual qualified batch/token counts before model admission. Previous
14081 decoder timing was compile-dominated: first batch20.190s, remaining29 together.209s, with
max subsequent batch.0163s. Scaling its entire38.596s by score count would overstate steady scoring
cost. New connector/backward compilation and whole-plan reconstruction are unmeasured risks.

Frozen CPU planner SHA `958c937f581b3e532f11c73e3b8dd4e5be63350d92e1c0a4ec02ceac27143c76`;
connector model `f297504b04f98e0e3813f46319cd18a4ed142141eac5c8213ef1f388aa935b99`.
Root41CPU tests and Ruff passed; independent method/source reviewers separately approved this
exact CPU-only stage after tests. Its source snapshot/actual job JSON are in
`data/tmp/spectral_connector_cpu_qualification_20261019_v1/`.
New code: `src/casmi/denovo/spectral_connector.py`, `scripts/v13/prepare_spectral_connector.py`,
`scripts/v13/run_spectral_connector.py`, with corresponding focused tests.

The qualified plan, exact runtime consumer, execution request and launcher require final independent
review before fitting. Existing snapshots/checkpoints/results and all60 unrelated dirty files remain
preserved. B1/stopped sampling/fullchain, held jobs, paid compute and queue policy remain untouched.

## Actual CPU qualification and prospective admission

The exact plan SHA is `91b52478c8f57587642b26948ffb99cf7e8509466169eaa37317a1734a311c12`
(16.16MB). All1408 targets and384 held queries qualified;3402 held identity records,13608 strings,
68040 five-view scores and2802240 active end-score predictions. Graph qualification checked3197
unique keys, rejecting15 unsupported neutral-formula records and5 without four unique legal spellings
before target/rival selection. All three held roles contain64 mutual pairs.

Evaluation is entirely128 Enveda-180/timsTOF spectra, all at128 retained peaks. Development is124
Enveda-180,2MassBank,2Pluskal; selection126Enveda-180,2Pluskal. Training is648Enveda-180,341Pluskal,
14MassBank,14RIKEN,7MoNA;441/1024 have128 peaks. Exact-match donor selection concentrates the test
population; no broad cross-instrument generalization follows. Evaluation paired measured precursor
m/z absolute differences have mean0.00031875 and maximum0.0011. Matching theoretical formula/adduct
and acquisition class does not erase measured calibration differences. A swap effect need not
uniquely identify chemical localization or incremental information content.

Complete cost:22 inverse export batches;384 total optimizer updates (192/arm),24576 training
strings/1028712 active and1771776 padded predictions;12288 selection strings/505680 active predictions
across all24 arm-epochs. End scoring uses1065 at-most64-string decoder batches and30 query-memory
batches. Previous comparable steady decoder batches imply roughly17.4s at the observed0.0163s
maximum, excluding new shape/compile/assembly costs; this is a reference, not an upper bound.
Whole-source reconstruction took72.891s in the CPU lease. New backward/connector compilation,
384 training updates and host scoring are unmeasured. The fixed1500s model ceiling leaves substantial
room over the observed reconstruction and historical inference costs; it is an engineering risk budget,
not a runtime guarantee. Original300+1500 aggregate allocation remains1800s with no borrowing/reset.

Runtime SHA `3ecd42ce780c6700f81ed0ecc2dd05d4d31324d928085e7f4b6b7ac41a40c79f`;
execution-request SHA `8c69e85aae373b444c6fe1bcc8547d151147c29ab30aa141f52dd07256af179c`;
launch-spec SHA `b0ab7b80f89ee41f3050d6d1f7302a6a8a6572df3750e7f9b7f5648a7cb61040`.
All69 focused CPU tests and Ruff pass. Independent final runtime/launcher reviews pass; actual-plan
admission reviews independently approved the sole1500/1490s study. Source/readiness packets live under
`data/tmp/spectral_connector_readiness_20261019_v1/`; execution uses a separate fresh output tree.

## Actual model admission

MLQ14095 returned queued/zero attempts with max_attempts1, max_parallel_runs1, priority0,1500s
scheduler cap and external GNUtimeout SIGKILL1490s around launcher/consumer/descendants. The exact
actual-job handoff JSON is `data/tmp/spectral_connector_execution_20261019_v1/queued-job.json`;
review receipt is `data/tmp/spectral_connector_readiness_20261019_v1/final-admission-review.json`.
Both independent native method/source reviewers verified actual frozen plan/request/spec hashes,
exposure accounting and fresh output protection. Root source-bound launcher composition passed
without model calls, including exact authority fields and exclusive one-use rejection.
Evaluation128 occupies32 formula groups, selection/development43 each;64 donor pairs are not
independent of the shared formula rivals. At admission, no outcomes existed.

## Actual terminal failure and interpretation

MLQ14095/attempt11264 exited1 once in99.407s. Fresh authority/source reconstruction completed
68.709441s; all1408 inverse rows/22 batches exported by84.999003s using compiled nativeBF16.
The mandatory first64-training zero-offset check then raised `zero-offset U memory equivalence
failed before fit`. No optimizer was constructed, no connector fit/checkpoint/selection or held
scientific scores were produced. Gradient admission was not reached. Only `scores/feature_audit.json`
was published. The failed frozen runtime/request/source copies remain unchanged.

The guard combines mask inequality OR memory inequality and did not publish which arm, which
comparison, dtype, finite status or error magnitude. Thus even a small BF16 rounding difference is
NOT established. Source inspection by root and both independent reviewers found no obvious
algebraic route discrepancy; the extra zero residual/connector graph could change compilation or
fusion, but that is a hypothesis. Nonfinite offsets or captured state also remain unexcluded.
Mathematical zero initialization plus arithmetic CPU composition did not establish exact nativeBF16
compiled memory equivalence. The exact gate correctly stopped the study. No tolerance is chosen
after the failure and no causal account is forced.

The direct-vs-pooled forecast, swapped-input falsifier, practical U safeguard and C1 scientific
question are **UNTESTED**, not passed or falsified. Original14081 failed rescue gate and14085
specificity result are unchanged. No deployment or spectral-information conclusion follows.

Aggregate actual scheduler time is72.891+99.407=172.298s against the original300+1500=1800s
allocation. Both sole attempts are closed; unused allowance does not create a retry, reset, reduced
panel, new seed or model authorization. Terminal job JSON, stdout/stderr and failure accounting are
preserved under `data/tmp/spectral_connector_execution_20261019_v1/`. The original `queued-job.json`
is only the initial handoff; `terminal-job.json` is the terminal receipt. All60 unrelated hashes match.

Concrete next prerequisite: expose exact mask/finite/dtype/magnitude evidence before the unchanged
zero-offset assertion, with pure tensor CPU tests. This improves diagnosability without weakening
admission or running another model. Resolving the compiled route discrepancy remains necessary
before a scientifically interpretable connector experiment. No replacement GPU job is submitted.

## Diagnostic source follow-up, no execution

Editable runtime now SHA `92f5a7f71d20c19cef82c2c9b0ab73db1e00dd3f64ad9b7ae50f2d8a722346ba`.
It durably publishes one attempted-arm memory audit before the SAME `torch.equal` mask/value
gate, with actual tensor dtypes, shapes, finite counts, differing-element counts, max absolute/RMS
and explicitly defined symmetric relative errors. Neither tolerance nor additional neural passes
are introduced. Separate residual/intermediate-condition telemetry remains unavailable; no cause
is inferred from this unexecuted improvement. Pure-array CPU tests exercise durable publication
before mask/value/nonfinite/shape failure and the exact pass case. Root73 focused CPU tests pass
(2.54s), Ruff clean. Independent final source review approved the diagnostic-only patch and separately
passed32 runtime CPU tests (2.39s). The failed3ecd source packet and original
request remain byte-for-byte intact and bind14095. No replacement model is queued.
