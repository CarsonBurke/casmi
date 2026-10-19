# Matched spectral connector: prospective test, October 19

The completed14081/14085 records remain final. This is a new decoder-facing interface test, with
CPU qualification **MLQ14094/attempt11263** completed once in72.891s (exit0). Complete model study **MLQ14095** actually returned queued/zero attempts. The user authorized ordinary finite, source-bound, independently
reviewed scientific iteration; no new root-permission gate is required.

## Contrast and exposure

Freeze the existing inverse encoder and generator. Both connector arms receive normalized U and
the final global spectrum-condition state after inverse LayerNorm, before projection and unit-vector
normalization from the SAME chosen acquisition. Direct
also receives128 padded contextual peak states; pooled replaces each valid peak slot with the
pre-projection global state. Preserve slot type/index, peak-count covariate, masks, connector parameters and
four output condition tokens. Both add zero-initialized residuals to original generator condition
outputs. This tests incremental localized-state access above an already contextual global state;
it does not confound that access with recovery of information discarded by normalization/projection.
Zero initialization preserves the initial route, not later learned behavior.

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
independent of the shared formula rivals. No outcomes yet.
