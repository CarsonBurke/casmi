# FCP transfer and forward discrimination design, 2026-10-12

Status: implemented and CPU-frozen; GPU parity and cost validation pending. User requested intellectual
optimization while GPUs are saturated, including actual coding. No transfer jobs were launched.
Executable packet: `data/tmp/fcp_transfer/manifest.json`; source/data/runtime hashes and readiness
checks bind the implementations described here. This is not transfer-quality evidence.
The [original FCP protocol](fragment-conditioned-pooling-plan.md), including the October 11 requirement
to measure stage-2 transfer despite development gate failure, remains in force.

## October 14 resumption amendment

The original packet remains a preserved preparation record. Corrected execution will
use a new packet after independent review. The standalone selected development
comparison is complete; neither neural arm is retrained. Full stage-2 transfer remains
unmeasured. Reconstruct the exact historical fourteen-observation composition posterior
and retain default/cleared-world reciprocal ranks so posterior weighting is possible.
Report e180's unretrieved-structure component separately from reserved NP/PUB outer
queries; do not silently impute its treatment effect as zero.

The actual W1 shortlist contains 1,371,319 candidate rows and 1,252,264 unique SMILES.
The existing shortlist molecule cache lacks 560,256 required strings. Prepare compatible
cached records and missing records in durable CPU shards, then merge with bounded
memory; a single uninterrupted full rebuild is inappropriate. Cache compatibility
checks and any weaker provenance assumptions must be recorded.

The full-shape correctness/compilation lease has a 29-minute hard limit. Time the
steady profiling window separately, capped at two minutes, and report cold compilation
and initialization too. This changes the original two-minute combined profile limit
before the new jobs, allowing native compiled execution to be validated without
substituting a smaller shape or eager model. Compile concurrency is two workers;
quality fits keep the original recipes and bounded resumable sessions.

Shared-queue coordination subsequently established that mlq's single lease reserves
the GPU. Session c98367ba reported cancelling the CPU-only cache leases 13539
and 13548 and requested CPU preparation outside that queue. This is reported
attribution; the inverse session dee87699 explicitly denied issuing cancellations. Accordingly, pure chemical cache
preparation/merge now runs in a low-priority CPU scope (two-core quota,4G memory,
no swap,23-minute soft/29-minute hard sessions). Intended CPU LightGBM fits and
reporting use a four-core/12G bounded scope. Neural export, GPU correctness and
readout fitting remain normal-priority mlq jobs. This resource-dispatch overlay is
recorded separately; the v3 packet's scientific workers, models, lists, folds and
recipes remain immutable. No other session's jobs are preempted. Do not queue the
CPU-only cache or rank/report stages on the GPU's single lease again.

## Why finish transfer, and what it can identify

FCP changed atom pooling inside the same enumerated support. Its selected development difference
was −0.002934 with a wide conditional interval; the query arm was culled at its best observed ranking.
The selected control and query have unequal training exposure and selection opportunities. Transfer
therefore estimates the practical value of these selected recipes, not adaptive attention's isolated
causal effect or its attainable performance under a different training policy.

The useful question is whether their different errors supply stage 2 with complementary evidence.
Finish this existing obligation before another forward architecture campaign, but do not occupy
saturated GPUs with speculative variants. CPU source/interface audits are worthwhile now. Neural
scoring and readout fitting wait for available queued capacity.

Preserve five declared systems: freshly nested current W1 forward evidence; replacement with fresh
control; replacement with query; addition of fresh control; addition of query. Compare query versus
fresh control separately within replacement and addition, and each versus the W1 reference. Do not
select the best variant on outer outcomes and present its score as an unbiased gain. Historical W1's
saved readout or boosters cannot serve as the matched freshly nested control.

## Actual compatibility findings

Checked source paths:

- FCP neural execution: `data/tmp/fcp/code_snapshot/src/casmi/forward/`, pinned by
  `data/tmp/fcp/experiment.json`; live `src/casmi/forward/` has the same relevant output interface.
- Preserved W1 machinery: `data/organization/v13-20261011/omni/source/src/casmi/forward/readout.py`,
  `studies/nested_audit.py`, `studies/s2_sensitivity.py`, and `rank.py`.
- Archived shell references: `data/tmp/v12/fwd/feval.sh`, `data/tmp/v10_g/fit.sh`.

The referenced `.worktrees/omni` source is absent. Live source has no `forward.readout` module. FCP's
scorer has no `--peaks` flag, and its model returns `spec_ll`, `explained`, `log_noise`, `log_item` and
diagnostics, not the archived scorer's required `peak_dens`. The archived model has additional
configuration/model machinery and must not silently replace the FCP model when loading its checkpoint.

The bridge should retain the exact frozen FCP architecture and weight loader and add a diagnostic
export around its existing calculation. Archived `peak_dens` is the **gate-free** item density relative
to uniform, `peak_dist + log_range`. FCP's `peak_items` already includes `log_sigmoid(-t)`, so its
equivalent is `peak_items - log_sigmoid(-t)[peak_spec] + log_range`. Prefer forming gate-free edge
likelihoods before the segmented log-sum-exp, avoiding subtraction of nearly equal quantities.
Exporting `peak_items + log_range` would introduce the candidate-dependent noise gate into a feature
whose old semantics explicitly exclude it. This changes no trained parameters or likelihood values.

The archived readout uses eager FP32, ragged query batches and Python query loops. It is a semantics
reference, not a compliant implementation under compiled BF16 requirements. A bridge must preserve
query-level listwise loss while compiling static full-query blocks; segmented log-sum-exp, accumulated
scores and normalizers should remain FP32. Missing scores and zero-peak acquisitions retain explicit
failure status. Full-shape profiling is required before any fit; historical FCP development scoring
speed does not establish readout throughput.

## Nesting, pairing and cost contract

Use the original production shortlist rows; development's same-formula subset does not represent
stage-2's multi-formula competition. Freeze candidate keys, acquisition IDs, metric-equivalent identity
labels, development/outer membership, query weights, outer folds, readout train sets, stage-1 fallback,
and all source/checkpoint hashes before scoring. All systems receive the same missing-truth denominator.

The archived nested audit implements the correct second-order exclusion: for outer fold f, its readout
is trained outside f; training queries in g receive the readout trained outside both f and g. Five
single-fold and ten paired-fold readouts cover the five-fold chain per neural source. Reuse these fits
between replacement and addition; fit both the existing and new readout under the same exclusions in
addition. Addition needs distinct score namespaces: archived `load_scores` accepts `name=path`, and
feature recognition uses the suffix after the final dot. Plain joins of two `fwd_ll` columns are unsafe.

Fit weights must derive from the same full production pool, not each arm's scored truth subset or
shortlist, and metric-equivalent identities must share folds. The saved development and reserved outer
queries are disjoint by that identity, but the outer set was historically inspected: reserved for this
selection is the defensible scope, not never-seen chemistry.

Archived `s2_sensitivity` perturbs forward columns while keeping `fit_oof`'s default seed fixed. It
measures numerical input perturbation sensitivity, not independent neural replications and not a
complete estimate of optimizer/readout-fit uncertainty. Keep eight paired fit indices and frozen folds;
changing `fit_oof(seed=...)` otherwise changes the live ranker's fold assignment too. Define pairing
by candidate key and source channel, so addition's extra columns do not consume RNG draws and change
the shared W1 perturbation. Shared columns receive identical perturbations across all systems.

Nested readouts remove the readout-to-ranker label path. They do not remove historical stage-1 to guided
reference/pool dependencies, weight estimation or inspected design choices. Label the result conditional
transfer on frozen W1 lists. A strictly new outer full-chain claim requires upstream regeneration inside
folds, with markedly higher cost; do not quietly turn this obligation into that architecture campaign.

Storage observed: the existing W1 peak dump occupies 512 MB; two comparable FCP exports would be
roughly another 1 GB only if shortlist/acquisition layouts match. This is a planning extrapolation,
not an audited upper bound. Share immutable caches, store score tables plus fit artifacts, and avoid
copying 1.2–1.7 GB training directories. Runtime remains unmeasured for the bridge. Require a ≤2-minute
full-shape queue profile with compile/replay times, candidate throughput, peak memory and tail latency;
then estimate complete export and 45 readout fits from measured steady throughput. Neither a reduced
population nor eager FP32 fallback supplies feasibility evidence for the declared recipe.

Implementation accounting: peak-cell budget 4,194,304 chooses full-query batch size; observed W1
maximums C=500/P=768 give B=8. Support is preserved. There are two exports, 45 nested readout fits,
three readout-prediction stages, 200 single-outer ranker fits and one report: 251 base stages, with
additional resumable readout sessions when needed. The ranker port avoids five redundant fold fits
per outer context. Jitter-mean query reciprocal rank is explicitly distinct from a bagged candidate
score ensemble. The report's historical posterior and deployment-cost gates remain pending.

## Preferred forward bet: first distinguish objective from information

“Add a discriminator” is insufficiently specified. The existing W1 readout already learns weighted
listwise softmax over actual production shortlisted candidates using per-peak density, density relative
to the best rival, support prevalence and peak descriptors. Its existence means a failure may reside in
the per-peak representation, the rival distribution, transfer/nesting, or upstream truth loss.

Generation currently truncates by sequence probability before spectral reranking. Retain chemistry-valid
proposals through the proposed spectral selection diagnostic first. A scorer cannot rescue discarded
truths; evaluate truth-present rivals separately from the all-query system measure.

The preferred cheap investigation is a truth/rival decomposition on retained, valid, same-formula
generated and edit candidates. Compare item-support overlap, per-acquisition density residuals,
candidate noise gates and existing readout margins. Stratify by generator source without using source
as a feature. Use independently estimated emission perturbations, acquisition holdouts and
formula-matched spectrum swaps to distinguish measurement instability from representation shortage.
Keep ties and unsupported truths explicit. This is diagnostic, not permission to tune outer results.

If measured evidence supports an objective mismatch despite sufficient per-peak information, train a
residual discriminator on actual deployed rival lists with the likelihood objective retained as an
anchor, and avoid feeding generator probability or source labels into the forward residual. A fixed
candidate score makes retrieval/search behavior more stable than an exclusively set-relative score;
candidate-relative evidence can remain an optional downstream feature. Test held-out proposal families
and expanded rival pools: improving only same-generator contenders is compatible with provenance
learning. Full-network fine-tuning is warranted only after demonstrating that the frozen representation
cannot support the useful residual, since it multiplies scoring/mining/nesting cost and increases the
risk of losing measurement calibration.

## Preferred ambitious process mechanism, if representation is the bottleneck

Allow sparse, mixture-compatible intensity redistribution among enumerated fragment actions **before**
formula/item aggregation. The current model normalizes a distribution over all valid items and merges
fragment contributions into `row_logits`; predicted unobserved mass can already reduce observed-peak
density through that normalization. An explicit detector/censoring model is a different hypothesis.
The current intensity-weighted density objective does not by itself model the probability of a complete
observed peak-count/detection event, so it should not be used as a complete Bayesian likelihood claim.

Construct sparse chemical relationships from existing cuts, contained fragments and formula losses;
condition a residual message on sender/receiver fragment states, acquisition context and relation
descriptors, then perturb intensity logits before the existing marginal likelihood. Multiple branches
remain active; no single-parent or one-path constraint is justified by a pooled MS/MS spectrum.
Support and measurement model remain fixed for this contrast.

Controls need more than shuffled edges: compare a local head with the same edge descriptors summarized
without neighbor correspondence, and shuffled correspondence preserving descriptor marginals and
degree. Those separate chemical descriptor information from actual relational computation. Changed
assignment entropy alone cannot establish chemical correctness: fragments with identical emitted m/z
are observationally nonidentifiable within one acquisition. The meaningful prediction is improved
held-out acquisition intensity and independent connectivity rescues at matched support/cost, surviving
expanded candidate pools and downstream refitting. A useful gain without these controls remains an
engineering result, not evidence that a latent fragmentation process was recovered.
