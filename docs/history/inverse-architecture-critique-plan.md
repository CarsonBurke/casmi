# Inverse architecture critique and experiment plan

Date: 2026-10-10. Status: execution reauthorized after performance work; acquisition extraction and remaining fragment profiling stopped for further performance work.
Input audit complete; full first256 training-plan capacity audit selected256. Frozen fragment
correctness passed54 tests; frozen acquisition correctness passed29 tests. Pageable loaders,
worker lifecycle and unused-source loading have since changed and passed CPU regression checks;
new source-bound capacity audits, frozen correctness and full-shape performance evidence are required before training.
The cancelled coordinators' old snapshots must not be restarted as evidence for these changes.
Acquisition extraction also requires adequate disk space: only5.6GiB was free at restart, below
the required full-population allocation plus8GiB reserve. Execution evidence is in ABLATIONS.md.

The selected inverse model has attention-based global-token readouts, but compresses candidate
fragment alternatives and multiple acquisitions before all their distinctions can be used. Test those
two mechanisms first, then atom pooling, peak selection and acquisition metadata. A lossy operation
is a hypothesis about a bottleneck, not evidence that replacing it improves ranking. Preserve useful
means and sums until a controlled comparison establishes their cost.

## Baseline and scope

Use [v3_frag's saved recipe](../../runs/inverse/v3_frag/config.json),
[inverse model](../../src/casmi/inverse/model.py),
[graph encoder](../../src/casmi/forward/model.py),
[fragment matcher](../../src/casmi/inverse/fragments.py), and
[scorer](../../src/casmi/inverse/score.py). Bind an executing source snapshot and checkpoint hashes;
live source is not necessarily identical to the source that produced the selected checkpoint.

The spectrum tower reads up to 128 peaks through six width-384 transformer blocks; the molecule
tower uses a width-2048 fingerprint MLP to initialize a global token in six width-256 graph blocks.
Both produce unit 512-D embeddings. The two-layer cross head reads the acquisition token and 64
strongest contextualized peak states against candidate graph states. It receives formula annotations,
fragment-match codes/statistics and mean states of matched atoms and their complement.

The matcher favors minimum `cuts + abs(hydrogen shift)`, unions atom masks of tied alternatives,
and chooses the smallest-error tied match for its code. The scorer exports mean and maximum across
acquisitions of retrieval, cross and pairwise joint scores. Collision-energy input retains availability,
mean and range. These are the inspected compression points; this is not a comprehensive bug audit.

Do not replace either encoder, share a forward tower, change candidate generation, introduce external
checkpoints or add unrelated losses in the first contrasts. Allowed data remain competition data,
PubChem, COCONUT and LOTUS; NIST, NPAtlas, NPASS and HMDB remain prohibited.

## Priority 1 Preserve alternative fragment explanations

**Critique.** A union of tied atom masks can represent no individual feasible fragment. Averaging that
union loses which atoms belonged together in each explanation. Code, mass error and atom summary can
also refer to different aspects of the tied set. The current head can compensate through individual
atom attention, so the size of the ranking penalty is unknown.

**Audit before training.** On frozen development candidates, measure unmatched/single/ambiguous peak
rates; tied-set sizes; union inflation relative to individual fragments; and observed intensity in
ambiguous peaks. Separate truths and competing isomers, acquisition domains and molecule sizes.
Deduplicate identical atom-mask/ion-state explanations for reporting; preserve the current match-count
definition in the control. Record fragmentation overflow and lower-cut fallbacks.

**First contrast.** Keep the current matching preference and enumerated support. Replace the tied union
with individually represented best-penalty explanations. Each alternative receives separate fragment
and complement summaries, its cut/ion/shift state and mass error. Let the associated contextual peak
query attend to these alternatives, then feed the resulting evidence into the existing cross head.
Retain ordinary cross-attention to the full molecule and retain unmatched flags.

Use packed alternatives and segmented attention, not dense peak-by-fragment-by-atom tensors. Define
deduplication, numerical behavior and overflow handling before training; report retained explanation
coverage. If a cap is necessary, freeze a label-independent ordering and cap from development
coverage/cost measurements. Do not quietly choose one arbitrary matching fragment.

**Prediction.** Same-formula ranking improves particularly for queries with substantial ambiguous
fragment evidence. Single-match queries should show less change. Improvement confined to extra
capacity or changed support does not establish that preserving alternatives caused the gain.

**Controls and follow-up.** Use a fresh matched union control. If the treatment helps, add a control
with the same evidence-module capacity fed the existing union summary. Only afterward test keeping
higher-penalty matches and learning their preference; that changes support as well as representation.
Do not describe discriminative attention weights as a calibrated fragmentation posterior.

## Priority 2 Learn how acquisitions contribute together

**Critique.** Independent per-spectrum scores reduced to mean/max cannot explicitly reason about
complementary evidence or contradictions across energies/adducts. Max can favor an accidental match;
mean can dilute a diagnostic acquisition. Conversely, these reductions may be robust under sparse
supervision and acquisition shift.

**First contrast.** Freeze the baseline towers and cross head. For each candidate, create one token per
acquisition from its retrieval/cross/joint scores, candidate-conditioned final cross-head acquisition
state, and known acquisition metadata. Use a small permutation-invariant set transformer: two width-128,
four-head blocks and one learned query readout, followed by LayerNorm and a scalar projection. Preserve
individual spectrum encoding and masks. Train on real query groups and their frozen candidate lists.

Compare against mean/max with matched learned calibration as a scalar-only practical reference. The
primary interaction control is an independent per-acquisition MLP given exactly the same token inputs
as the set transformer, followed by concatenated mean/max hidden-state reductions and a scalar MLP.
Match parameter count and training budget as closely as practical, and report remaining differences.
This separates richer input evidence from cross-acquisition interaction. Record feature dimensions,
training exposure and preprocessing hashes before execution.
Require train/development/outer identity separation for this learned readout; generating training
groups must not silently expose held-out targets or their equivalents.

**Prediction.** Gains concentrate on acquisitions with complementary evidence, not merely more
spectra. Evaluate one-spectrum queries, real spectrum-count strata, and deterministic subsets by
energy/adduct coverage. Repeated identical acquisitions should not create unwarranted confidence;
report duplication sensitivity rather than assuming all repeated measurements are uninformative.

If the frozen-state treatment helps, separately test end-to-end query-group training under a new
protocol. Its objective and data exposure must be matched to a query-group baseline. This first
readout test cannot establish that the existing single-spectrum training objective is optimal.

## Priority 3 Test fragment atom weighting separately

**Critique.** Equal weighting of contextual atoms may suppress a diagnostic boundary or local motif.
Means also reduce explicit multiplicity information, though annotations and graph states already
contain related information. This does not justify replacing every mean with attention or sum.

Once the representation choice in priority 1 is resolved, hold that choice fixed. Compare its existing
fragment/complement means with learned peak-conditioned masked atom attention, using projected atom
keys/values shared across fragments. Start with four heads and width-256 output. Condition queries on
the peak state and fragment chemistry, and provide explicit member counts to both arms. Keep the full
molecule cross-attention available.

Use a capacity-matched projected-mean control. If an additive attention branch helps, compare removal
of the direct mean branch separately. Padding/unmatched evidence must remain finite and correctly
masked; atom permutation must preserve predictions. The prediction is improved same-formula margins
at comparable support, rather than merely visually selective attention.

## Priority 4 Check peak selection and collision energy information

**Peak selection.** Quantify discarded intensity, unique mass/formula support and disagreement among
competing candidates before widening the model. First compare strongest-64 cross queries against a
deterministic, candidate-independent mass/loss-diverse selection of 64 peaks from the same 128 tower
peaks. This isolates selection at equal token cost. Test 128 cross queries or 256 tower peaks only as
separate contrasts with explicit cost budgets. Contextual retained peaks can already carry information
from the full tower input, so truncation alone does not prove evidence is lost at the cross head.

**Collision energy.** Audit how often distinct known energy sets share the same mean/range, and whether
the store distinguishes stepped-energy acquisitions from unknown values or replicates. If materially
present, replace the summary input with a masked learned embedding of the recorded energy set and its
count. Match capacity against an MLP of existing summaries plus count. Metadata cannot recover
energy-resolved spectra that were never measured or stored. Keep this separate from spectrum-set
aggregation.

## Evaluation and decision rules

Follow [the evaluation contract](../validation.md). Before decisive runs, freeze query identities and
acquisitions, metric-equivalence exclusions, development/outer split, candidate lists, formula subsets,
weights, source/config/cache/checkpoint hashes and all fitted dependencies. Audit initializers and any
readout training data. Historical W1 guided lists can be an engineering reference, but do not claim
clean outer generalization when their learned upstream dependencies have seen the evaluation queries.
Use nested dependencies or disclose the residual contamination explicitly.

Select checkpoints on one preregistered development ranking rule, identically in each trained arm.
Report standalone MRR@25/top-1, same-formula margins and rescues/losses; then marginal value after
fusion. Separate NP/PUB/E180 and C1/C2/C3 wherever supported, and report spectrum count, ambiguity,
size, unsupported-graph and fragment-overflow strata. Fixed-list results measure discrimination;
all-query system results additionally count absent truths and shortlist losses. Common-supported
results are diagnostics, not the headline.

For a changed inverse model, first score the same frozen lists to isolate discrimination. Then
rebuild stage-1 ranking and top-500 shortlists within the declared nesting, rerun downstream forward
evidence and refit fusion to measure reach/cut changes. A changed inverse score can change the guided
pool itself; evaluate that full-chain consequence separately. Never insert missing truths.

Proposed practical gates, to freeze before runs:

| Gate | Requirement |
|---|---|
| Development continuation | At least +0.01 macro C2/C3 MRR@25 over the matched control; no NP/PUB C2/C3 aggregate regression exceeding 0.01 |
| Outer adoption | At least +0.008 full-system MRR@25 under frozen composition weights; paired 90% interval lower bound above zero; PUB regression no worse than 0.005 |
| Cost | At most 1.5x matched-control training time at equal exposure and scoring time at equal lists for each individual contrast |

These are engineering thresholds, not predicted effects or assumed statistical power. Measure available
query counts and paired precision before committing compute. An imprecise result is inconclusive;
amend gates prospectively if the available population cannot support the intended decision. Report
mixture sensitivity, C1 regressions, acquisition-count shifts and ranker-fit sensitivity. Resample by
query/molecule within declared cells; ranker refits do not constitute neural-training replications.

Use one complete deterministic recipe per neural arm, with matched shared initialization, sample
exposure, optimizer/schedule and checkpoint eligibility. Do not use shortened training as quality
evidence. For readout-only contrasts, use the same frozen evidence, training groups and budget.
Historical v3_frag remains a practical reference rather than the fresh causal control.

## Implementation and compute contracts

Queue GPU work and substantial shared-resource preprocessing through mlq, respecting active jobs.
Profile realistic full shapes before training. Keep BF16, compiled execution and CUDA graphs; bound
temporary storage, reuse molecule encodings, and avoid Python loops over peaks/fragments/atoms.
Use bounded static-capacity packed buffers with offsets, lengths and validity masks, or declared shape
buckets, for alternatives and acquisition sets; dynamic packed lengths alone cannot satisfy CUDA-graph
capture. Freeze capacity/bucket coverage and overflow behavior before decisive execution.
Record peak memory, training throughput, candidate throughput and query tail latency. If cost fails,
redesign or amend the budget before training rather than shrinking only the treatment's exposure.

Required tests cover alternative membership, tied/duplicate explanations, masks and overflow; atom
and acquisition permutation; unmatched/empty inputs; finite useful gradients; and compiled/captured
parity. Tests establish implementation correctness, not ranking quality. Optional warm starts require
explicit shared-tensor transfer and matched control initialization, not merely equal RNG settings.

Append execution and outcomes to [ABLATIONS.md](../../ABLATIONS.md) using the
[record schema](README.md#record-format). Preserve failed/interrupted attempts and scoped negative
findings. Update maintained context only after observations exist. No leaderboard submission or
production replacement is authorized by this plan alone.

## Execution order and deliverables

1. Freeze the baseline and audit fragment ambiguity, acquisition groups, peak coverage and metadata.
2. Implement and validate separate fragment alternatives; run its matched contrast and fusion check.
3. In parallel only if compute permits, prepare the frozen-state acquisition-set readout and controls.
4. Test adaptive atom weighting after fixing the fragment representation; test peak/energy changes
   only when their audits identify enough affected examples to justify compute.
5. Combine independently useful changes in a new matched contrast. Marginal gains need not add;
   preserving alternatives may reduce the need for adaptive atom weighting.

Deliver source/config manifests, correctness and cost records, paired ranking reports, failure and
rescue tables, and an adopted/not-adopted/inconclusive decision per contrast. The objective is better
molecule identification under the real compute and acquisition distribution, not elimination of
pooling as a stylistic preference.

## Audit-based execution decisions

Input audit 12594 completed. Sampled best-match ambiguity was 10.41% of selected
peak/candidate pairs; 10.20% had a union that was not an individual explanation.
Continue priority 1 subject to the remaining gates. Capacity 128 fails sampled
coverage; 256 covers the sample completely but is not selected until the full
first-256 training-plan audit passes. Priority 3 still waits for the representation
decision.

The audit found 3,786 of 14,819 sampled candidate-support disagreement peaks outside
the strongest 64 cross queries. Prepare the equal-token diverse selection contrast
after priority 1; the audit alone does not prove ranking damage. Zero distinct
recorded energy sets shared mean/range across the audited 6,559 spectra, so defer
the separate energy-set embedding contrast for this population. This decision
does not establish that the summary is sufficient on other acquisition populations.

Historical negative exposure remains unresolved: stored-key filtering admits one
ordinary-decoy equivalent, whose reachability and conditional replay are being
audited. Fresh fragment arms use corrected masks and shared fresh initialization;
frozen historical readout results remain engineering contrasts with explicitly
limited generalization scope.

Acquisition population preparation is complete: 262,351 train, 415 development
and 1,159 outer C2/C3 groups, with 30,848,740 acquisition/candidate pairs. The
pair arrays alone exceed the provisional 12 GiB storage allowance. Freeze exact
all-artifact accounting and a revised byte budget/reserve before extraction;
preserve every frozen row, acquisition and existing feature precision. Offsets,
headers and final identity/formula arrays must be included, with remaining
allocation checked on sparse-file resumes. The candidate 24 GiB allowance remains
provisional until that complete accounting supports it.

Acquisition CUDA rerun 12608 passed all 13 checks. Stream-fixed captured-step
proof 12611 passed all six selected checks after the original asynchronous
sequence reproduced the assertion. Full training-capacity audit and the frozen
full experiment correctness/cost gates remain required.


## Execution update: full capacity and historical exposure

The first256 full training plans contained1,038,931 pairs and15,447,019
explanations. Cap256 retained99.9379% of explanations and fully represented
99.9858% of pairs; cap128 failed the99.5% explanation threshold. Sampled
held-out development retained100% at256. The frozen comparison uses256 and
must still monitor real-collation coverage; these measurements do not certify
all future tails. See `data/tmp/inverse_architecture_stream_v2/capacity_choice.json`.

The complete7,182-step historical ordinary-negative replay found3 draws of the
sole corrected held-out conflict,2 before the selected checkpoint. This replay
binds current code/data and the saved recipe/shape; it cannot establish the
actual historical draws or gradients without the historical source/input bytes.
The frozen historical acquisition comparison retains its engineering-only
scope. Fresh fragment runs use corrected exclusions and shared fresh weights.
See `data/tmp/inverse_architecture/historical_negative_exposure_v1/report.json`.

## Prospective acquisition cost-scope amendment, 2026-10-14

The original validated full-token numerical readout remains unchanged. The prior
1.5 cost gate measured resident-model host-issued CUDA iterations and excluded
real feature packing, transfers and ranking; it rejected evaluation at2.24025,
with0.1204ms/query absolute excess. Two query/output-pruning variants failed their
predeclared BF16 numerical bounds and are not adopted.

The amended cost gate retains1.5 for both training and evaluation, applied to
complete real-data wall windows. It uses20 distinct epoch0 training batches
(actual512×4×294) and32 real development queries (actual500×7×294 padded shape),
including the largest acquisition group and eight queries per frozen cell.
One-query evaluation and natural per-query D2H/completed-population stable ranking
are retained. Two windows per arm use set/independent/scalar then reverse order.
Training includes CSR packing, standardization, H2D, ranking loss/backward and
fused AdamW. CUDA synchronizes only at training window boundaries. Startup,
full evidence verification/normalization fitting, compilation/warmup and resident
model timings are separately reported, not added to common window time.

The exact prospective contract is
`configs/inverse_architecture/acquisition_cost_protocol.json`. Each train/evaluation
profile has a2m hard mlq cap; incomplete windows cannot pass. All arm, source,
evidence, quality-recipe and cost-protocol bindings must agree. The complete
maximum30-epoch/cull quality recipe and historical contamination qualifications
are unchanged. This amendment is about operational cost, not quality selection;
full learning is authorized only after both unchanged thresholds pass.

### Prospective warmup-method correction, 2026-10-14

The first amended profiles completed but rejected both ratios (train8.5305,
evaluation1.5074). Their first transformer windows were far slower than their
second, while control windows were similar. Resident-input warmup did not certify
steady fresh-input production execution. The revised v2 cost contract retains
all distinct groups, mirrored windows, numerical model,1.5 gates and quality
recipe. It adds one complete fresh-input real-data window per arm outside timing,
charged separately to startup. Counter and process page-fault deltas are reported
outside timed clocks to diagnose residual cold work, not to assert a cause.
All failed measurements remain intact. Full train normalization is recomputed
under the new source binding; selected rows/order/polarity and fitted mean/std
must exactly reproduce the previous prepared artifact before profiling.

This corrected estimand is warmed end-to-end cost for the frozen20-batch/32-query
windows, not realized full-population recipe throughput or a guarantee of cache
behavior on all future groups. Cold fresh-window/startup measurements remain
reported separately. Zero compiler counters would not exclude all CUDA-graph,
driver or host-interference transitions. Full learning records actual elapsed
cost/exposures separately under the unchanged quality recipe.
