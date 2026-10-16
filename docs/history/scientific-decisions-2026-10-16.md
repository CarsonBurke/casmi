# Scientific decisions after the completed fast comparisons

October16, main24708bf at reconstruction. This records analytical decisions, not compute authority.
Latest user direction permits CPU audits/readiness only. No new model jobs, training, neural CPU
fallback, B1 continuation, hold release or scheduling changes follow from this document.
[Source and CPU-validation receipt](scientific-analysis-2026-10-16.json) binds the measured reports,
new analysis outputs and exact reproducer bytes; large local data are not bundled in Git.

## What changed our decisions

| Complete comparison | Actual result | Decision |
|---|---|---|
| Forward evidence inside a matched ranker | Reserved243: .475262→.480885 RR25, +.005622; NP+.060646/Pub−.012202;3top25rescues/3losses. Two600-round fits, fold4 training, fold1 evaluation, heads exclude1/4. | Below the prospective +.01–.025 and distributed-gain criterion. Preserve conditional NP evidence; no production adoption. |
| Full-fragment scalar versus learned residual | Test64 .371540→.203519 full/.206402 summary; dev64 .421382→.208106/.241100. All3986 distinct candidate rows supported in all arms. | Reject these fitted recipes. Our +.02–.05 scalar-improvement prediction was wrong. Zero initial correction did not preserve rankings after learning. |
| New24 C3 marginal generation | E16/24; E∪U=E∪A=E∪F17/24 with identical truth-hit sets. NP7/12 unchanged; Pub9/12→10/12. | The earlier latent/gate gains did not yield new A-specific benchmark support. Do not expand unchanged generation. |

Sources: `data/tmp/fcp_rank_increment_20261016_v1/rankers/report.json`,
`data/tmp/action_residual_20261016_v1/report.json`, and
`data/tmp/measured_alignment_marginal_first3_20261016/complete.json`.
Independent methodology and implementation/data audits agree with the reported outcomes.
The bounded data audit rehashed275 small files; it did not independently regenerate huge raw arrays
or popularity-derived query weights. None of these comparisons reproduces the archived bag8 W1 run.

## Priority1: explain missing chemistry before buying more proposals

Seven of eight edit-missing truths remain missing: five NP and two Pub. None appears among the
valid raw U/A/F proposals, so reranking retained128 cannot recover them. Correct supplied formula,
vocabulary support and representable length rule out those elementary contract failures. One case
is near the length limit and produces many incomplete outputs; that is a specific failure mode,
not a sufficient explanation for the other six. New CPU context similarities describe the saved
four relatives; they neither establish optimal retrieval nor prove retrieval caused failure.
The original per-query C3 cap/exclusion masks remain binding. Improving context must not mean
relaxing those masks, inserting truth neighbors or using prohibited sources. The inherited decoder
tautomer-spelling cap discrepancies and inverse-initializer exposure remain unresolved confounds.

Competing explanations:

- **Transferable chemistry/context is the bottleneck.** The frozen proposal prior has insufficient
  coverage of the target scaffold, particularly NP chemistry; changing the condition vector cannot
  overcome it. Formula and source/instrument are partly confounded.
- **Conditioning has information that search discards.** Better A geometry improves likelihood or
  ranks the truth higher, but fixed-budget decoding never visits it.
- **Measured alignment optimizes the wrong geometry.** Cosine improvement is insufficient for the
  decoder's local likelihood geometry, especially under selected relatives and acquisition shift.
  A deterministic latent mean can also improve average reconstruction while suppressing rare
  scaffold modes; direct spectral tokens or multimodal proposals are competing future mechanisms,
  not fixes established by this result. Formula-matched spectrum swaps would test whether their
  proposals actually use spectral evidence rather than a formula/source prior.

CPU deliverable now: preserve all24 identities in a source-bound case table, including raw versus
retained truth support, validity/incompletion, acquisition ownership, supplied formula, saved context,
and unresolved confounds. A new truth relative to E is not necessarily new to the full W1 pool.
Do not scan or regenerate the stopped B1 pool to turn this diagnostic into a full-chain claim.

Future proposal, requiring new compute authority: one paired teacher-forced truth-likelihood contrast
on the same24 identities, U/A/F under common versus empty context, with a source-bound clean-target
control only if its exact producer is recoverable. Freeze identical target spelling(s), EOS/length
and score normalization in every arm; one canonical spelling's likelihood is a string-level
diagnostic, not metric-identity likelihood or a justified tautomer marginal. No per-case selected
prompt/temperature. Compare truth likelihood/margin with saved proposal scores under the same
normalization where possible: higher truth likelihood can accompany higher rival likelihoods.
Otherwise interpret it only as a change in target-string probability. This is a decoder diagnostic, not a ranking
or generalization benchmark. The implemented CPU request includes a fixed shared rival panel:
275 per-query target/rival spellings × six arm/context combinations =1,650 sequence scores and
82,548 active token predictions. This supersedes the original144 target-only operation estimate;
actual compile/load/runtime cost remains unmeasured. Its
[readiness receipt](scientific-readiness-2026-10-16.json) grants no execution authority.

My leading bet is a chemistry/context/prior limitation: A's likelihood gains will be less consistent
on the five unresolved NP cases, and context changes will matter more than A−U there. If A gives
the fixed truth spelling a substantially stronger competitive margin/rank against saved proposals
under identical context/normalization without emitting it, prioritize constrained search and chemically
structured proposal/repair. A truth-likelihood increase alone cannot choose that branch.
Otherwise prioritize a transferable measured-spectrum
interface and scaffold-aware prior. Neither branch justifies more identical draws.

The subsequent saved-string audit narrows this proposed inference: U/A/F each reached four truth
identities, but emitted the exact canonical target spelling on zero/one/one queries. Across those
four identities,28 additional observed truth spellings survive first-EOS deduplication. Low
canonical-string likelihood therefore cannot establish missing chemistry. The prepared sibling
spelling-control request specifies those observed strings under every arm/context, excluding them from
wrong-rival margins. Its canonical-versus-observed gaps diagnose spelling sensitivity only; selection
from successful generations prevents extrapolating those gaps to the seven unreached identities.
Neither a sum over this selected panel nor its best spelling estimates full identity probability.
The [continuation receipt](scientific-continuation-2026-10-16.json) binds this unscored packet and
the executable compiled consumer. It schedules144 shared encoder memories and30 length-packed
decoder batches for1,818 sequence comparisons, rather than encoding every string independently.
These are operation counts; CUDA compilation, numerical agreement and wall-clock cost remain unmeasured.

The ambitious construction direction remains spectrum-guided graph repair/assembly: preserve several
formula and fragment-assignment hypotheses, propose connectivity changes beyond fixed edits, and
use an independently trained scorer to test new metric-key support. Compare against unguided edits
at matched *total* preparation/search/scoring cost. New NP truths and C1/C2 displacement are central,
not only higher optimized model scores. This is a proposed mechanism, not an implemented quality gain.

## Priority2: identify why learned corrections destroy an adequate scorer

The residual proof passed exact initial parity and intended gradient-flow checks. All3986 evaluation
score rows preserve baseline support. Baseline reproduction drift and dropped score support do not
explain the losses; these checks do not certify every residual representation or exclude all possible
training-numerics problems. The baseline coefficient fixed at1 does not constrain the *learned*
correction. Train loss falls while heldout rank quality collapses; broad failure in both arms is
upstream of interpreting a small full-versus-summary difference.

Competing explanations are mismatched train/eval rival hardness or domains, an objective that learns
large nuisance offsets/rival margins, and insufficient transferable evidence at this sample size.
Zero-initialization alone was not a solution. No conclusion that attention, fragment relationships
or longer training generally fails follows from this experiment.

CPU deliverables now: offset-invariant residual spread; true-versus-rival margin reversals;
baseline-correct cases overturned; cells and acquisition/candidate-count associations; exact training
negative selection and domain/rival-population comparison. These are diagnostics, not a fitted
temperature/damping sweep or proof of a calibration cause.

The completed saved-score audit finds median centered correction/baseline standard-deviation ratios
1.982 full/1.546 summary, overturning26/27 baseline-correct top1 queries respectively across128.
This concerns candidate-relative changes, not irrelevant query-common score offsets. It confirms
ranking overwrite descriptively; it does not identify why the training objective learned it.

The bounded training-population audit now establishes a descriptive mismatch: median8 training
rivals versus31 evaluation rivals, all same formula, with hard training rivals ordered by source
Tanimoto rather than incumbent FCP difficulty. Cached scalar RR25 is .864162 on1024 training tasks,
versus .421382 dev/.371540 test. Mean log(K)−CE advantage over a uniform candidate distribution is
.852119 train/.384856 dev/.491666 test (CE only for truth-present queries:1024/53/53). Thus the
mechanical candidate-count term alone does not remove the difference. Training and evaluation also
differ in domain, acquisition selection and frozen-encoder exposure. These observations do not
causally isolate any one explanation. FP64 means of saved native LL reproduce all128 published
evaluation ranks/RR/top1; native FP32/window-reduced scores remain authoritative near ties.

Future proposal only: identify whether rival-population/objective mismatch causes the damage,
correct any established mismatch, then
one matched full-versus-summary comparison on frozen incumbent hard-rival neighborhoods with an
identity-disjoint selection population. A baseline-preservation objective needs a principled
prediction constraint or independent ranker interface, not a post-hoc cap chosen on these128 labels.
Do not scale the unchanged24k recipe. Completed training compute was62.34s full/22.96s summary;
the lower summary cost is useful for iteration, not evidence of a winning architecture. Retain both
named variants and the original absolute-head/correspondence controls.

## Priority3: retain conditional forward complement without adopting its tradeoff

Redundancy with inherited inverse/library/analog/prior evidence is one plausible explanation for
the much smaller incremental gain. The two comparisons differ in task and training population;
their difference does not identify a causal decomposition.
The two new rankers trained on300 eligible truth-present queries. Small-cell/high-weight rank flips,
NP-specific complement and limited ranker training data remain competing explanations.

The saved-aggregate CPU audit infers actual NP headline mass.244679. Its gain contribution+.014839
offsets Pub−.009216. Holding within-pool distributions fixed, the treatment crosses zero at NPmass
.167497. This is a sensitivity calculation, not a hidden-test composition estimate or a deployment
rule. NP/C3 has only12 primary queries; Pub/C3 loses.018743 across96. Twenty primary truths are
absent from the full pool;23 absent from top500. All220 shortlisted truths have support from both
forward heads, so support mismatch cannot explain the gain/loss pattern.

CPU/readiness work: retain exact candidate/source/fold contracts and the actual per-query rank
movements. Future reports should persist frozen per-query weights/popularity inputs beside RR
payloads so weighted gain concentration can be audited without rescanning the massive pool.
Do not substitute unweighted leave-one-out calculations for the missing weighted audit.

Future confirmation, if authorized: a single prospective matched comparison with genuinely out-of-fold
readout predictions for **every** ranker training query and an excluded outer population. Reusing the
exclude-(1,4) head on training folds0/2/3 would be invalid. Use a small explicit dependency graph,
not the abandoned45-head grid; preserve all unsupported cases and the default/NP-cleared worlds.
Require distributed paired gains, report Pub/C3 erosion and sensitivity before proposing adoption.
No selected NP gate or expert routing trained on these inspected outcomes.

## Submission and broader evidence

No newly completed variant currently earns a leaderboard submission. W1's recorded .484 remains
the submitted reference, not a fresh observation. New support and safer discrimination are plausible
routes toward .55; their required contributions are unmeasured. Adding selected conditional gains
does not predict it.

Preserve historical NP reweighting (+~.035 same-formula RR) and RL-lens (+.0112 MRR) as leads with
their selection and Pub/C1 regressions. The old missing533179/1371319 density-row finding applies
to its exact historical/current-detail bundle; a later complete FCP export does not retrospectively
certify that selected experiment. Likewise historical v13's33 new truths on409 ordered queries,
all Pub/none59NP, and the new24 diagnostic have different populations and must not be pooled.
DiffMS has eligible-data comparison contracts but no clean trained comparison; prohibited-source
released weights remain unusable. It is a separate proposed baseline, not evidence for or against
the current decoder's quality.
