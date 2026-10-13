# CASMI: two-day run review and research challenges

Read-only audit initiated 2026-10-12 at 18:23 PDT. Window: October 10 18:23 PDT through the October 12 evening audit. Domain observations have separate capture times; live results can advance afterward. No training, model execution, queue mutations, source changes or submission were performed for this review. Lightweight CPU artifact analysis was used.

## Scope and evidence

The [queue inventory](queue-inventory.md) and [machine-readable snapshot](queue-snapshot.json) cover 119 CASMI queue records updated in the rolling window. They include skipped or cancelled entries and pending work; they are not 119 experiments. Inventory used queue cwd/arguments, recent repository artifacts, run directories including linked TensorBoard directories, experiment logs, protocols and selected attempt logs. It does not prove completeness for unrecorded remote or manual execution.

Seven subagents participated: three domain reviewers examined forward, inverse/acquisition and generation evidence; three independent critics challenged pipeline evaluation, mechanism proposals and generation geometry; a final red team checked the synthesis. Reviewers exchanged objections directly. The orchestrator reconciled evidence and maintained this report. All interpretations below remain conditional on the cited populations and recipes.

Queue states at the 18:26 PDT inventory capture: 56 succeeded, 32 skipped, 16 failed, 12 cancelled, two queued and one running. FCP culls use exit code 3 and appear as queue failures; failed prerequisites and failed instrumentation are not model-quality outcomes. Overlapping command wall time totals approximately acquisition 0.395 h, inverse-fragment 0.165 h, FCP 0.602 h, v13 7.983 h and P2 0.845 h. These times include preparation/compilation/CPU waits and exclude prior-window sessions; they are neither GPU utilization measurements nor complete experiment costs.

The relevant contracts are [validation](../../validation.md), [FCP](../fragment-conditioned-pooling-plan.md), [inverse architecture](../inverse-architecture-critique-plan.md), [v13 generation](../v13-generator-plan.md), [v13 baseline](../v13-baseline-protocol.md), and [RL lens](../rl-lens-plan-2026-10-12.md). Historical leaderboard observations and older loss budgets provide context, not fresh measurements in this window.

## What the recent runs establish

| Family | Observed result | What remains unmeasured |
|---|---|---|
| Forward fragment-conditioned pooling | Selected development macro MRR@25: control 0.243608, query 0.240674; difference −0.002934, diagnostic paired 90% interval [−0.026234, +0.020767] | Required matched stage-2 replacement/addition transfer; outer and deployment gain |
| Inverse fragment alternatives | Correctness, sampled support and first-256-plan capacity audits succeeded; alternatives profile was cancelled | Matched cost feasibility, training quality, downstream complementarity |
| Acquisition-set readout | Corrected scorer context correctness and full cache preparation succeeded; reference preflight failed on missing `oracle_sha256` after a scored chunk | Old/new speedup, migration, extraction completion, readout fitting, ranking quality |
| Mined inverse `v3_mined8x` | Stage-1 headline 0.480955 versus refitted control 0.481254; difference −0.000299, 90% interval [−0.017817,+0.015997] | Stage-2 arm and final comparison were pending at capture |
| v13 teacher training | Held at 33,542/195,007 steps; selected EMA step 12,288, teacher loss 0.561735; later no-relative development teacher loss worsened while train loss fell | Relative-conditioned autoregressive checkpoint trajectory, production convergence |
| v13 no-relative development generation | Completed prefix 83/436 identities: measured reach@128 8/83; clean molecule embedding 30/83 | Complete population, cause of gap, same-budget four-relative contrast |
| v13 measured B1 generation | Fixed 321-shard snapshot: learned reach@512 77/321; 27 truths absent from existing unranked edit products | Full 682-query fixed inverse reranking gate, full-chain arms, measured deployment delta and any leaderboard uplift |

### Forward: policy outcome is not architecture exhaustion

Both FCP arms were culled: control stopped at 4,736/8,910 and selected EMA 3,552; query stopped and selected EMA 2,960. The continuation gate fails on the development comparison. The uncertainty interval is conditional on already inspected identities used for checkpoint selection, without selection correction. NP equal-cell difference is −0.012991; PUB is +0.007122. This is not the prevalence-weighted pipeline headline.

Query's final three EMA ranking observations rise 0.225185 → 0.235039 → 0.240661. Its improvement over the hook anchor was 0.002976, just below the frozen 0.003 material-improvement threshold. At matched step 2,960, query exceeds control by 0.003077; control then improves. The operational cull was protocol-compliant. It does not prove a plateau, nor does the upward tail prove continued improvement would persist. Unequal exposure and selection opportunities preclude a clean architecture-only conclusion.

Query/key gradients are nonzero, and matched-step query EMA likelihood −1.3960 exceeds control −1.4047. This does not prove useful adaptive attention. Prior feasibility measured query/control full-model step ratio 1.18, but separate selected rescoring times cannot identify intrinsic overhead because I/O/cache conditions differ.

The October 11 protocol clarification requires stage-2 transfer even when the standalone gate fails. `development_done` is a handoff, not scientific closure. Evidence: [comparison](../../../data/tmp/fcp/development_comparison/comparison.md), [provenance](../../../data/tmp/fcp/development_comparison/comparison.json), [execution state](../../../data/tmp/fcp/execute_state.json).

### Inverse and acquisition: engineering failures leave scientific questions open

Fresh fragment correctness/support/capacity jobs 12676–12678 succeeded. Cap 256 retains 99.9379% explanations and fully represents 99.9858% pairs in the first 256 training plans; sampled development is fully retained. These measurements do not cover later tails or establish quality. Control profile 12706 succeeded; alternatives 12708 was cancelled at ranking, around 116.997 seconds into the recorded phases. No matched treatment cost or training result exists.

Acquisition context failure 12715 exposed a custom-cache forkserver descriptor defect; corrected 12723 passed. Full cache preparation 12766 completed; recorded total preparation is 133.25 seconds for 9,052,292 rows. Pipeline v8 failed at 12784/attempt 10155: `KeyError: 'oracle_sha256'` in preflight reporting, after one 26.21-second reference chunk. It is an instrumentation error, not a quality rejection. No completed new/old performance comparison, full migration or readout fit was found. Earlier storage concerns are no longer the current blocker: the later journal records substantially more free space.

Frozen population: 262,351 training, 415 development, 1,159 outer groups, 30,848,740 pairs and 23,700,820,428 array bytes. Historical reconstructed ordinary-negative exposure remains a limitation on historical generalization comparisons: available replay is not proof of unavailable original draws or gradients.

Evidence: [fragment run state](../../../data/tmp/inverse_architecture_fast_v1/run_state.json), [capacity](../../../data/tmp/inverse_architecture_fast_v1/capacity_choice.json), [acquisition journal](../../../data/inverse_architecture/acquisition_pipeline_v8.json), [preflight](../../../data/inverse_architecture/acquisition_preflight_a008beb37e12.old.json), queue attempt logs 10155 and 10136.

### Mining: changed decisions without demonstrated aggregate gain

P2 uses current matched rankers and a fixed pool. Stage 1 improves NP C2 by 0.06153, NP C3 by 0.02072 and PUB C3 by 0.01111, while losing NP C1 0.01581, PUB C1 0.01870 and PUB C2 0.00775. Small and importance-weighted cells constrain interpretation. Pool recall is unchanged.

The preregistered stage-1 point prediction, repeat +0.011 or better, was not observed; the confidence interval still includes +0.011. The preregistered falsifier concerns stage 2, which was pending. Attribution of the old mining loss to retrieval contamination is a hypothesis, not established causal explanation. The current result supports neither adopting mining nor concluding that hard negatives are unhelpful generally.

RL-lens desk audits found 3/14 checkpoint-selection divergences and at most 0.0038 sacrificed hard MRR; forward nulls 582/1,366,123 and zero true/shortlisted-truth nulls. Those populations do not support changing selection defaults or repairing null demotion. Popularity association concentrates in C3/deep misses, but generated-truth provenance mechanically contributes to the gap; causal shortcut inference needs interventions.

The independent pipeline critic checked both 37,748,464-row stage-1 tables. The forward union scores original-world top-500 candidates; the ranker intentionally reuses that shortlist in the cleared-truth world. This is a documented legacy approximation, not an isolated union-script bug. Cleared top-500 has 28/control and 38/treatment rows outside the original top-500; 20/control and 26/treatment are absent from both-arm scored union. Original-world-only truth admission affects 5/control and 8/treatment queries, with worst-case weighted headline optimism 0.001942 and 0.002365 respectively. All five control truths rank outside 25 in cleared stage 2, so their actual positive MRR contribution is zero. This does not bound rival/fit effects. Deprioritize it as a dominant explanation; report the shared-world contract and use separate-world scoring for future precise comparisons.

### Generation: a real conditioning mismatch, an incomplete reach result

Development teacher evaluation omits relatives; training usually includes them and production B1 supplies four. Teacher deterioration therefore does not establish deterioration of production decoding. Maximum training remains three corpus-equivalent epochs; held exposure is about 0.516 epochs. A training/development loss divergence alone cannot locate the bottleneck.

The cancelled development diagnostic retained 83 paired identities with known formula, 256 draws, beam 32 and union 128. Joint outcomes: both 6, clean-only 24, measured-only 2, neither 51. Clean-minus-measured reach is +0.2651, paired identity bootstrap 95% interval [0.1566,0.3735], 20,000 replicates. The interval describes the completed prefix, not all 436 identities. Clean embeddings leave 53 failures, so repairing simulated acquisition noise cannot be presumed sufficient.

Stored calibration and training telemetry demonstrate a narrower synthetic condition distribution. On 458 calibration identities' first acquisitions, measured cosine quantiles q10/50/90 are 0.4838/0.7122/0.8002; training 10–15k synthetic quantiles average 0.6391/0.7763/0.9232, including 10% clean conditions. A residual permutation without clean mixing gives 0.6600/0.7804/0.8473. Source residual radial component median is −0.2878; transferred to unrelated molecule embeddings it is −0.0536. Normalized transfer of `f(S)−g(M)` does not preserve its original conditional geometry. This is evidence of support mismatch, not evidence that it explains all generation error. Chemistry, acquisition weighting, anisotropic directions, exposure and representation ambiguity remain alternatives.

Inputs: [calibration arrays](../../../data/tmp/v13/execution_root_v4/conditions/calibration.npz), [development mask](../../../data/tmp/v13/execution_root_v4/conditions/development.npy), [training](../../../src/casmi/denovo/train.py), [condition simulation](../../../src/casmi/denovo/data.py).

Fixed B1 snapshot of 321 committed shards: learned 77, edit products 156, both 50, learned-only 27, edit-only 106, neither 138. NP learned 8/52 versus edits 36/52; PUB learned 69/269 versus edits 120/269. Edit products are an unranked, much larger pool. These are not equal-cost/equal-size comparisons or the final B1 gate. The prefix is heterogeneous and ordered. Missing full-chain results prohibit uplift claims.

Sampling retains 512 by sequence log probability; sample/beam union is again capped at 512 before fixed inverse reranking. The comparator requires the same inverse checkpoint that produced measured generation conditions: separate scoring from generator log probability is not independent learned-representation evidence. A truth discarded there cannot be recovered by the gate. Because the generator pool is already capped at 512, reranking cannot increase its recall@512; edits receive inverse selection from a much larger proposal pool. Equal retained budgets do not imply equal proposal budgets or selection opportunities. Raw support, valid support, deduplicated support, retained support and rankability need separate accounting. Saturated output counts do not establish raw validity or diversity. Training retrieval uses a 65,536-row bank while evaluation searches the full permitted corpus; useful context versus copying versus distribution shift is unresolved.

## Research agenda: ambitious mechanisms with adversarial tests

Priority is judgment about information value, cost and upside, not a measured expected-score ordering. Complete existing obligations before adding more architecture comparisons.

| Proposal | Why it could matter | Strongest objection | Discriminating test and prediction |
|---|---|---|---|
| Finish FCP transfer and mined stage 2 | Net standalone ties can hide complementary rescues | Ranker flexibility and repeatedly inspected data can manufacture apparent gains | Frozen replacement/addition arms; same fold mapping; paired jitter means and rescue/loss IDs; improvement must survive downstream fusion |
| Correct generation conditional geometry | Synthetic embeddings are measurably cleaner than measured ones | Scalar cosine matching may destroy chemically structured directional errors | Compare current transfer, geometry-preserving corruption and actual measured supervision; predict measured low-cosine reach gains with retained clean reconstruction |
| Audit decoder support before increasing model size | Sequence-logp truncation precedes independent scoring | Broader proposals may add only junk and scoring cost | At fixed draw budget record raw identity support → sample512 → merged512 → inverse selection; extend scoring only if meaningful truths are lost in selection |
| Use richer measured spectral conditioning with the pooled embedding as prior | Clean reconstruction and measured-conditioning gap suggest information/transfer limits | Extra tokens can learn acquisition shortcuts and inflate cost | Matched formula/context/data controls, acquisition holdouts and mass/formula-matched spectrum swaps; gain must depend on correct spectral correspondence |
| Separate the spectrum-implied molecular posterior from chemical decoding | Broad allowed-structure training need not require pretending transferred noise is measured supervision | Limited measured data, posterior collapse and information already lost by the encoder | Measured-supervised adapter/posterior plus diverse embedding draws or direct spectral tokens; compare neighborhood/retrieval calibration and exact-key reach on untouched measured identities |
| Train against costly same-formula confusions with inverse frozen | Likelihood learns density fidelity, not necessarily decision margins | Contrastive fine-tuning can exploit candidate provenance and harm calibration | Likelihood-anchored forward discriminator, nested mined lists, swaps and structure-only controls; predict rescues among shared-support intensity confusions |
| Learn candidate-relative explanation evidence | Most competing structures reach common masses; intensity/assignment relations may discriminate | Pairwise heads can become set-dependent and exploit list construction | Same-support pairs, fixed candidate universe, common versus discriminating evidence perturbations; require consistent held-out margins and full-chain rescues |
| Constrain fragmentation as an acquisition-dependent process | Shared transitions could avoid incompatible explanation mixtures and diffuse predictions | A restrictive DAG may exclude rearrangements, parallel pathways or useful marginal mixtures | Fixed support and capacity-matched independent control, flexible pathway mixtures, equal compute; predict gains on matched-support rivals and held-out acquisitions |
| Repair/assemble graphs from spectral contradictions | Current local edits cannot reach every novel connectivity | Optimizing the same scorer can exploit its blind spots | Equal-cost unguided/edit/repair proposals, independent rescoring, new-key recall and C1/C2 displacement; rising optimized scores without correctness is failure |
| Allocate search by calibrated absence and ambiguity | Uniform expensive generation wastes budget on solved or irrecoverable cases | Confidence under current pools may fail under expansion | Outer-calibrated policies versus fixed exploration, runtime tails and high-confidence wrong cases; improve full-chain recall–MRR–cost frontier |

Geometry-preserving noise is a hypothesis, not the final answer. A candidate baseline transports the source tangent component to the target embedding and preserves sampled angular error; conditioning error directions on chemistry/acquisition or learning an empirical conditional corruption may be necessary. Actual measured supervision is the anchor where allowed training pairs exist. No held-out identity supervision or disallowed data is needed.

Independent generation critique strengthened the mismatch observation using 12,000 identity-uniform calibration donors and actual permitted training targets: measured donor cosine q10/50/90 0.4616/0.6925/0.8015 versus raw transplanted-condition cosine 0.6294/0.7633/0.8490. This is an artifact simulation, not new model performance. It also challenged the repair: embedding/residual distributions are anisotropic, so spherical transport can rotate meaningful systematic acquisition/encoder offsets away. Exact cosine matching is insufficient. Compare target-conditional directions, measured supervision and acquisition/chemistry strata; preserve uncertainty about the right corruption model.

A development factorial should first compare measured versus clean conditions crossed with zero versus identical measured-retrieved production relatives, with known formula and common identity/compute budgets. Holding relative identities and scores fixed separates direct condition error from retrieval changes. Clean-retrieved, training-bank and current-synthetic cells are separate extensions. Retaining raw decoded products before selection distinguishes conditioning from search support and log-probability selection. Formula-matched spectrum swaps test actual spectral use. This is a diagnostic design to freeze before execution; none of these missing cells was run during this review. B1/B2 should remain outer evaluation rather than become the recipe-selection surface.

For relational scoring, “exclusive evidence” must include differential intensity and assignment consistency, not just unique masses. The forward model already normalizes its full item distribution, so unobserved item mass can indirectly lower observed likelihood. The missing mechanism is not an absolute absence of negative evidence; explicit detection/censoring and relational constraints are different hypotheses.

Acquisition-set readouts can test interactions recoverable from their frozen states. A tie would not prove that acquisitions lack useful information if the encoder already discarded it. Similarly FCP changes atom readout within existing support; it does not settle latent-process modeling or richer peak support.

## Corrections produced by peer challenge

| Initial tempting interpretation | Challenge | Retained conclusion |
|---|---|---|
| FCP plateaued or adaptive pooling failed | Culling at best score, wide interval, unequal exposure, missing transfer | Tested policy failed the development gate; architecture value unresolved |
| Acquisition architecture failed | Preflight missing metadata after successful chunk | Engineering pipeline stopped before quality evaluation |
| Mining's stage-1 prediction was falsified | Its interval includes predicted gain; registered falsifier is stage 2 | Point prediction missed, aggregate gain unestablished |
| Clean/measured gap proves acquisition noise is the cause | Prefix, absent relatives, representation ambiguity and residual geometry differ | Gap is measured; simulator support mismatch verified; causal contribution unresolved |
| Lower learned recall makes generator useless | 27 partial truths absent from edit products | Incremental reach exists; rankability and cost unresolved |
| Sum versus mean forward score cannot affect the ranker | Ranker keeps raw scores, gaps and formula means | Direct scorer order/percentiles are invariant; learned fused ranking need not be |
| Forward has no penalty for predicted-but-unobserved ions | Item probabilities normalize globally | Such mass can indirectly lower likelihood; explicit censoring remains separate |

## What to do next

1. Obtain final existing B1, fixed inverse reranking gate and paired full-stack results, keeping oracle-formula and formula-driven arms separate. Inspect truth survival at every boundary and C1/C2 displacement. Historical posterior output is exploratory unrecalibrated output after support changes, not observed leaderboard uplift.
Formula-driven results also need formula accuracy measured in the actual pruned universe, reach conditional on correct formula, wrong-formula opportunity loss and candidate displacement. Historical formula accuracy is not a measurement in the new universe.

2. Complete FCP's required matched transfer and the already queued mined stage-2 comparison. Repair scientific coverage issues if independently confirmed before trusting comparison numbers.
3. On development, resolve generation selection loss and conditioning/context mismatch using retained products and matched full-budget diagnostics. Avoid selecting more recipes on B1/B2; they remain outer evidence.
4. Choose a full justified training contrast from that diagnosis: geometry/measured conditioning if support mismatch matters; spectral-token conditioning if pooled information is inadequate; selection/search repair if generated truths are discarded or misranked.
5. Pursue likelihood-anchored discrimination and process-consistent fragment inference as substantive scorer bets, with nested lists and independent support held fixed first. Then test expanded support and deployment cost.

No broad failure story is justified yet. The recent evidence supports specific implementation fixes, diagnostic separation and several testable high-upside hypotheses; it does not establish a general ceiling for generation, adaptive pooling, acquisition reasoning or coupled chemistry models.
