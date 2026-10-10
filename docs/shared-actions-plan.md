# Shared chemical actions

Preferred R1–R3 implementation direction; proposed, untrained. Maintain this design as evidence changes.
Dated execution protocols belong in history. [Research bets](research.md), [evaluation](validation.md).

## Mechanism

Learn chemical states/actions usable by forward prediction, inverse explanations and structural repair.
Central test: **localized counterfactual feedback**—predict which legal graph change improves
truth–rival evidence, execute it, and verify the realized change and structural correctness.

Existing joint/One models already share encoders, fragment states and split heads. The new object is
an atom-mapped transition/construction representation with uncertainty and a feedback policy.
[Constraints from earlier runs](history/README.md#selected-evidence-relevant-to-model-design): inverse
transfer alone did not preserve full-chain gains; standalone forward evidence remains a strong control.

## States and actions

```text
MoleculeState: graph, formula hypothesis, unresolved attachments, atom correspondence
IonState: updated graph, parent atom mapping, charge/carrier, H ledger, neutral products,
          supported radical/valence state, acquisition context, chemical-state identity
Action: family, affected atoms/bonds, parameters, preconditions, successors, conservation ledger
Explanation: alternative states/paths/peak assignments, posterior weights, unassigned evidence,
             detection uncertainty, omitted-support mass
Repair: uncertain region, alternative construction actions, predicted and realized evidence change
```

Construction is not fragmentation run backward: ions underdetermine parents. Chemical-state identity
includes connectivity/ion chemistry; correspondence/provenance is separate. Merge equivalent states
only when future dynamics are sufficient; retain path probabilities. Isomerization can require a state
network or trajectory index rather than a forced DAG.

| Action | Forward / inverse use |
|---|---|
| Ionization/adduct placement | Root-ion distribution / infer compatible roots across acquisitions |
| Cleavage, coupled ring opening | Daughter ions + neutral products / competing atom-resolved paths |
| Proton/charge redistribution | Legal charge/H changes / resolve assignment ambiguity |
| Audited rearrangement | New chemically defined support / candidate-specific extra explanations |
| Mapped replacement/rewiring | Evaluate altered structures / repair attachment, rings, skeleton |
| Assembly/completion | Evaluate compatible graphs / connect fragments under residual formula |
| Expand/rescore/stop | Allocate process integration / allocate retrieval and construction |

First support: ledger-valid ionization, cleavage and mapped construction primitives. Audit each
rearrangement separately. P0 binds elements, size, adducts/carriers, charges, radicals/valence, H
accounting and acquisition regimes. Legacy 128-atom neutral features cannot represent arbitrary
transformed ions. P1 requires round-trip state serialization, conservation and permutation/symmetry
checks for every supported action; unsupported cases stay in the evaluation denominator.

## Architecture

| Branch | Computation |
|---|---|
| Shared core | Atom/bond + ion-state/action encoders, deterministic transition engine, learned successor/consequence representation |
| Forward | Candidate/acquisition → root ions, transitions, emissions, measurement model |
| Explanation | Query-set encoding → candidate-conditioned paths, assignments and nuisance proposal |
| Structure proposal | Broad retrieval + spectrum/explanation-conditioned completion and mapped graph changes |
| Decision | Generative evidence, approximation diagnostics, private ranking residual and explicit priors |

Start with private task adapters. Cache molecule chemistry and candidate-independent query encoding;
re-encode changed ion connectivity. Learn decision residuals against outer-safe reference predictions.
Sharing gradients can still damage specialized evidence despite separate heads; measure realized
updates and head swaps. Keep an independent strong scorer through development.

## First process and evidence integration

P2 is a **transition-constrained marginal model**:

1. Acyclic cleavage lattice; normalized root, outgoing transition and stop/emission probabilities.
2. Topological probability flow; merge incoming paths only into sufficient states.
3. Unexpanded frontier mass goes to a declared unresolved/noise component.
4. Emission marginals feed the existing weighted peak-density surrogate.
5. Exact per-ion/peak and conditional path responsibilities supervise explanation inference.

This yields exact marginals on the declared lattice, not a joint posterior over a whole spectrum set.
P2b adds explicit spectrum-level pathway mixtures/compatibility at fixed support. Coupled/history-dependent
emissions need augmented states or approximate inference; duplicate acquisitions need covariance controls.
A detection/intensity model is required before missing-ion probabilities justify repair.

Eventual evidence target:

```text
p(S | M,A) = sum_Z integral_U p(S,Z,U | M,A)
q(Z,U | S,M,A) proposes samples
importance estimate = mean_q [p(S,Z,U | M,A) / q(Z,U | S,M,A)]
```

q is inference, not independent evidence. Decoder conditioning on observed peaks requires a valid
marginalization or a discriminative score label. Normalize truncated support comparably; beam scores
alone omit path/truncation mass. Sum equivalent-path probability before predicting intensity.
Audit approximation against exactly enumerable lattices: coverage, ESS, ranking vs integration budget,
candidate-dependent bias. Finite log-importance estimates are biased; variational-bound tightness can
alter rival ordering. Retain independent scoring when approximation dominates.

## Learning

- Allowed structures: mapped completion/reattachment/rewiring, ambiguous valid completions, action
  representations. Atom order is a representation choice; valence/conservation/permutation are checks.
- Measured spectra: forward process and inverse responsibilities; cut enumeration gives possible
  explanations, not physical labels. Compare weak initialization with latent refinement.
- Identification: identity-safe refreshed same-formula, mixed-formula and search-produced rivals;
  maintain retrieval recall while transferring expensive evidence into proposal embeddings.
- Construction: mapped corruption recovery → measured-query repair episodes → feedback search.
  Residual evidence is a feature, not a correctness reward. RL is conditional on a demonstrated
  delayed-decision bottleneck; compression follows demonstrated utility.

Track progress/updates by task and shared module. Diagnose head/core interference before changing
loss weights or optimization. Useful complementarity is additional correct decisions after fusion.

## Alternatives

| Branch | Why choose it | Failure / pivot evidence |
|---|---|---|
| A: shared state/action process, preferred | Ground all roles in chemical consequences | Underidentified paths or costly/biased inference |
| B: parallel atom-grounded fragment slots | Avoid sequential expansion | Formula-only slots or unsupported explanations |
| C: uncoupled action models with explanation exchange, required control | Preserve specialization at same legal support | More compute/ensemble capacity explains apparent gain |
| D: completion/diffusion with forward repair | Larger connectivity moves | Scorer exploitation, loss of known truths |

Build A against C; pivot to B for expansion cost, D for construction coverage. State which of exposure,
capacity and inference cost is matched; all three need not match in one comparison.

## Execution sequence

| Stage | Deliverable / question |
|---|---|
| P0 | Identity/provenance, pool/shortlist/score manifests, capability matrix, formula inference, controls, full cost/selection/outer protocol |
| P1 | actions state/transition/enumeration/cache; representability, conservation, symmetry and cost |
| P2 | Full M0/M1/M2 training; fixed-pool discrimination, fusion rescues and head swaps |
| P2b | Joint-process extension + matched marginal continuation; relational/acquisition interventions |
| P3 | Mapped assembly/repair/search, completion training, F1/F0 feedback policies, independent proposal scoring |
| P4 | Nested full chain, candidate expansion, cost frontier, offline-device rehearsal |
| P5 | Selected reproducible checkpoint/config/overlay |

Proposed modules: actions/, process/, explicit construction/search. Worktree: .worktrees/shared-actions/.
Port useful QueryContext, One split heads, Seven episodes intentionally. Audit reused collators and
normalization; verify every constructed graph's actual mass/formula/key. Cache schema, chemistry,
acquisition and exclusion hashes. Packed sparse GPU batches, compiled buckets/CUDA graphs, supported
bf16/f8 and stable evidence reductions; batch expansions across candidates. CPU handles chemistry/cache
preparation. Record truncation and scoring failures.

## Decisive contrasts

- Same support: interacting fragments vs action marginals vs explicit joint process. Expand support separately.
- A vs C: identical legal actions/supervision/negative refresh; declared capacity/cost differences.
- Relationships: path/assignment/acquisition interventions preserving marginal difficulty.
- Feedback: full-trained F1 correct correspondence vs F0 broken correspondence, matched legality,
  support, action counts, supervision and total cost. Evaluation-only shuffling is an OOD diagnostic.
- Search: equal-budget no-feedback/feedback, independent final score, key recall, C1/C2 displacement.

Report paired query uncertainty, cells/ESS/weight sensitivity, same/mixed-formula margins, rescue/loss
matrix, recall/oracle/actual MRR, distances, failures and runtime tails. Nest generation and all learned
upstream dependencies for the outer claim. Mechanism validity and predictive usefulness are separate.

## Runs and budget

| Run | Role |
|---|---|
| R0 | Eligible strong separate reference + fusion |
| M0 | Capacity-aware interacting fragments, no actions |
| M1 | Preferred shared actions, transition-constrained marginals |
| M2 | Uncoupled action control C |
| J1 | Conditional joint extension; matched marginal continuation also trained |
| F1 / F0 | Full feedback-policy training with correct / broken correspondence |

P0 prices full exposure, setup/compile, pretraining, scoring/search, CPU work, outer-fold refits and
rehearsal. Frozen artifacts substitute only when eligible for the stated comparison. Mechanism
confirmation needs its controls refitted, not just the selected treatment. No short neural runs or
multiple seeds. Local GPU work through mlq under the live queue contract.

Provisional envelope: 24 GPUh (20% reference/controls, 40% preferred training, 25% evaluation, 15%
selected diagnostic branch). Reprice or split milestones if the decisive matrix + nesting exceeds it.
J1, F0/F1, marginal continuation and B/D pivots have real additional training costs.
Proposed P0-ratified targets: +0.02 full-chain MRR, +0.05 hard-isomer conditional MRR, +5 pp C3 new-key
recall beyond fixed edits at equal search cost. These are goals; paired detectable precision sets gates.
Deployment needs positive outer gain, declared regression tolerances and offline feasibility;
isolated mechanism evidence can justify research continuation.

## Branch decisions

New rescues + maintained recall → construction. Density-only gain → observation/assignment diagnosis
or private decision representation. Specialized evidence loss → C. Recall gain/MRR loss → independent
scoring and rival/pool training. Scores rise/correctness flat → stop exploitable search policy.
Relational controls tie → retain useful support/completion, revise the joint-process bet.

## Prior art

[ICEBERG](https://doi.org/10.1021/acs.analchem.3c04654): autoregressive fragments + intensity.
[GLACIER](https://arxiv.org/abs/2606.29161v2): parallel fragment detection.
[FRIGID](https://proceedings.mlr.press/v306/bohde26a.html): forward-disagreement remasking/denoising.
Our specific bet is shared action learning + uncertain explanation inference + localized feedback;
these precedents require mechanism controls, not a novelty claim from naming the components.
External data/initializers follow [AGENTS.md](../AGENTS.md).
