# Historical evidence and protocols

Frozen records and protocols. [Current ontology](../DESIGN.md), [research](../research.md).

## Sources

| Source | Contents | How to use it |
|---|---|---|
| [Experiment records](../experiments/README.md) | Run results, diagnostics, dated decisions, calibration and amendments, one file per experiment (ABLATIONS.md's entries moved there verbatim on 2026-11-21) | Primary repository experiment record; inspect the full record and artifacts |
| [Weight audit 2026-11-07](weight-reading-2026-11-07.md) | Direct tensor/tree reading, saved training curves, red-team corrections and reproduction | Static mechanisms and scoped overfitting evidence; no causal or new ranking result |
| [v7 plan](v7-plan.md) | Dated critic/retrieval protocol | Historical execution intent and gates, not the current optimum |
| [v9 plan](v9-plan.md) | Dated critic/list-realism protocol | Keep recipe and evaluation scopes with its results |
| [v10 plan](v10-plan.md) | Dated research/probe plan | Predictions and conditional gates as stated at the time |
| [v12 plan](v12-plan.md) | Dated audit/model protocol; may contain pending jobs | Protocol status is determined by recorded artifacts/results, not future tense |
| [v13 generator plan](v13-generator-plan.md) | Embedding/formula/relative-conditioned generation and frozen novelty benchmarks | Corrected 2,802-row time split; implementation does not establish quality |
| [v13 organization](v13-organization.md) | Archived worktree sources and root migration | Preserve unique historical changes and run dependencies during cleanup |
| [Fragment-conditioned pooling plan](fragment-conditioned-pooling-plan.md) | Proposed adaptive forward readout; implementation and evaluation handoff | Plan as written; executed later (quick FCP13804, ranker increment; ABLATIONS October 16 and October24 (b)). Read as protocol, not outcome |
| [Inverse architecture critique plan](inverse-architecture-critique-plan.md) | Fragment alternatives, acquisition-set reasoning, atom weighting and input compression | Proposed contrasts and gates; executed from October 10 (ABLATIONS "Inverse architecture critique execution"; packed fragment alternatives stopped, +.0038 selected-dev). Read as protocol, not outcome |
| [Earlier design](design-before-2026-10-09.md) | Preserved design and test-distribution assumptions | Historical claims; several implementation statuses and estimates are superseded |
| [Earlier diagrams](diagrams-before-2026-10-09.md) | Preserved architecture diagrams | Historical depiction, not a current interface specification |
| [External-source audit](external_data_sources.md) | Dated source/license investigation | Its verdicts do not override project data restrictions |
| [Task ledger 2026-10-14](task-ledger-2026-10-14.md) | Cross-session reconciliation: owners, jobs, completion evidence, pending GPU decisions | Snapshot; verify live queue/owner state before acting |
| [Measured-alignment protocol 2026-10-14](measured-alignment-protocol-2026-10-14.md) | 13036 supervision audit; proposed adapter contrast, controls, gates, GPU price | Proposed, not frozen; awaiting user/GPU decision |
| [Main consolidation](consolidation-2026-10-16.md) | PR ancestry, CPU validation, source registry and worktree retirement | Repository integration only; no scientific adoption |
| [Alignment CPU readiness](measured-alignment-cpu-readiness-2026-10-15.json) | Source assembly, recipe, U inputs, census and CPU review receipt | Wiring only; paired exports and production CUDA evidence remain absent |
| [Alignment production sources](measured-alignment-production-sources-2026-10-15.json) | Exact common-relative array/corpus/bank roles and decoder config | Large declarations require runtime verification; not a correctness certificate |
| [Frame rethink 2026-11-20](rethink-2026-11-20.md) | Independent rethink (agent `rethink`): what a spectrum determines, the hidden loss by term, label/dedupe/depositor audits, rank-shape identity, T1 2×2 assignment readout, the two-way red team with Astra's editor programme | Measured parts are in ABLATIONS `rethink-frame`; sections 8-10 override 0-7; the funding order is a proposal |
| [Competition metric notebook](casmi-mean-reciprocal-rank.ipynb) | Preserved reference implementation | Historical source snapshot; verify current metric parity separately |

`reports/` and `research_notes/` also contain prior proposal research; do not treat proposals
as measured outcomes. The weight audit's dark HTML and numerical evidence are under
`reports/`, with its observations recorded in ABLATIONS.

## Selected evidence relevant to model design

Reported measurements, not recomputed here. Read linked entries for exact protocols and artifacts.

| Record | Comparison and population | Observation | Limitation / dated action |
|---|---|---|---|
| [Shared multitask, 2026-10-04](../experiments/2026-10-03_legacy_plan-one-shared-inverse-forward-model.md) | `joint_mt` vs same-init control, inverse validation | Best MRR 0.7830 vs 0.7762 | Selected validation checkpoints; not a pipeline comparison |
| Same record | `joint_mt` pipeline vs `v3frag_s2`, historical headline | 0.4937 vs 0.5164; paired difference −0.023, 90% interval [−0.039, −0.008] | This recipe did not pass adoption; does not exclude other sharing/inference schemes |
| [Head swap, 2026-10-05](../experiments/2026-10-03_legacy_plan-one-shared-inverse-forward-model.md) | Fixed noclip inverse and shortlist | Own forward 0.4910; rank_comb forward 0.4961; standalone fwd-v2 0.5099 | fwd-v2 minus own +0.019 [0.007, 0.033]; old ranker/evaluation setup |
| [Critic v9_d, 2026-10-08](../experiments/2026-10-08_legacy_v9-d-realism-v4-through-the-critic.md) | Common production-scored development lists, v9_d minus v7 | Standalone +0.045 (SE 0.022); fused +0.0067 (SE 0.0084) | Standalone change did not establish added value after fusion; no stage-2 adoption |
| [W3 diagnostics, 2026-10-08](../experiments/2026-10-08_legacy_v10-plan-red-team-and-the-first-two-submissions-pre.md) | Tested reach/cut penalties/reference similarities/forward aggregations | Weak discrimination in the tested views | Scope correction explicitly leaves richer spectral/joint-process information unresolved |
| [W8 reachability, 2026-10-08](../experiments/2026-10-08_legacy_v10-plan-red-team-and-the-first-two-submissions-pre.md) | Existing edits and measured seed reachability on guided C3 queries | Beyond-one-edit learned generation was not built | Reachability of these operators is not a bound on new generation mechanisms |
| [W0/W1 scores, 2026-10-09](../experiments/2026-10-09_legacy_v10-w0-leaderboard-probe-outcome.md) | Novel-first probe / guided pipeline, public leaderboard | 0.074 / 0.484 | Different systems and a small public sample; probe does not evaluate an unbuilt generator |
| [Forward F1a, 2026-10-09](../experiments/2026-10-09_legacy_v12-forward-variants-bias-report-follow-ups-simulated.md) | Dropout-0.1 forward recipe on W1 guided shortlist | Better validation density, worse reported ranking metrics | Rejected as tested; neither dropout nor likelihood modeling is universally excluded |



## Record format

Append factual records; missing fields stay unknown.

```text
ID / date / status: proposed | running | completed | stopped | invalidated
Question / hypothesis: mechanism and scope; alternatives
Prediction recorded before execution: direction, metric, population; no invented historical prediction
Treatment / control: exact recipes, initializers, steps, compute budgets
Data / code / artifacts: identities, provenance, holdouts, manifests, checkout, configs, outputs
Evaluation / selection: candidates, weights, metric, folds, checkpoint rule, fitted dependencies
Observation: measurements, paired uncertainty, failure counts, cost; include all decisive readouts
Interpretation: explicitly inferred; state which explanations remain unresolved
Decision at date: adopted | not adopted | inconclusive | invalid; continuation criterion if any
Amendments / corrections: date, affected claims/results, reason; preserve original evidence
```

Preserve invalid/interrupted attempts for provenance, separately from completed quality evidence.
