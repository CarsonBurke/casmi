# CASMI context

`docs/` is maintained context. Frozen protocols, audits and snapshots go in `history/`;
measurements go in a record of their own under [experiments/](experiments/README.md).

| Read for | File |
|---|---|
| V34/V35 results, forecasts and next decisions | [Point forecasts and errors](reports/forecast-scorecard-2026-12-11.md) · [Evidence and optimum](optimum-2026-12-11.md) · [Interactive score targets](reports/frontier-2026-12-11.html) · [Worker map](reports/worker-map-2026-12-11.md) · [Reproduce the scores](reports/current-replay-2026-12-11.md) |
| Where the current system loses score | [Interactive C3 survival](reports/c3-survival-2026-12-11.html) · [Loss map](solution-loss-map-2026-12-11.md) · [Interactive comparisons](reports/loss-atlas-2026-12-11.html) · [Release evidence](release-audit-2026-12-11.md) |
| Problem and ontology | [DESIGN.md](DESIGN.md) |
| Implemented models, interfaces, selected artifacts | [data_model.md](data_model.md) |
| Data registry: every store under data/, its key, builder, consumers; read before deriving anything | [data.md](data.md) |
| Weight mechanisms, overfitting evidence and recursive-generalization limits | [Weight audit 2026-11-07](history/weight-reading-2026-11-07.md) |
| Architecture graphs | [diagrams.md](diagrams.md) |
| Omni inputs: pseudo-types, field names, worked example | [inputs.md](inputs.md) |
| Canonical scientific action plan, evidence register and research bets | [research.md](research.md) |
| Shared action/process architecture | [shared-actions-plan.md](shared-actions-plan.md) |
| MetFrag / GLACIER comparisons | [comparisons.md](comparisons.md) |
| Literature: per-paper notes, cluster pages, synthesis | [papers/README.md](papers/README.md) |
| Evaluation contract | [validation.md](validation.md) |
| Candidate scorer bench and transfer diagnostic | [bench.md](bench.md) |
| Maintainer workflow, artifact lifecycle and current handoff | [maintenance.md](maintenance.md) |
| Experiment lookup and record schema | [history/README.md](history/README.md) |
| Ideas: one file per idea at full strength, its attempts appended below it; read before proposing | [ideas/](ideas/README.md) |
| The one model: design, plan to 100%, milestones | [one.md](one.md) |
| Golden path toward 1.0: the posterior's four parts, what's short, the order that unblocks the ceiling (red-teamed) | [golden-path.md](golden-path.md) |
| Lead role: current directives, agents, decisions, next steps | [lead.md](lead.md) |
| Toy models: testing one mechanism to domain-100%, then widening | [toys.md](toys.md) |
| Macro design: where hidden weight is lost, the absent-share fork, judge targets and writer yardstick | [macro-2026-11-20.md](macro-2026-11-20.md) |
| Macro bets after the reader failures: discriminative c2, inserts with its q, far-truth writing gate | [macro-bets-2026-11-20.md](macro-bets-2026-11-20.md) |

Write for an agent resuming without context: definitions, decisions, mechanisms, unresolved questions,
links to code/results. State uncertainty where it affects a decision; avoid repeated disclaimers.
Facts need source/artifact scope. Hypotheses need predictions and distinguishing tests. A failed recipe
constrains that recipe; carry its population and controls with any broader inference.
Update beliefs here; append dated corrections to history. Preserve original observations and gates.
[AGENTS.md](../AGENTS.md) defines data restrictions.
