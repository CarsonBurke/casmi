# Toy models: testing mechanisms to domain-100%

Adopted 2026-11-19 (user directive: "Toy models which fully test how well some ideas work which we then
incorporate ... towards domain-100% accuracy, which we can leverage for total 100% accuracy").

## Why
Full-pipeline ablations measure how much a fused feature moves a ranker on a proxy. The np-ex proxy is popularity-biased
and contaminated for c2, and LB transfer differs by class mix. That kind of delta cannot say whether a mechanism *can* solve
the problem, and a small delta does not tell a weak mechanism from a strong mechanism that is starved, mis-trained or diluted.
A toy fixes the slice and the conditions, then trains the mechanism fully. It asks three things:
- Does the mechanism reach the slice's observability ceiling?
- If not, where does it break, and which missing ingredient explains the break?
- How does it degrade as the slice widens?

## Definition
A toy states:
1. **Domain D.** A set of truths that share a property, e.g. an NPClassifier class, a scaffold family, or synthetic world W(k).
2. **Task.**
   - L1: rank the truth among every same-formula structure of a stated rival set.
   - L2: write a truth that no listed set contains.
3. **Ceiling.** The fraction of D whose truth is spectrally distinguishable from its rivals at replicate noise (L0). A
   mechanism at the ceiling is done in D; the residue is observability, not modelling.
4. **Mechanism and baseline.** The mechanism is the design under test. The baseline is the current component (c2, F, W1)
   evaluated standalone on the same slice.
5. **Pass line and prediction,** written before the run, with the compute estimate and its analytic minimum (AGENTS.md).
6. **Widening axis.** class → superclass → pathway → all NPs → hidden-like acquisition. The break points name the next
   missing mechanism.

## Rules
- Splits hold out series (scaffold or near-neighbour, as in the novel_z protocol), never random spectra. Report
  popularity-matched results too: hidden truths are far less popular than np-ex's.
- "Fully test" means training to convergence, with a data-scaling curve (1/8, 1/4, 1/2, 1×). A curve that is still
  rising says data; a flat curve below the ceiling says mechanism.
- Small and fast: minutes per run, read stores (`docs/data.md`) and never re-derive, GPU in slices under 15 min.
- Each toy gets an ABLATIONS.md entry: protocol, prediction, result, and the break analysis.
- **Incorporation.** A mechanism that reaches near the ceiling in-domain and widens without collapse becomes a part
  of the one model (`docs/one.md`), not a fused feature. A mechanism that fails at the ceiling in its best domain is
  closed for that role.

## Domain labels (scratch, 2026-11-19)
`data/tmp/toys_20261119/npclass_ik14.parquet`: 479,944 IK14 → NPClassifier pathway/superclass/class (LOTUS first,
then COCONUT). It labels 19,458 of 274,194 corpus structures. The largest classes by corpus structures and spectra
are simple coumarins 828 / 16.0k, flavones 434 / 24.5k, flavonols 404 / 26.6k, oleanane triterpenoids 401 / 16.7k,
isoflavones 200 / 13.4k and iridoids 164 / 9.9k. Promote it to a registered store if a toy depends on it.

## Toys (2026-11-19)
| id | question | owner |
|---|---|---|
| T-A | Observability map: per class, the replicate-noise ceiling for telling a truth from its same-formula rivals, and the hidden-like weight in unobservable classes | agent toy-observe |
| T-B | Discrimination to the ceiling in one rich class (flavonoids): which scorer design reaches it, where c2/F stop | agent toy-discriminate |
| T-C | Synthetic world: does the one-model architecture learn a known fragmentation process to 100%, at what sample count, and under which inductive bias | agent toy-synth |
| T-D | In-domain writing: does a class grammar's complete enumeration turn never-listed into listed, and can a scorer rank that larger set | agent toy-grammar |
| T-X | Astra 6.2's own toys | cagents astra-toys |

Results and status: ABLATIONS.md entries named `toy-*`.
