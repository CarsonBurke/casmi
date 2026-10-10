# Evaluation contract

Bind every result to query IDs/acquisitions, code/config/checkpoints, candidate/shortlist hashes,
metric keys/exclusions, folds, weights, checkpoint selection, ranker dependencies and compute budget.
Historical settings/calibration are in [ABLATIONS.md](../ABLATIONS.md#validation-protocol).

## Readouts

| Question | Measure |
|---|---|
| Reach truth? | Pool/shortlist key recall, oracle MRR, recall–cost curve |
| Distinguish present truth? | Fixed-pool MRR/top-1, same-formula margins, rescue/loss matrix |
| Improve system? | Full-chain MRR/cost; no inserted truths; failed/unsupported cases count |
| Predict measurements? | Matched-resolution mass support, intensity/spectral similarity, calibration |

Simulation, conditional ranking and deployment MRR can disagree. Report conditional and all-query
results separately; use common-supported subsets only as diagnostics.

## Holdouts

- Split measured supervision by metric-equivalent identity; audit initializers, auxiliary training,
  acquisition mirrors and conflicting labels. Declare development and outer selection explicitly.
- C1 may retain independent reference acquisitions. C2 may retain unlabeled database structure.
  C3 excludes truth/equivalents and unrealistic regeneration routes from the declared universe.
- For transferable-chemistry claims, exclude held-out identities from completion/fragment priors too.
  Test C2 transductive exposure separately. Simulation of C2 answers needs a truth-excluded control.
- Nest all learned dependencies for outer claims: scoring, readout, guided references/pools, generation,
  rankers, calibration. The historical W1 stage-1 → guided-pool residual remains a limitation.

## Shift and uncertainty

Report np/pub/e180 cells, effective sample sizes, mixture/weight sensitivity, spectra-count effects,
distance to training and allowed structures. np matches instrument with limited power; pub increases
power under acquisition shift; e180 stresses synthetic chemistry. Hidden composition is uncertain.

Paired resampling unit: molecule/query, stratified by declared cells. Track selection and ranker-fit
uncertainty separately. Historical stage-2 jitter SD ≈0.003 made single-fit differences <≈0.01 weak
evidence; that is setup-specific. Public LB is a small, repeatedly inspected external sample.

## Controls and decisions

Freeze lists for evidence comparisons; then test expanded pools and the whole chain. Use structure-only
and mass/formula-matched spectrum swaps for shortcut diagnosis. Separate support, intensity,
relationships and acquisition effects. Coupling needs head swaps and marginal rescues; search needs
independent rescoring, key recall and C1/C2 displacement costs.

Before decisive training, freeze mechanism, treatment/control, selection, expected signal, precision,
regression tolerances and adoption/continuation gates. Full justified recipes, one deterministic run per
contrast; resource work through mlq. Results enter the [record schema](history/README.md#record-format).
