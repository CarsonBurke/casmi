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

Reciprocal rank of a tied truth: the canonical definition is its expectation over tie orders
(`casmi.metric.expected_rr`, what a submission scores; the posterior judge and LB calibration have always
used it). Midrank RR (`casmi.eval.report`, `ties="midrank"`, still the default) understates it (two-way
top tie .667 vs .75); offline headlines recorded through 2026-10-24 and frozen gates (W2 `gate.py`) use it
and keep it. Name the definition next to every new number; `casmi.rank` prints both.

Unscored candidates (2026-11-20). An unscored negative ranks below every finite truth score, never tied with it; a
truth with no scored row is a miss, with its rate reported. Ad hoc better/tied counts got this wrong twice (toy-observe:
c2 .669 vs .707; toy-discriminate: c2 np .610 vs .644). Compute per-query RR from scores with
`casmi.metric.grouped_rr`, not new counting code. `casmi.eval.report.tie_counts` and `studies/query_rr.per_query`
treat unscored negatives correctly, but they tie an unscored truth with unscored negatives instead of scoring a miss.

One rival per metric key (2026-11-20). The issued list holds one row per metric key (`casmi.chem.metric_key`:
stereo-free, tautomer-canonical InChIKey-14; `casmi.metric.dedupe_by_key`), but a candidate table holds one row per
standard InChIKey-14, so tautomeric drawings of one rival used to take a slot each. Readouts now count a rival once, at
its best-scored drawing, and a row of the truth's key is the truth (`casmi.metric.key_counts`, which `grouped_rr`
(`keys=`), `casmi.eval.report.tie_counts` (and so `true_ranks`, `reciprocal_ranks`, `report`, `headlines`,
`bootstrap`, `rank.main`, `e2s.evaluate`) and `studies/query_rr.per_query` all call). This is not
`eval.pool.dedupe_tautomers`, a pool operation. `tie_counts` reads keys from an `mkey` column, or from `smiles` through
the key cache, and refuses a table with neither. Keys are needed only for rows at or above their query's truth, so the
cost follows those rows (about 66k under W1), not the pool. `rank.stage2_shortlist` resolves `mkey` once
(`rank.with_pool_keys`) for the shortlist, the truths and the rows at or above their truth by the prior; other rows
count as rivals of their own. That is exact for the lifted stage-2 scores (a truth off the shortlist ranks below all of
it, and a shortlist shorter than MAX_RANK is the whole query) and for the prior. Tables with neither column now raise:
ranked tables from `write_ranked` carry no SMILES, so `studies/validation`, `mix_sweep`, `combiner`, `prior_probe`,
`repair_reach`, `loss_budget` and several `scripts/` readers need a key column added before they run again. Pools label
`is_true` by metric key (`eval.candidates.label_truth`), so the truth-key propagation changes nothing there. On a table
with stale flags, an unflagged drawing of the truth becomes the truth, and `rank.as_non_np` has not cleared its NP
annotations. Measured shift on W1 (served stage 2 over `eval_v2g`, the `e2s.evaluate` view; 34 of 2,235 queries
with a truth change, none down): headline (expected ties) .5415 -> .5426 at obscurity 1, .5855 -> .5863 at .5,
.6294 -> .6299 at 0. Per cell, unweighted: pub C2 .7250 -> .7256 (n 779), pub C3 .3176 -> .3186 (n 585), pub C1
.7598 -> .7605 (n 136), np C3 .4491 -> .4496 (n 97); np C1, np C2, e180 C2 and e180 C3 move by less than .0002. On
the C2 judge panel (c2-rank serving table), whole-list W1 RR moves by at most about .001 per cell (28 queries).
Headlines recorded before this date count duplicates. Compare an old headline with a new one only after rerunning it.

## Holdouts

- Split measured supervision by metric-equivalent identity; audit initializers, auxiliary training,
  acquisition mirrors and conflicting labels. Declare development and outer selection explicitly.
- Pretraining, forward and inverse checkpoints carry a split binding (`casmi.holdout`: split-file hashes,
  held-out and query metric keys, negative exclusions, the development queries that picked the weights);
  `init_tower` refuses an initialiser kept from other data or picked on development queries other than the
  run's (the FCP manifest's development queries are eval queries). Negatives and selection compare by
  equality: an initialiser under a stricter exclusion manifest is refused too. Inverse `evaluate` and
  `casmi.studies.fwd_isomer` check the same, except selection; forward and inverse resume require the run's
  binding. Checkpoints before 2026-10-24 record only their split path (and ranking manifest, read as it is
  now), which is all that is checked. The candidate scorers
  (`casmi.{forward,inverse}.score`) do not check: fold pipelines score whole pools with models that trained
  on some queries and drop those downstream (`data/tmp/npfold/pipeline.sh`), so the consumer owns that subset.
- Generator (v13) checkpoint selection uses no relatives and one acquisition per identity, unlike
  training and production generation (`casmi.denovo.train`); a relative-aware gain can go unselected.
- C1 may retain independent reference acquisitions. C2 may retain unlabeled database structure.
- Acquisition copies (ABLATIONS `mirror-audit`): libraries re-deposit each other's records (13% of library rows have
  a copy; `data/library/mirrors`). Withhold a query's records by copy group (`Mirrors.copies`) plus processed copies,
  not by a similarity threshold on the feature the ranker reads: the served `c1_mirrors` (entropy >= .95) truncates
  the truth's library similarity, and W1 learned to demote truths above .93. A C1 query needs an independent
  reference, not a copy, in a second library. Exclusions by mol_id miss copies filed under another label.
  C3 excludes truth/equivalents and unrealistic regeneration routes from the declared universe.
- For transferable-chemistry claims, exclude held-out identities from completion/fragment priors too.
  Test C2 transductive exposure separately. Simulation of C2 answers needs a truth-excluded control.
- Temporal M4 (188 dated post-2017 NP spectrum targets) is not held out from c2 (Astra 2026-11-20,
  `data/tmp/toys_20261119/astra/challenge_mix/panel.json`). 129 have exact measured-training membership in the c2
  pack, 15 are recorded untrained, and 44 have no exact-key row. Use the 59 exact-unexposed targets only as a
  feasibility screen, and apply relative, simulator and auxiliary-head exclusions before claiming transfer from M4.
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
