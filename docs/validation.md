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
  training and production generation (`casmi.denovo.train`, retired November 21); a relative-aware gain
  can go unselected.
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

## Writer A/Bs (`casmi.aligned.wtrain`, 2026-11-18)

"Does X make a better writer" is answered by one of two designs, never by continuing a converged checkpoint
(a continuation of c5/last.pt at a higher rate on batches the weights had fitted starts ~2 nats down and spends
its updates climbing back; ABLATIONS.md 2026-11-18, "Writer A/Bs by anneal ablation").

- Data or objective changes: anneal ablations. A from-scratch trunk under a warmup-stable-decay schedule keeps
  its whole state every 3,000 steps of the constant phase (`runs/aligned/trunk/step<N>.pt`; never annealed). An
  arm is a branch: that state continued for 3,000 steps decaying to 0 (1 - sqrt), the treatment present during
  the decay. The control is the same branch without it. Both arms continue the trunk's batch stream from its
  position under one seed, so they see the same batches wherever the treatment does not change them (batch n is
  a function of the seed and n; queries, synthesised rows and formula-only rows are separate draws).
- Architecture changes: paired from-scratch runs (the trunk's recipe with the change, same seed), branched at the
  same step and read the same way.

Commands (each through `scripts/omni/snap_submit.py NAME 15m --memory-max SIZE --vram GIB --max-parallel-runs 1 --
...`; the trunk is `scripts/aligned/trunk.sh runs/aligned/trunk`, one slice a job):

    bash scripts/aligned/branch.sh runs/aligned/ab/NAME-ctl runs/aligned/trunk/step<N>.pt
    bash scripts/aligned/branch.sh runs/aligned/ab/NAME runs/aligned/trunk/step<N>.pt '{"np_share": 0.5}'  # the treatment
    python -m casmi.aligned.paired runs/aligned/ab/NAME runs/aligned/ab/NAME-ctl [--bootstrap 2000]

`branch.sh` runs `wtrain` with `{"branch": STATE, "steps": N + 3000, "decay": 3000, "min_lr_frac": 0, "ema_steps":
300, "eval_every": 3000}` plus the overrides; the rest of the recipe is the trunk's. A branch is one 7.5-12.5
minute job (3,000 updates at ~7.8/s plus start, compile and two reads); if it pauses before the end, the same
command resumes it (queue a resume with `--after-terminal`). `paired` reads both runs' reads/<step>.npz (written at every development read) and prints A - B per part
(e180, other, sel) for the ranking reads (own/pmi/prior RR@25 and top-1) and the likelihood reads (nll,
nll_formula, evidence) with the paired SE over queries, z and the minimum detectable effect (2.8 SE).
`wtrain --read CKPT ... --out DIR` writes the same per-query reads for existing checkpoints.

Reading an A/B (measured 2026-11-18; branches at 12,000, n = 300 e180 + 582 other):

- The read is deterministic (one checkpoint read twice: every per-query value bitwise equal). Training is not:
  two identical control branches start equal and end apart.
- The paired SE already holds the training noise that varies per query; a shift shared by every query would not
  be in it. One identical pair (sel +.0009, SE .0038) and one seed pair (-.008, SE .0076) showed none at about
  1 SE; that is the resolution of one pair each.
- Shared stream: arms on the same seed disagree half as much per query as arms on different seeds (sel SE .0038
  against .0076; other .0052 against .0099). Keep the seed fixed across arms; a treatment that changes the query
  rows themselves loses that and should be read against the seed-pair SE.
- Minimum detectable effect (2.8 SE) for one pair: sel ~.011, other ~.015, e180 ~.016 on a shared stream; sel ~.021,
  other ~.028 across seeds or checkpoints of different runs (c5 against c2: sel .0165, other .025). Those are a
  near-null treatment's; a treatment that moves many queries widens its own SE (np_share 0 against control: sel SE
  .0074), so `paired` prints the SE of each comparison.
- Validity, checked once on np_share .85 against 0: on other, anneal arm -.050 (SE .011) against a from-scratch
  pair -.069 (SE .014), the same sign and .72 of the size. On e180 the from-scratch pair found +.036 (SE .014) and the
  anneal arm nothing (-.001): an effect that accrues over all of training (what the np rows take from e180-like
  chemistry) does not show in 3,000 decay steps. Anneal ablations rank a data change's direct effect on the slice
  it targets; a claim about side effects on other slices, or about a change whose effect builds slowly, needs
  the from-scratch pair (the trunk's recipe with the change, same seed, `trunk.sh` with `"steps": N + 3000,
  "keep_every": 0`, about four 15-minute jobs to 15k).
- Continuing a finished run (a final model, not an A/B): `init` from its run state (its EMA comes along), warmup 0,
  lr at the parent's end rate; under the parent's seed the stream goes on past its position. The rate is what
  costs: c5's weights at 1e-4 on batches they had fitted lost ~2 nats of dev nll; on fresh batches ~0.5; optimiser
  moments made no difference (ops' restart diagnostics, jobs 21167-21168).

Before decisive training, freeze mechanism, treatment/control, selection, expected signal, precision,
regression tolerances and adoption/continuation gates. Full justified recipes, one deterministic run per
contrast; resource work through mlq. Results enter the [record schema](history/README.md#record-format).
