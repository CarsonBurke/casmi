# Evaluation contract

Bind every result to query IDs/acquisitions, code/config/checkpoints, candidate/shortlist hashes,
metric keys/exclusions, folds, weights, checkpoint selection, ranker dependencies and compute budget.
Historical settings/calibration are [below](validation.md#historical-validation-protocol-moved-from-ablationsmd-2026-11-21).

## Single inverse and de novo search

Use the [physically isolated fit projection](experiments/2026-12-11_discovery_fit-projection.md) for fitting. The 70,902 FIT owners supply 424,020 scans. The 18,038 TRAIN development owners supply 106,004 scans. Their positive molecules and families are held out of FIT positives. [Rotation exposure](experiments/2026-12-11_discovery_rotation-exposure.md) still finds 5,003 receiver answers sampled as unlabelled negative structures. Preserve these owners in the denominator and report separate overlap checks. Model choices have repeatedly used these outcomes. This is development data.

| Question | Eligible evidence | Condition that limits interpretation |
|---|---|---|
| Can the energy order a chemical inventory? | [Complete 88,171,434 positions](experiments/2026-12-11_discovery_catalogue-replay.md), 18,038 queries with 446 absent scored zero, mean RR through rank 25 | Correct composition supplied. No formula recovery, adduct search or generated competition. |
| Can one network propose and order missing answers? | [Fresh proposals and common opponents](experiments/2026-12-12_discovery_join-decisions.md), all 446 missing and a fixed 1,024 indexed sample, actual scan groups, correct inventory | Report reach, firsts and paid answers. Charge lost indexed ranks. The raw mean of 1,470 oversamples misses. Report paired effects at 446/18,038 and at an illustrative .15 separately. |
| Does evidence transfer to actual search rivals? | [845 archived menus](experiments/2026-12-12_discovery_challenge-live.md) and [fixed interventions](experiments/2026-12-12_discovery_mass-live.md), including extended positions | Historical models chose rivals and saw some targets. The .85/.15 score is conditional on that search. Neither this comparison nor supplied-formula RR estimates the public score. |

Lock both a score tape and its ordered candidate identity before the judge opens answers. Keep missing answers, ties and the physical drawing deduplication rule identical. Report the exact training denominator, family-clustered paired intervals and the full contrast family. For a changed observation, verify the unchanged channels and owner/scan order. A frozen model with altered inputs estimates its sensitivity, including distribution shift. A matched refit tests the change in representation. For a changed objective, verify full-list placements even when pair assignments improve. A lower displacement relative to a weaker database score can hide an absolute loss.

**Selection before splitting matters.** [The raw-gate audit](reports/opt-reach-2026-12-12.md) traced the physical roster to [the training pack](../src/casmi/models/aligned/pack.py#L178). It requires high resolution and absolute error at most 20 ppm against the known molecule. [Corpus construction](../src/casmi/core/data/corpus.py#L120) uses its mass to compute that error. Thus recovery of all 18,038 supplied formulas in a 20 ppm search measures an already selected population. It cannot validate raw precursor recovery, a narrower filter, adduct policy or tail frequency. On the exposed 845, reducing 20 ppm to 5 ppm lost 41 visible formulas, including four on timsTOF. [Evidence and protocol](experiments/2026-12-12_discovery_raw-gate.md).

For a prospective raw evaluation, freeze the input population by raw acquisition ID and observable metadata before structure validity or precursor-error filtering. Project the measured scans before opening molecular annotations. A separate custodian attaches answer keys, groups alias and acquisition relatives, assigns whole families to folds and quarantines unresolved cases with explicit counts. Keep missing adducts, inconsistent measurements, unindexed molecules and unserved queries visible in denominator accounting. Require exact roster parity between candidate issuance and grading. Freeze generator, graph scorer, checkpoint, source digests, metric mapping and inference policy before evaluating candidates. A cohort already selected by target mass cannot be repaired by merely hiding the mass column or reweighting its surviving rows.

The 992-owner reserve remains separate and unopened for these experiments. Promotion requires rerunning the complete candidate policy on raw acquisitions and evaluating its own outputs. The [historical public transfer error](experiments/2026-12-11_board_blind-replay.md) is larger than most model differences discussed here.

## Current V34 and V35 evidence

[Reproduction commands](reports/current-replay-2026-12-11.md) · [Signed inputs and costs](data.md#v34-v35-and-discovery-evidence-2026-12-11) · [Development comparisons](optimum-2026-12-11.md)

Keep three questions separate when using the results.

1. **Did a score change on a fixed list?** The [cumulative slate judge](experiments/2026-12-11_v34_slate-judge.md) first reported 1,256 comparisons. The [relation transfer](experiments/2026-12-11_v35_relation-transfer.md) reproduced them and extended the menu to 1,360 on 845 development owners and 581 family clusters. Strict uses information about exposure available to the judge, so treat it as an intervention on eligible positions. Unrestricted physical-only scores measure a different comparison. Use the complete menu and its latest simultaneous interval. The [lineage check](experiments/2026-12-11_v35_lineage.md) identified weak-order differences across devices despite small numerical errors. Preserve ties and rank positions when replaying.
2. **Did all search and ranking decisions add value?** [37485](experiments/2026-12-11_discovery_system-grade.md) independently reconstructs all nine policies, controls, compact and paid positions, weights and candidate ownership before grading. Its [frozen policy](experiments/2026-12-11_discovery_system-policy.md) is the only registered comparison for that issue. It uses archived Direct candidates plus new source-excluded assembly outputs. Keep misses in the denominator. Do not use a new issuance or restrict to owners rescued by a particular policy. Report both full-list and end-to-end raw eligibility before a deployment claim.
3. **Was the answer supplied or hidden by design?** The [2,998 expanded choices](experiments/2026-12-11_v35_hold.md) guarantee a correct key. [Random withholding](experiments/2026-12-11_v35_nested-grade.md) tests detection and routing, while [the historical retrieval export](experiments/2026-12-11_v35_retrieved-fit.md) censors every set. On that archive removing uncertified rivals alone increased top-128 literal hits from 1,233 to 1,279. A test with an answer inserted can only measure ordering conditional on availability.

None of these sources is an independent leaderboard proxy. The [40 historical comparisons](experiments/2026-12-11_board_forecast-challenge.md) have .02637 mean absolute error for a quarter of the development change. The [writer tests](experiments/2026-12-11_discovery_canonical-grade.md) cover 839 after six known contact-family removals. A held final fit on that reused set cannot establish a .01 leaderboard change. The [prospective design](experiments/2026-12-11_board_panel-feasibility.md) found no unused families on existing weights. Use the [refit audit](reports/prospective-refit-2026-12-11.md) to distinguish a possible split from evaluated evidence. The 992-owner reserve remains ungraded. For historical v13/v32 definition, importance weights, embargoes and earlier panels, see below.

**Check the teacher behind each training feature.** A global out-of-fold teacher can exclude its own target while including the family the downstream ranker will be judged on. For receiver A and training feature B, exclude A and B from the teacher and all supervised ancestors. If selection uses a third fold, exclude that too. The [nested trainer](experiments/2026-12-11_board_panel-nested.md) rejected all 20 deliberately contaminated combinations in a five-fold fixture. For a fixed recipe without a selector, A→B and B→A can share a fit, reducing 25 fits to 15. Keep the training feature projection distinct in each direction. The [whole-library comparison](experiments/2026-12-11_discovery_rival-offset.md) remains useful alongside family folds. Removing the formula prior in that model produced −.00033 on ordinary folds and +.00794 on held libraries.

The [37958](experiments/2026-12-11_discovery_common-choice-grade.md) and [37994](experiments/2026-12-11_discovery_rank-objective-grade.md) judges use a different exposed population of 839 after six known contacts across three families are excluded. Members 604, masked 235, 578 merged families. Compare both held libraries and ordinary folds. Family exclusion at the rank fit cannot guarantee independence of every input. [Catalogue-only inverse tests](experiments/2026-12-11_discovery_refit-model-catalogue.md) condition on a supplied formula and have no ranking or writer stage. The reserve is separate. [Interpretation and limits](reports/rank-bottleneck-2026-12-11.md).

## Working comparison for v33

**The fitted v13 replay is descriptive only.** The [decision ledger](experiments/2026-12-11_discovery_historical-exposure.md) binds all 845 targets to supervised fitting. 824 supplied slot positives, 21 supplied null labels. No untouched family remains. Both raw-window and original v13 scores retain answer-derived mass features on public-library examples. The public result belongs to a separate population. Use the [loss atlas](reports/loss-atlas-2026-12-11.html) to explain errors. Test proposed changes against a matched control with fresh held predictions.

The [blind replay](experiments/2026-12-11_board_blind-replay.md) recovered all 1,012 v32 per-query values with an independent judge. The exact development population contains 607 catalogue controls (48 C1 with reference support at assignment, 559 C2) and 238 masked C3. Its score is 0.85 times mean reciprocal rank at 25 on the controls plus 0.15 times that mean on masked C3. Preserve the historical 1,012-view condition for comparisons with earlier records. Some of those views share an answer. Always resample by family, using the same draw for both arms and every cell. A missed answer earns zero.

| Decision | Execute from the repository root | Limits |
|---|---|---|
| Reproduce historical controls | `python -m casmi.eval.screen --anchors-only` | v13's raw-window emulation changes only its mass filter. The original candidates and learned features remain. |
| Isolate a ranker change | `python -m casmi.eval.screen CONTROL.receipt.json TRIAL.receipt.json` | Freeze support and include both cleared and full catalogue features. The grader rejects changed evidence, identity mismatches, incomplete rows, failed diagnostics and unregistered inputs. |
| Stress a paired gain | `python -m casmi.eval.deltas --pair CONTROL.receipt.json TRIAL.receipt.json` and `python -m casmi.eval.transport --pair CONTROL.receipt.json TRIAL.receipt.json` | Check whether C2 changes sign under prior removal and which assumptions change the conclusion. A catalogue-prior intervention differs from an acquisition-copy filter. |
| Test retrieval and ranking together | `python -m scripts.v33.masked_replay verify`, then `issue TRAINED.pt RUN_DIR` for each arm and `compare CONTROL_DIR TRIAL_DIR` with the same module | One fixed global removal across 845 raw queries. Require trained EMA, the same serving code and settings, complete digests, support and CSV. Explicit empty bags and padding get no credit. Compare only runs under this shared policy. |
| Test proposal dependence on other queries | Issue the masked control with `--isorefine-sampling batch-v1` and treatment with `--isorefine-sampling acquisition-v1`, then `compare CONTROL_DIR TRIAL_DIR --isorefine-treatment` | The [paired comparison](experiments/2026-12-11_discovery_isorefine-cohort.md) binds decoder inputs, model and assets. Unflagged behavior is unchanged. CPU fixtures established draw invariance for fixed logits. |
| Check population dependence | `python -m casmi.eval.acquisition_replay --pair CONTROL TRIAL` and `python -m casmi.eval.forecast_odds --pair CONTROL TRIAL` | Use the same panel receipts. Report conditional stress, predictor error and held-source reversals separately. |
| Include previous choices | `python -m casmi.eval.cumulative` and `python -m scripts.posterior.leaderboard` | The former updates simultaneous intervals for journaled contrasts. The latter replays the historical posterior menu. |
| Preserve the reserve | [Original declaration](experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) stopped after the live model failed | No confirmation executed. The 992 include 215 misses. The original command cannot adjudicate a different pair. |

Run CPU readbacks through `scripts/host/cpujob` with the recorded budgets. Both issuing and model fitting use mlq. Keep the ranker and masks separate from the answer roster. Hashes detect accidental changes to bound inputs and files. They do not recreate independence after a development result has influenced model design. The [global policy](experiments/2026-12-11_v33_masked-policy.md) removes physical alternatives before retrieval and tests non-disclosure on other questions as well. The two original C1 controls that lose every eligible reference stay in the denominator. This is a development intervention. The serving parity gate still requires independent replay and overlap of at least .99 on each group with a trained checkpoint.

### Paired operations

The paired panel reader registers the full, prior-cleared, physical and three reference deltas before returning the grade. This also covers the transfer and prior diagnostics sharing that reader. A paired masked raw grade enters the same cumulative register. Include the register digest and latest simultaneous intervals when aggregating results across runs. A clean installation may seed a **new**, empty register from the signed archive with `python -m scripts.posterior.seed_screen`. Never replace a missing register mid-search to obtain a narrower interval. Recover the original and verify its last digest. A local journal cannot detect restoration of every file from an earlier consistent snapshot.

Issue each raw condition from the repository root using the same signed measurements, trained EMA and stack. The following are single-treatment controls with the module `python -m scripts.v33.masked_replay`.

| Treatment | Trial-only issue option | Comparison option |
|---|---|---|
| Additional proposals | `--writer` | `--writer-treatment` |
| Four representative scans | `--scan-selection coverage-v1` | `--scan-treatment` |
| Only declared precursor hypotheses | `--disable-alt-hyps` | `--precursor-treatment` |

Use the matching training and packaging paths for the [scan](experiments/2026-12-11_v33_scan-fusion.md) and [training-slate](experiments/2026-12-11_v33_training-slates.md) policies. Stored writer offers cover only this development roster. A serve claim requires generation on raw acquisitions without stored answers, lists or development identifiers. The [visible competition fixture](experiments/2026-12-11_board_acquisition-shift.md) checks execution only. A separate [739-owner challenge](experiments/2026-12-11_discovery_far-panel.md) tests generation under scaffold exclusion. Its measured fit is independent of the challenge under the documented filters, and carries no timsTOF target evidence.

### Interpreting the offline signal

The [family holdout](experiments/2026-12-11_board_blind-replay.md) had .05286 public-score RMSE over 22 historical releases. [Order reversals](experiments/2026-12-11_board_transport-envelope.md) imply that every increasing map of C1, C2 and C3 has maximum error at least .056 on that archive. [Whole-source selection](experiments/2026-12-11_board_domain-replay.md) found 250 reversals in 1,103 material comparisons. Even a 1,532-owner family-disjoint expansion repeated the wrong v15.9 vs v8 order. The [four-release prior experiment](experiments/2026-12-11_board_paired-deltas.md) is too small and adaptively inspected to justify a .01 forecast. The visible competition fixture contains training copies. Use it to check execution only.

An exploratory [odds calibration](experiments/2026-12-11_board_odds-transfer.md) reduced historical error to .03431 and selected 28/40 local winners. Removing v30 eliminated its local regret improvement. Do not infer .01 resolution. [Cumulative intervals](experiments/2026-12-11_board_cumulative-screen.md) over the initial 118 contrasts eliminated all six individually positive declarations. Intervals cover the registered menu of fixed predictions, excluding adaptive feature changes, training uncertainty, leaked labels and acquisition shift.

Preserve every tried configuration, including losing fits. A paired interval after choosing the largest gain does not account for the search. Inspect [selection replay](experiments/2026-12-11_posterior_selection.md), all prespecified contrasts and source sensitivity alongside the headline. A sign reversal, an unsupported domain or an exposed upstream component warrants reporting the affected population separately. None of these commands authorizes a Kaggle submission.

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

### Kaggle release forecasts

Use the scored incumbent's complete issued pipeline as the control. Bind the comparison to the
input spectra digest, the served nominee keys and order, the ranker and feature versions, routing
budgets, and the stage completion receipts. Score the same query roster in every arm, including
fallbacks and misses. For a partial Kaggle commit, record the kernel's declared subset and score it
with `rehearsal_score --roster`. The visible competition placeholder consists of training copies
and is a runtime parity check.

Measure shortlist reach, Stage 2 on its served shortlist, and the insertion delta on that exact
Stage-2 parent. When an engine and its combiner both change, compare matched refits on the same
nominees to estimate the engine's contribution. An archived wider shelf or a second routing budget
has its own denominator and decision. Keep exact-reference, catalogue-present and novel-query
effects separate, with acquisition and chemistry strata where sample size permits. Report
composition sensitivity when the mixture can change the sign.

For v8, use `scripts.kaggle.protocol_panel --require-pass` for each component's
paired issued-RR tape against v7-fix (.518). The primary comparison uses the
host's timsTOF domain and probe-weighted W1 protocol cells. It requires the
95% family-bootstrap envelope across the declared C1 and mass mixtures to
have a positive lower bound. The host-median and visible-placeholder
scenarios show composition sensitivity. The statistical gate depends on a
separate receipt binding serving configuration, acquisition roster, metric
and the one-component change. See the
[protocol-cell record](experiments/2026-11-28_kaggle_board-protocol-cell-panel.md).

Apply the historical 0.2–0.3× transfer range to a supported *paired* development delta on its
calibration population. For W1, `scripts.kaggle.board_forecast` also reports a separate sensitivity
using source and PubChem-presence mixtures inferred from scored board probes. Keep that estimate
and the historical unweighted slope separate unless the slope was fitted on the weighted data.
Include paired query variation and transfer uncertainty in the board interval.
The historical near-incumbent transfer fit is .23 ± .16 SE and the public board contains about
133 molecules. A stage measured against another parent or on an unrepresented regime leaves a gap
in the forecast. The public total alone cannot attribute a miss among simultaneous changes or
establish which stages finished during hidden scoring. See the
[active-v7 autopsy](experiments/2026-11-28_kaggle_active-v7-board-autopsy.md) and
[board power and transfer fit](experiments/2026-11-20_kaggle_the-public-board-as-an-instrument-cpu-only.md).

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

## Historical validation protocol (moved from ABLATIONS.md, 2026-11-21)

Historical settings/calibration; some are superseded. Bind comparisons to their exact artifacts.
See the [current evaluation contract](validation.md#evaluation-contract).

### The headline

Class-mix-weighted MRR@25 (C1 / C2 / C3 = 0.16 / 0.45 / 0.39) over two pools at equal weight:

* `np`: the test instrument, 250 structures.
* `pub`: natural products on other instruments, 1,500 structures.

Queries are pool-balanced within each class. Unseen queries are importance-weighted toward the
structures a test query can have (`OBSCURITY = 1`, `casmi.eval.report`): C2 by the joint (library
coverage, popularity) cell, C3 by coverage, of COCONUT/LOTUS structures without public spectra. Query
spectra are subsampled to the test's spectra-per-molecule distribution. Both changes followed the
first pipeline LB score (see "LB gap diagnosis"). The ranker is scored
out-of-fold (5 query folds; one query per molecule).

There are two eval versions:

* **v1** (`data/eval`): the eval all results so far were measured on.
* **v2** (`data/eval_v2`, being built): it fixes the audit's leaks and optimistic simulations (below).
  Numbers from v1 and v2 are not comparable. Every ablation compares systems on the same version.

Kaggle discussion 743974 splits validation the same way: its regime A (structure with public spectra
elsewhere) is our C1, regime B (structure known, spectra hidden) our C2, and regime C (novel) our C3.
Its CV (A 0.846, B 0.584) uses a different pool and candidate set, so it is not comparable to ours.

### Noise: what difference is real

`casmi.studies.validation` resamples queries within each (pool, class) cell, the same resample for
every system, so differences between systems are paired.

* Stage-1 ranker (v1): 0.506, 90 % interval 0.484–0.529 (±0.022).
* Adopt a change when the paired 90 % interval of its difference excludes 0 (`p_better` ≥ 0.95), or
  when the gain is large, mechanistically expected, and no class gets worse.
* The `np` cells are small (C1 40, C2 113, C3 97), so per-cell `np` numbers are directional only.
  The `pub` cells (136 / 779 / 585) carry most of the power.
* The bootstrap resamples queries only. It does not see how stage 2 responds to its inputs: under
  bf16-sized jitter of the forward scores, single stage-2 fits spread with sd about 0.003 (range about
  0.008 over 8 fits), and one re-scoring of the same checkpoint moved the headline by 0.0075 with
  p_better 0.97 (see "Stage-2 sensitivity to its inputs"). A single stage-2 difference under about
  0.01 is not evidence by itself, whatever its interval says; compare means over jittered fits
  (`casmi.studies.s2_sensitivity`).

### C2 reweighting: fixed twice

A test C2 structure has no public spectra, so it is far less known than an eval C2 truth (a structure
whose spectra were withheld). The eval reweights C2 queries toward the popularity profile of the
440,744 COCONUT/LOTUS structures without spectra (`casmi.studies.c2_reference`).

1. **The obscure mass rested on 4 queries.**
   * The `np` pool has almost no obscure C2 truths.
   * Per-pool importance weights gave most of the target mass to the `np` cell's 2 least-known
     queries: effective sample size 3.9 of 113.
   * The bootstrap interval was lopsided: 0.458–0.576 around 0.491.
   * Fix: the bin shares are now pooled across pools, so `pub` (and `e180` in ranker training)
     represent the obscure bins. This assumes performance on an obscure structure does not depend on
     the pool. Where both pools have data, `np` beats `pub` (C2 MRR 0.86 vs 0.68 at 10–99 papers,
     0.90 vs 0.84 at 100+), so borrowing from `pub` is, if anything, conservative.
2. **Literature alone understated the gap (audit).**
   * At equal literature count, eval truths have several times the synonyms and twice the patents
     of the reference.
   * The bins are now on the combined popularity score (`prior_score`: literature, patents,
     synonyms).
   * The reference puts 59 % of structures in the lowest bin; `pub` C2 has 17 % there and `np` 0 %.
   * Popularity exactly 0 (24 % of the reference) is pooled with the next bin, because only 3 eval
     C2 truths have it. That residual gap is still optimistic.

| stage-1 ranker (v1) | original | pooled literature bins | pooled popularity bins |
|---|---|---|---|
| headline | 0.491 | 0.509 | 0.506 |
| interval | 0.458–0.576 | 0.487–0.531 | 0.484–0.529 |
| `np` C2 n_eff | 3.9 | 12.9 | 16.4 |
| prior-only prediction | 0.148 | 0.131 | **0.1195** |

The ranker barely depends on C2 popularity (0.588 / 0.547 / 0.506 at obscurity 0 / 0.5 / 1). The
prior alone collapses (0.337 / 0.228 / 0.119).

### Calibration against the leaderboard

LB sd is about 0.04 per submission (about 130 public molecules), so one LB point is a coarse check.

| submission | offline prediction | LB |
|---|---|---|
| PubChem popularity prior only | 0.1195 (obscurity 1); 0.228 at 0.5; 0.337 at 0 | 0.119 |
| v2 pipeline, inverse 7 epochs + ranker (kernel v2) | 0.545 [0.524, 0.567]; 0.449 under coverage weighting | **0.325** |
| v2 baseline pipeline (kernel v3, `casmi-models-v2base`) | 0.518 [0.496, 0.540]; 0.396 under coverage weighting | **0.318** |
| NP-database members first, then the prior (`--mode np-prior`, probe kernel v3) | 0.213 | **0.169** |
| k_np22: ranker trained on a 22% non-NP mixture | 0.422 (headline); calibrated 0.345 | **0.346** |
| NP-database members last (probe) | calibrated 0.016 | **0.010** |
| e7fix_k: inverse `v2_e7fix` + k scores, ranker as is | 0.392 (headline); calibrated 0.321 | **0.351** |
| joint_x2_hn: graph tower + cross head inverse `v2_joint_x2`, ranker with 500 hard negatives | 0.449 (headline); calibrated 0.368 | **0.380** |
| v3frag_s2: inverse `v3_frag`, `nosid` stage-1 ranker, stage-2 rerank of the top 500 with fwd-v2 | 0.5164 (headline); calibrated 0.420 (0.350–0.491) | **0.466** |
| v3_frag_jepa (LeJEPA v1 init), same two stages | 0.5041 (headline, −0.012 against v3frag_s2, p_better 0.04) | **0.450** |
| s2_readout: v3frag_s2 + per-peak forward readout (`fwd_readout`) in stage 2 | 0.5205 (headline; 0.5217 mean over 8 jittered fits) | **0.458** |

**v3frag_s2 on the LB: 0.466 (2026-10-04)**, +0.086 over joint_x2_hn and 0.046 above its calibrated
prediction (inside the 5–95 % band, near its top). The #1 public score is 0.471. The forward rerank's
gain is larger on the LB than offline (+0.045 headline); the calibration should be refit with it (C3 and
Z shares are the likely misfit, as the forward model's gain is concentrated on novel structures).

Refit with nine scores, v3frag_s2's included (11418, 2026-10-04): v3frag_s2's posterior prediction is
0.448 (0.382–0.514) against 0.466 observed, so the refit absorbs it without strain. v3_jepa_s2 is predicted
0.441 (0.376–0.505), 0.007 below v3frag_s2, consistent with its −0.012 headline: as LB evidence the
LeJEPA-init submission is a tie at best. The composition's posterior: C1 0.12, C2 0.27, C2n 0.08, U 0.05,
C3 0.25, Z 0.22, obscurity 0.84. Z (truths no system finds) still takes about a fifth, so candidate recall
remains a lever separate from ranking.

Refit with all eight scores (2026-10-03; tables rebuilt in `data/eval_v2/studies/`): every system lies
within 0.033 of its posterior prediction, and joint_x2_hn within 0.002 (0.378 predicted). Paired to e7:
joint_x2_hn +0.020 (5–95 % +0.001 to +0.042), the first difference whose interval excludes 0; joint_x2
without hard negatives +0.016. The best-fitting compositions still give 0.35–0.5 to Z (truths no system
finds), so recall of the hidden truths, not ranking among found ones, bounds the score. The public LB
top was 0.471 that day, with a cluster at 0.42–0.44.

e7fix_k is the calibration's largest miss so far: −0.024 against e7 predicted, +0.026 on the LB. Refit
with it, the calibrated eval still ranks it 0.014 below e7 while the LB has it 0.026 above, a 0.04 gap
in a paired difference. Either one LB draw is about 1 sd high (LB sd is about 0.04, but paired
differences between similar pipelines should vary less), or the eval underrates the
truths-as-negatives fix. That fix mainly changes how C2/C3 truths score, and the eval's C2/C3 truths
are the very structures the fix stopped penalising, so its eval effect should be positive, not
negative. Unresolved; treat calibrated differences under 0.03 as ties.

A second public anchor: a library-only submission scored 0.151 on the LB. Our library similarity
alone (`lib_sim_max`, unmatched candidates last) scores 0.123 offline: C1 0.92 `np`, 0.60 `pub`, and
C2/C3 0. That gap is within one LB sd, and on the high side, so it gives no sign that the eval
overstates library matching. The public method and ours differ, so this checks only C1's share and
difficulty, not the inverse model or the ranker.

The probe rules out the eval as sampled: obscurity 0 predicts 0.34. Every pipeline submission adds a
row here. A gap beyond about 2 sd (0.08) means an unmodelled shift.

### LB gap diagnosis (2026-10-02)

The first pipeline submission scored 0.325 against 0.545 offline, about 5 LB sd. The prior-only probe
(0.119 vs 0.1195) and the library-only anchor had matched, so retrieval, popularity and C1 transfer; the
loss is in C2/C3 ranking (hidden non-C1 MRR about 0.21 against about 0.5 offline).

**Not a test-time bug.**
* Inverse inputs: the 1,184 `enveda-np-examples` rows of the competition train file, put through the
  test conversion (`casmi.data.test_set`), give bit-identical peaks, precursor, adduct, domain, library
  and collision-energy inputs to their corpus rows.
* A read-only audit of the test path (featurisation, query masses, generation, ranker feature order and
  fold averaging, metric key, kernel) found no divergence that changes test semantics. The placeholder
  scored 0.9256 on Kaggle and locally.

**Eval biases found (each makes the eval easier than the test):**

| # | bias | evidence | fix |
|---|---|---|---|
| 1 | **Library coverage of unseen truths.** Eval C2/C3 truths are structures with public spectra, which come in deposited series; leave-one-out keeps the series in the library and analog index. | Tanimoto to the nearest other library structure (`casmi.eval.coverage`): median 0.80 `np`, 0.74 `pub` C2/C3 truths, against 0.52 for COCONUT/LOTUS structures without spectra (22 % above 0.7, against 60–79 %). C3 MRR falls from 0.37 to 0.16 (`np`) and 0.18 to 0.09 (`pub`) reweighted to the reference coverage. `ana_max_pct` is the top ranker feature. | joint (coverage, popularity) importance weights for C2, coverage for C3; also the ranker's training weights. e7: 0.545 → 0.449; baseline 0.518 → 0.396 |
| 2 | **Spectra per query.** `pub` 10.7 (p90 24), `np` 4.7, test 3.0. | placeholder test: 55 / 97 / 99 / 106 / 24 / 14 / 5 molecules with 1 / … / 7+ spectra | `casmi.data.splits.subsample_spectra` (exclusions still from the full lists); the pool (query masses) is kept |
| 3 | **Inverse conditioning.** At test every spectrum is from an unseen library; in the eval only `np` was, `pub` and `e180` used their trained library rows (90 % of ranker training queries). | audit; `inv_*` features carry 47 % of the ranker's gain | `casmi.inverse.score` conditions every spectrum as unseen by default (`--own-library` for the old behaviour) |
| 4 | **NP-database membership.** `pub` truths are drawn from COCONUT/LOTUS; 61 % (`np`) and 84 % (`pub`) of C2 truth rows are members, against 0.4 % of candidates; after reweighting, 99 % of C1/C2 weight. The ranker uses it (`np_likeness`, which only COCONUT members have, 0.06 gain; `in_coconut`). | an NP-first prior scores 0.213 offline against 0.119 for the prior alone, but **0.169 on the LB**: about 22 % of hidden C1/C2 truths are popular PubChem compounds outside both databases (below) | `NON_NP_SHARE` in the headline; ranker trained on the mixture (below) |
| 6 | **The ranker under-trusts library matches on `np` C1 (not a defect).** | `np` C1: library similarity alone (`lib_sim_mean`) 0.94 MRR against the ranker's 0.84 (7 queries lost, 2 won). Contributions in the lost queries: inverse percentiles +0.9 and `ana_max_pct` +0.3 for the winner against about 0.27 for the truth's 0.6–0.9 library match. In C2/C3 (84 % of the mix) every library-matched candidate is wrong, so a moderate match is ambiguous across classes; library-only wins on `np` C1 only because the class is known. | none: putting the best library match first when `lib_sim_mean` ≥ 0.6 / 0.7 / 0.8 / 0.9 moves the headline +0.001 / −0.001 / +0.001 / −0.001 (`np` C1 +0.04–0.06, `pub` C2 −0.01–0.015; 11247, 11248). Same-domain features `lib_dom_sim_*` gave +0.003, all `pub` C2 (11234–11240): rejected |
| 5 | `np` analogs include other `np` eval structures (21–23 % of `np` C2/C3 queries' best analog) | audit: truth `ana_max` 0.547 → 0.518 without them | covered in part by #1 |

Measured under the coverage weighting (headline = obscurity 1; inverse `v2_e7` unless noted):

| change | headline | paired difference | job |
|---|---|---|---|
| ranker trained with coverage weights (e180 in training) | 0.456 | +0.007 vs trained on popularity weights | 11221 |
| ranker without `e180` | **0.480** | +0.024 [0.009, 0.042], p 0.998: adopted (`TRAIN_POOLS`) | 11222, 11224 |
| inverse `v2_e7fix` (no held-out decoys, unknown slot), without `e180` | 0.468 | −0.012 vs `v2_e7`; vs the line above n.s. | 11223, 11225 |
| + test-like spectra counts (#2) and conditioning (#3) | 0.461 | −0.007 [−0.021, 0.007] vs `v2_e7fix` | 11227–11231 |

#2 and #3 are real but small. Coverage closes about half the gap (offline about 0.46 against LB 0.325);
the rest is within reach of the unconfirmed class mix (C3 at 0.55 costs about 0.07), #4 and LB noise
(sd 0.04).

**#4: hidden truths outside the NP databases.** Both probes rank deterministically on the same hidden
queries, so their difference is far less noisy than either score.
* Offline, every C1/C2 truth is effectively a COCONUT/LOTUS member: the prior's 0.119 comes from members
  only, and the e180 pool (synthetic, non-member truths) scores 0.001 under the prior. Unpopular
  non-members cannot be what the test has, since the prior already matches the LB exactly.
* Popular non-members fit both probes. With every eval truth's NP annotations cleared (popularity
  unchanged), the NP-first prior scores 0.012; 0.169 = (1 − f) 0.213 + f 0.012 gives **f = 0.22**.
* f is weakly identified (red-team review): the paired probe difference has SE about 0.019 on about
  130 public molecules, so f is about 0.22 ± 0.12, a 90 % range of roughly [0, 0.43]. The probes cannot
  place the non-members in C1 or C2 (all-C1 and all-C2 fits change the ranker's correction from 0.011
  to 0.056), nor rule out a share of unpopular non-members (up to about 0.3 within the prior probe's
  noise). A third probe (members last) would separate these.
* Dropping every NP feature from the ranker is not the answer: 0.385 against 0.461 (−0.076
  [−0.100, −0.054], 11232/11233), and a ranker that ignores membership also ignores it where it holds.
* The current ranker on cleared truths (out of fold, scratch study 11238, `np_likeness` not yet
  cleared, so optimistic): C1 0.80 → 0.65, C2 0.66 → 0.37; at f = 0.22 the headline is 0.427 instead of
  0.461.
* Fix (`casmi.rank`, `casmi.eval.report`): the ranker's table carries `rank_score_non_np`, every query
  scored out of fold with its truths' NP annotations cleared (`as_non_np`, all of `NP_DB`), and the
  headline mixes C1/C2 reciprocal ranks at `NON_NP_SHARE`. `--non-np-share` trains on the same mixture
  with cleared copies of the member-truth queries in their own folds. Paired comparisons refuse
  tables where only some scores carry cleared scores.
* Membership also shows through generation: seeds are members only, so 76 % of member truths are
  also generated (4.5 % of non-member truths) with many routes. A first clearing that left `generated`,
  `n_routes`, `edit_*` and `seed_*` set (11241–11243: 0.397 → 0.418, +0.021 [0.007, 0.033]) let the
  augmented ranker recover membership; `NP_DB` now clears them too (11244–11246).

| ranker (inverse `v2_e7fix`, `k` scores, np+pub) | as is (f = 0) | headline (f = 0.22) | job |
|---|---|---|---|
| trained as is | 0.461 | 0.392 | 11244 |
| trained on the mixture, `--non-np-share 0.22` | 0.449 | **0.422**: +0.030 [0.015, 0.044], p 0.999: adopted (default) | 11245, 11246 |

The gain against f (paired): −0.013 [−0.030, 0.002] at 0, +0.009 at 0.11, +0.030 at 0.22, +0.051 at
0.33, +0.070 at 0.43, breaking even at about 0.07. The as-is ranker projects 0.326 at f = 0.43, the
pipeline's LB score, so f near the top of its range would close the whole gap; the e7fix-k and k-np22
submissions test this.

### Submission rehearsal (11193)

The Kaggle kernel's pipeline, rehearsed locally from a fresh tree: no warm caches, 4 cores, a 29 GB
memory cap, and fp16 autocast as on a T4. It runs on the placeholder test (400 molecules) in 14.2 min,
with a peak of 11.7 GiB. Stages: pool with generation 105 s, inverse 5 min (mostly fingerprints),
analog index and features 5 min, ranking 2 min. The placeholder spectra are verbatim training spectra,
so this checks correctness, not quality: MRR@25 0.926, top-1 0.865.

Kaggle runs the kernel (T4, fp16) on the placeholder test in 56 min: pool 7 min, inverse 21 min,
analogs 15 min, ranking 11 min. Its MRR@25 on the placeholder is 0.9256, identical to the local
rehearsal.

New kernels get Kaggle's current image, which moved to Python 3.13 on 2026-10-02, and the asset wheels
are cp312 (the probe kernel failed on them twice). `kaggle/kernel/kernel-metadata.json` pins
`docker_image` to the image `casmi-submit` was created on; every kernel copies it.

**Stage-2 rehearsal (11379, overlay `casmi-overlay-v3frag-s2`).** The overlay carries `v3_frag`, the
`nosid` stage-1 ranker, `fwd-v2` and the fixed stage-2 boosters. It runs on the uploaded assets, with
the same caps as above plus a 15 GiB GPU limit, and the allocator configured first. 25.4 min on the
placeholder test:
* pool with generation: 2 min;
* inverse (graph tower with fragments, fp16): 15.5 min;
* library and analog features: 4 min;
* ranking: 1.5 min;
* forward scores for the 200k shortlisted candidates: 86 s;
* rerank: 4 s.

Peak RSS is 18.7 GiB in the main process and 12.6 GiB in the largest child. All 400 queries are
answered. Scored against the placeholder's truths (its spectra match training spectra exactly), MRR@25
is 0.966 and top-1 0.935, up from 0.926 for kernel v2. That checks correctness only. At the earlier 4x
Kaggle/local ratio, expect about 100 min on Kaggle.

The first rehearsal failed at once. The source expected a `pc_sids` column, and the assets' database
predates it. Removing `pc_sids` fixed it.

### Learning-loop review (2026-10-02)

Three independent read-only reviews covered the inverse training loop, the ranker and eval, and
test-time parity. Each claim below was verified before acting on it.

| # | finding | status |
|---|---|---|
| 1 | **Validation and eval truths were trained as negatives.** The decoy pool holds every corpus structure, and 3,459 of the 3,474 held-out structures (validation plus C2/C3 query truths) were sampled as negatives, so training taught the model that exactly those structures are wrong. This likely drove part of the post-epoch-7 validation decline. It also biased eval inverse scores against C2/C3 truths, which hidden-test truths share only by chance. | fixed: `MoleculeData(held_out)` drops them from the decoys; retrain `v2_e7fix` (11198) |
| 2 | **The test library embedding was never trained.** Test spectra are labelled `enveda-np-examples`, whose 1,184 spectra are all `np` eval queries, so its embedding row stayed at its random init and every test and `np` query was conditioned on noise. | fixed: an `unknown` library slot, trained by `lib_dropout` 0.1; untrained libraries map to it, or to a proxy via `--unseen-lib` (`enveda-180`, same pipeline). Scored both ways (11199, 11200) |
| 3 | fp16 on the T4 vs bf16 in training | ruled out (11196): over 3.5M `np` scores, none non-finite; fp16 is closer to fp32 than bf16 is (mean abs. difference 0.002 vs 0.018); inverse-only MRR identical to fp32 |
| 4 | The ranker docstring claimed training weights match the headline; training adds `e180` (synthetic chemistry, 0.23 of the C2 weight) and pools its C2 popularity shares | docstring corrected; `--train-pools` ablation without `e180` and at 0.5 (11201–11204) |
| 5 | `eval_masses` drew ppm errors by position after an unordered `group_by` and join | fixed: sorted by qid. Reproduces every existing eval mass exactly, so no rebuild is needed |
| 6 | Residual C3 route/seed signal (route features alone give C3 MRR 0.11 `np`, 0.06 `pub`; 0.44 in v1) | ablation `--drop` route and seed features (11205) |
| 7 | Headline is out-of-fold (random query folds; one row per metric key), with no feature encoding truth, pool or class; tautomer labels and ties are handled | checked, fine |

The remaining LB gap risk is distributional, not a bug: C3 novelty (headline 0.479 / 0.450 with C3
truths capped at nearest-relative Tanimoto 0.7 / 0.6), the unconfirmed class mix (C3 at 0.55 costs
about 0.07), and analog coverage of eval C2/C3 truths (series with deposited relatives).

### Leakage audit and fixes

A subagent audited the eval for leaks and for simulations that make the eval easier than the test.

| # | finding | direction, size | status |
|---|---|---|---|
| 1 | **C3 route features.** An eval C3 truth is a known compound, and its derivatives (glycosides, esters, ethers) and other records stay in COCONUT/LOTUS. So the truth is regenerated by detach edits from many well-studied seeds. Truth vs generated decoys: n_routes median 3 vs 1, seed literature 14 vs 2; first route detach 24 % vs 2.4 %. **n_routes alone gives C3 MRR 0.44.** A novel test compound rarely has known derivatives. | optimistic, about 0.03–0.08 of the headline; the ranker also learns to trust route features | ablation queued (`--drop` route and seed features, job 10958). v2 drops every seed that contains the truth (detach edits) or shares its metric key (`c3_seed_exclusions`) |
| 2 | **C2 popularity** beyond literature (synonyms, patents, PubChem presence) | optimistic | fixed: popularity bins (above) |
| 3 | **pub precursor masses are theoretical.** 49 % of `pub` queries have the truth within 0.5 ppm, vs 13 % `np` and 7 % `e180`; the truth's formula is the closest mass in 56 % vs 28 %. The ranker, trained mostly on `pub`, over-trusts ppm. | optimistic, and a train/test mismatch | v2: `pub` query masses get the truth's mass plus an error drawn from `np`/`e180` (`eval_masses`) |
| 4 | **C1 mirror spectra in model training.** 82 of 128 `pub` C1 queries have a ≥ 0.95 mirror in inverse/forward training (inverse MRR 0.32 with, 0.22 without) | optimistic, about +0.005–0.02 | v2 splits withhold mirrors (`c1_mirrors`); the inverse model is retrained on them. The running forward model still has them. |
| 5 | **Model selection on eval queries.** `val_spectra` were the C2/C3 query spectra. | optimistic, < 0.005 per run, growing with sweeps | v2: 600 `pub`-like and 300 `e180` validation structures, disjoint from the queries and held out of training |
| 6 | C3 seed exclusion by standard InChIKey, not the metric key: 14 of 1,146 truths regenerated from their own tautomer records | optimistic, negligible | v2: metric-key exclusion |
| 7 | `pub` C1 library state: 34 % have no same-mode spectrum left (pessimistic); 41 % of the rest keep a ≥ 0.9 match (optimistic; `np` 22 %) | unclear | open |
| 8 | `pub` queries have 10–11 spectra vs about 4.7 for `np` (test about 3); class mix unconfirmed (C3 at 55 % would cost about 0.05) | optimistic / unknown | open: subsample `pub` spectra to the `np` count in a later version |

Clean, as checked by the audit:

* Molecule identity is one-to-one with the metric key, and C2/C3 are excluded everywhere: training,
  library, library features, analogs (leave-one-out), and retrieval by metric key.
* Folds are by query, and no pool, class or truth-derived column is a feature.
* Generated-row features are built identically at eval and test, except the route features in #1.

### Shifts the eval cannot measure, and their sensitivity

1. **C3 novelty.** Eval C3 truths keep close relatives in the databases: the nearest COCONUT/LOTUS
   relative has median Tanimoto 0.81 on `np`. Hidden-test C3 molecules may be more novel. Here is
   the v1 headline if every C3 truth were below a similarity ceiling:

   | C3 nearest relative below | (all) | 0.9 | 0.8 | 0.7 | 0.6 |
   |---|---|---|---|---|---|
   | headline | 0.506 | 0.490 | 0.475 | 0.433 | 0.394 |

   * On `pub`, C3 recall falls from 0.86 (≥ 0.9) to 0.31 (0.5–0.6), and MRR from 0.38 to 0.07.
   * Generation from distant seeds is the largest lever on robustness, and the most likely source of
     an LB shortfall.
   * v2's derivative-seed exclusion removes the most unrealistic part of the closeness. The ceiling
     table remains the stress test.
2. **Instrument.** Only `np` (and `e180`) are timsTOF. `pub` results transfer to the test instrument
   only as far as `np` agrees.

