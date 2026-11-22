---
date: 2026-10-16
line: legacy
arm: completed-comparisons-adversarial-analysis-and-cpu-only
status: completed
result: FCP fold1 RR25 +.0056 (NP +.061, Pub -.012; prior +.01-.025 not met); anchored residual rejected (full -.168 test, all 8 cells regress); new24 generation: A/F add no truths over U (17/24 union); train lists median 8 rivals vs dev/test 31
topics: neural-ranker, generation, dev-panels
moved_from: ABLATIONS.md line 5365 at b2b89c7b
---
### 2026-10-16 — completed comparisons, adversarial analysis and CPU-only decision

Latest authority supersedes prior execution permission: no new model/GPU jobs, neural CPU fallback,
training, hold release, watcher restart or scheduler/priority changes. `cagents inbox` had no new
messages. All previously submitted13832–37 and13842–47 independently show SUCCEEDED/exit0;
they completed before this analysis. No new job was submitted during this reconstruction.

**FCP incremental result:** exact two600-round rankers (300 admitted fold4 queries,54NP/246Pub)
yield reservedfold1 n243 RR25 baseline=.4752620750/control_added=.4808845564, +.0056224814.
There are41 rank improvements/59 degradations and3top25 rescues/3losses. NP35 gains.06064559,
Pub208 loses.01220174; NP/C3 n12 gains.10900925, Pub/C3 n96 loses.01874343. The +.01–.025 prior
and distributed-positive criterion were not met. Keep the conditional lead, reject broad adoption.
Train/predict wall37.179/37.448s; complete fit-stage94.674s including preparation/publication.
Primary truths:223/243 in fullpool,220/243 in top500; all220 shortlisted truths supported by both
heads. The saved550-row RR payloads preserve allfold1 queries and .78/.22 default/NP-cleared worlds.
This is not historical bag8 W1 reproduction or evidence from an uninspected upstream pipeline.

**Anchored residual result:** test64 scalar=.3715403223/full=.2035190122/summary=.2064024458;
dev64 .4213820685/.2081056439/.2410996108. Full−baseline test−.16802131/dev−.21327642;
summary−baseline test−.16513788/dev−.18028246. All8 testcells regress for full, despite falling
train loss and matched8epochs/2048updates. Training compute62.341s full/22.962s summary.
Exact native initial-parity/gradient proof passed; full source/config/candidate/support bindings
agree. Zero-init and coefficient1 did not provide continued ranking preservation. Reject these
fitted recipes and unchanged24k scaling. This refutes our +.02–.05 scalar-improvement bet on this
task; it does not settle attention, fragment relationships, convergence or a calibration cause.

**New24 marginal generation result:** E16/24; U/A/F each4 generated truths, with exactly the same
identity hit set. All unions17/24, one shared new Pub truth RWIVICVCHVMHMU; NP7/12 remains7,
Pub9/12→10. A−U and A−F marginal rescues/losses both0/0. All24 supported; no valid raw truth is
removed by retained128. Seven unresolved edit-missing truths (5NP/2Pub) never occur as valid raw
proposals. Their supplied formulas, vocabularies and lengths are representable. One157-token truth
near162limit produces many incomplete outcomes; the other six require different explanations.
The two-new-truths-including-NP target was not met. U43.872/A25.041/F24.221s include fixed-arm-order
startup; do not interpret them as an A speedup. CPU reproduction of the preserved historical409
readout remains separate (individual old learned-product files were not freshly rehashed/sealed):
learned93/edit197/both60/new33; NP59 learned8/edit41/both8/new0; Pub350 learned85/edit156/both52/new33.
Budgets/populations differ, so these are not a before/after quality comparison. B1 remains stopped.

**Useful CPU deliverables:** source-bound `scripts/experiments/analyze_ranker_tradeoff.py` recovers
the primary's NP weight.244679 and independently verifies the same mixture for treatment. NP adds
.01483871 and Pub subtracts.00921623; zero-delta NPmass=.167497 under fixed within-pool weights.
This is algebraic sensitivity, not hidden-test composition or a selected routing policy.
`audit_residual_scores.py` audits saved candidate scores without models/fitting: median centered
correction/baseline SD1.982full/1.546summary, overturning26/27 baseline-correct top1 queries across128.
Common-query offsets cannot explain these candidate-relative changes. Fixed hardest-rival margins
improve64/106 in both arms despite the broad rank losses; pairwise improvement on one selected rival
is insufficient. `audit_generation_cases.py` preserves all24 cases, raw/retained boundaries, source
ownership, saved context and formula/validity limitations. No bank/globaleditpool/model rescan.
Canonical new analysis artifacts live in `data/tmp/scientific_analysis_20261016_v1/`.

Independent native method/provenance and implementation/data reviews agree with these outcomes;
275 small receipt/source/output files rehash without mismatch, while huge raw arrays and original
popularity-derived weights were not independently regenerated. The ranker sensitivity math was
independently approved. Current decisions and competing hypotheses are in
`docs/history/scientific-decisions-2026-10-16.md`, linked from canonical `docs/research.md`.
No completed new recipe currently earns a leaderboard submission. The historical .484 W1 remains
the recorded submitted reference; no fresh leaderboard observation or .55 prediction is claimed.

Training-population CPU audit `training_population_v2.json` adds a concrete mismatch:1024train
tasks have median8rivals and cached-FCP RR25=.864162/top1=.78125; dev/test have median31rivals and
RR25=.421382/.371540. All candidates are sameformula; train negatives are source-Tanimoto ordered,
not selected for FCP hardness. Mean log(K)−CE over truth-present queries is.852119 train (1024),
.384856 dev (53), .491666 test (53), so subtracting the mechanical pool-size term leaves a marked
difference. Domain, acquisition policy and encoder exposure remain confounded. FP64 cached means
match all128 native evaluation ranks/RR/top1; no universal near-tie equivalence or causal fix follows.
Three tracked CPU tools and19 focused tests pass; Ruff is clean. All new expensive experiments
remain proposed, and no model/queue/hold changes occurred in this analysis.
Independent population review verified all20 v2 source hashes and39,527 ordered occurrence rows;
separate arithmetic reproduced1,152 FP64 ranks exactly and CE/log(K)−CE within1.78e−15. This is
an arithmetic/source audit, not new model validation or proof that a particular retrain will help.

