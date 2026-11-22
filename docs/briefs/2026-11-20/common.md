# Shared context for agents started 2026-11-20 (lead session 0849a5f4)

Read this first, then `AGENTS.md` (binding rules: data, compute, memory, no smoke runs, mlq). Read other docs only
as your task needs them; `docs/README.md` indexes them. Earlier agents produced a large record. Use it for facts and
for closed lines, not as the frame to work inside.

## Objective
Kaggle "Enveda CASMI 2026 molecule ID from mass spectra". Each query is a set of MS/MS spectra of one unknown
molecule; submit up to 25 SMILES; score is MRR@25 on the metric key (stereo-free, tautomer-canonical InChIKey-14,
`casmi.chem.metric_key`). The final private leaderboard score (deadline 2026-12-14) is the only objective. Best public
is .510 (submission 58583159); the top of the board is about .54. The public board scores 133 molecules
(sd about .04), so it cannot resolve differences below about .025. The user treats .9 as a plausible goal.

## What is served (.510)
1. Formula inference, then retrieval of same-formula candidates from a 91M-structure catalogue
   (PubChem, COCONUT, LOTUS) plus structural edits of seeds.
2. W1 stage 1 (`ranker_g`): a LightGBM lambdarank over 123 features (54 base): inverse-model scores (spectrum and
   structure towers plus a cross head), PubChem/COCONUT/LOTUS popularity and membership flags, NP-likeness,
   library and analog similarity, formula statistics. No forward-model features. Top 500 kept.
3. W1 stage 2 (`ranker_s2`): LightGBM over 141 features (57 base): the stage-1 families plus 18 forward-model (F)
   features. Served models: `data/kaggle/casmi-overlay-v10-guided/data/models/`.
4. Add 2 x c2 q: c2 is a spectrum+formula -> SMILES writer; q is its teacher-forced log-likelihood of a candidate.
5. Insert up to 50 of c2's own written structures at bias -.5.

## The decisive fact: our ranking does not transfer
- H1 (ABLATIONS 2026-11-20 "Exact .510 replay on catalogue-present CASMI 2022"): on 154 CASMI 2022 targets
  (independent lab, new standards, all in our catalogue), .510 scores **.370 [.307, .432]**. Our internal eval
  C2 panel scores .811 for the same pipeline.
- All 154 truths are retrieved; the loss is ranking. Stage RR on H1 vs internal eval C2:
  stage 1 .368 vs .733; stage 2 .385 vs .788; W1+2q .386 vs .813; final .370 vs .811.
  c2 fusion adds almost nothing on H1, and inserting c2's writes costs .0167 there (19 regressions, 0 gains).
  82.6% of the gap is already present at W1 stage 1, a ranker that leans on catalogue and NP features. (Split
  differently, about 89% of the loss is after the top-500 cut; both are valid. The internal C2 panel is 779 pub,
  536 e180, 113 np, so not like-for-like with H1. The cause of the stage-1 shift is open.)
- Stage 2 destroys correct heads on H1: it keeps 23 of 41 correct stage-1 leaders, against 813 of 885 internally.
  Where truths left the top 25 at c2 fusion (11 cases), 195 of the 200 entering rivals were preferred by c2 alone.
- On H1, the stage-2 wrong winner shares the truth's formula in 106/108 cases; swapping popularity and catalogue
  flags between winner and truth leaves the winner ahead in at least 102/108 (with forward channels held fixed).
  The truth had the higher PubChem popularity in 80/108; COCONUT/LOTUS membership favoured the rival 30 times, the
  truth 3. Hypothesis, not established: the models do not read what distinguishes isomers in a fresh lab's spectra.
- Internal eval is biased by how its truths were selected, not (as far as checked) by spectral leakage: C2/C3 query
  molecules' spectra are withheld from training (`src/casmi/data/splits.py`, `train_excluded_mols.npy`). But the
  public pool contains only COCONUT/LOTUS members and 249/250 np truths are in COCONUT, so catalogue and NP features
  are a shortcut there. In the stage-1 attribution NP-likeness favoured the truth internally (-.97 SD) but the rival
  on H1 (+.24 SD); 0 of 8 displaced H1 truths had an NP-likeness value vs 16 of 17 internally
  (`data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/stage_loss/transfer/stage1_evidence/RESULT.md`).
  Library series and relatives also inflate offline C3. Per-checkpoint split bindings were not audited.
- Working hypothesis (macro, `docs/macro-2026-11-20.md` section 1a): H1 is a lower bracket for hidden
  catalogue-present ranking, not an estimate; the A1 equations put it near .53-.56 (working range .48-.75), well
  below internal .75-.81. Eval gains transfer at roughly .5-.7. The hidden class mix is unknown;
  absent-from-catalogue truths are a smaller lever than present-truth ranking.

## Design principle (user, 2026-11-20)
Beware a stack of components that are each locally decent but far from optimal as a whole; that describes the
served pipeline (retrieval, two LightGBMs over ~140 hand-built features, a frozen writer score added at weight 2,
inserts at a fixed bias). AlphaFold 3 is the reference for the alternative: one network whose architecture
encodes the domain's priors (pair representations, triangle updates, atom/token hierarchy), trained end to end with
objectives chosen so gradients reach every part (auxiliary distogram and confidence heads, diffusion with a
mini-rollout, recycling), instead of separately fit stages. Our notes: `docs/papers/alphafold3.md` (sections 1-10;
weak in places) and full texts under `data/tmp/af3_notes/` (af3_main, af3_si, af2_si). Read the design reasons,
not just the layers. Earlier "one model" plans in this repo are `docs/one.md` and
`docs/history/e2s-design-2026-11-11.md`; judge why they stalled before reusing them.

## Correction (lead, after a red-team): H1 is not hidden-like on acquisition
**Decision: CASMI 2022 (H1) is retired. Do not use it as a gate, a development panel or a target; no further reads.**
H1 is Orbitrap QE-HF at NCE 35/45/65 with no eV values on any scan, half its scans negative mode, 49% of queries
on Na/NH4/formate/Cl adducts, and larger molecules (median 29 heavy atoms; training median 23). The hidden test is
timsTOF at 20/40/60 eV, about 79% [M+H]+, about 230 peaks per scan, close to Enveda-180's acquisition (WRONG: these describe
the visible rehearsal, not the private set; see "the hidden test is unprofiled" below). Internal
e180 C2 has no catalogue shortcut (prior alone .023) yet W1 scores .840 and F .745 there. So H1's .37 mixes
acquisition shift (adduct, polarity, energy, instrument), size and selection, and its cause is open; it is not a
direct estimate of the hidden-set deficit. What carries over from H1: our internal panels are inflated by catalogue
and NP-annotation selection (np C2 prior alone .854, pub .472), and ranking gains must be shown on panels that match
the hidden acquisition (timsTOF, eV, [M+H]+) with chemistry the models have not seen. A stratified H1 read by adduct,
polarity and size is running (lead).

Precedent to know before designing a new model: "omni" (`docs/history/omni-model-2026-11-15.md`, `src/casmi/omni/`)
already built a kinetics emission with a detection floor, per-spectrum nuisance, donor-centred two-way matching and a
separate prior. Its matching gained +.05 sel but it scored .292 vs fwd_readout .308 on W1 rows
(`docs/history/aligned-design-2026-11-16.md`); marked-Poisson emission variants on branch `omni-s` (b03dc03) lost
.036-.061 sel. A column softmax added to a row CE does not remove a structure offset the row CE rewards; centre the
row term on donors (omni `src/casmi/omni/objective.py`). 23,919 training formulas have >=2 measured structures
(90.6% of training molecules), so formula-grouped units with k>=2 are plentiful.

## Measured facts worth carrying
- The information exists in the spectra: with measured reference spectra for every rival, a cosine-sum reader
  reaches .92 on Enveda-180 and .987 on public within-deposit (rivals almost never have references: 301/302,715).
  Caveats: those panels have few rivals (35.5/7.1/2.1 per target), and across collections measured references
  lose a third of near pairs (.344 error vs .014 within); H1 and the hidden set are cross-collection.
  For near isomers it lives in which of two shared fragments is stronger: on 11 public queries the query sides with
  the truth .807 [.650, .927] of the time on such shared-peak intensity orderings (Astra, `data/tmp/toys_20261119/astra/CHALLENGE.md`).
  Our forward model F does not capture this; real intensities do not help F against the rivals that beat the truth.
- Rivals that beat the truth explain more peak intensity only through permissive explanations (multiple cuts,
  H-shifts); restricting to a single exact cut removes their advantage (an association; cause open). That suggests
  explanations need a price.
- Preprocessing drops evidence: c2's 64-peak cap and 118-peak bag quota, and the analog reader's 1% floor, drop
  peaks exclusive to truth or rival on about a third of truth/rival pairs (F, f0 and the inverse model read 128).
  The raw store keeps up to 512 peaks/scan. Yet every test that added peaks back to an existing model was null
  (full-peak c2 graft +.001, judge refit on all peaks +.0004): extra peaks help only a model that can use them.
- c2 reads spectra well in a 2x2 interaction test (.93) but its serving score carries a spectrum-independent
  structure offset (.80). c2 also prefers its own writes over correct catalogue truths.
- Closed (do not re-propose without a new reason): post-hoc readers and residuals over frozen scores (all null or
  negative), source detection, test-time label-shift EM, GeMS/DreaMS as extra columns or data, inverse
  ensembles at stage 2, formula hedging, GNPS-ext, test-set networking. Every one was judged on internal eval only,
  which does not transfer; they are closed as recipes, not as ideas. Not closed: the stage-1 top-500 cut costs .003
  internally but .058 on H1; the one listwise c2 continuation (512 updates on 1,024 bags, a training design solvable
  without reading spectra, confounded by a 118->64 peak change that explains 90% of its -.006) closes that design,
  not discriminative training of c2. Edit search: D25 net -.001, one-edit ceiling about +.006.
  `docs/macro-bets-2026-11-20.md` lists these with evidence.

## Panels and their rules
- Internal eval: 2,750 queries (pub 1,500 / np 250 / e180 1,000), classes C1 (reference spectra exist),
  C2 (structure in catalogue, no references), C3 (structure absent). Use `casmi.metric.grouped_rr` and
  `docs/validation.md` for RR definitions; never write new counting code.
- H1 (CASMI 2022, 154 present targets, `data/splits/panel_policy_fresh.parquet`): sealed; every further read needs
  the lead's approval and a pre-registered prediction.
- Enveda-180 external Zenodo panel (`data/splits/panel_enveda_ext_frozen.parquet`, 110 keys / 109 formulas,
  timsTOF): confirmation only. Embargo its keys and formulas from all new training, including as negatives
  (79 of its 110 keys already appear as negatives in old decoy/F0/c2 tables). Its spectra were filtered to about
  1% of base peak (median 18 peaks vs about 230 in the hidden test).
- Data: never NIST or NIST-derived or proprietary libraries. Allowed sources are listed in `AGENTS.md`.

## Infrastructure
- Repo root checkout is the trunk, branch `main` (it replaced `kinetics-readahead` on 2026-11-20; branch from and
  merge into `main`). Work in your own worktree under `.worktrees/`; data
  lives in the root `data/` (gitignored), use absolute paths. Stores are registered in `docs/data.md`; read it
  before deriving anything.
- One RTX 5090 (32 GB), 24 cores, shared. GPU only through `mlq` (`scripts/e2s/submit.sh`), slices of 15 min or less.
  Bring anything over 15 GPU-min total to the lead with a measured price. The NVML driver mismatch cleared with
  today's reboot; do not force `expandable_segments:False` unless NVML init fails again.
- Record experiments in `ABLATIONS.md` on your branch (predictions before runs, results after). Commit and push
  your branch freely; the lead merges into the trunk. No Co-Authored-By or any self-credit in commits.
- No Kaggle actions of any kind (datasets, kernels, submissions) without the lead's approval. The user has delegated
  that decision to the lead (2026-11-21).
- No timelines or calendar estimates. Rank work by expected final-score gain and compute cost.
- Report to the lead (session 2edac724 since 2026-11-21; earlier 0849a5f4) with `cagents send 2edac724 "..."`: results, decisions you need, and
  disagreements with reasons. Don't send acknowledgements. Other sessions are colleagues, not the user.

## Standard for negative results (lead, after user correction)
"It was tried and lost" never closes an idea. A loss says something in the implementation, objective, data,
evaluation rows or integration was suboptimal. Before setting a direction aside, state what specifically lost
and why (established by measurement, not asserted), what the optimal version would change, and the cheapest test
of that. Apply this to your own runs too: a null or negative read ends with a diagnosis, not a verdict.

## Correction (omni2, from archived reads): omni did not lose
The ".292 vs fwd_readout .308" comparison used a different, stronger reference. Against its own reference (kin) on
identical W1 same-formula rows omni-full2 is +.046 [90% CI .035, .057] (`data/e2s/omni/w1/report_omni-full2_kin.json`);
fwd_readout's learned readout adds +.062 over fwd_ll, so omni ~= fwd_readout. On bench v3 e180 C2: omni .741,
fwd_readout .744, stage 1 .743, c2 q .732, stage 2 .838, stage 2 + q .861; omni + 2*c2 q z-sum .817. The forward
and inverse channels are strongly complementary; the stage 1 -> stage 2 gap is not yet explained.

## Forensics of past "losses" (lead subagent, data/tmp/forensics_20261120/RESULT.md; red-teamed)
- Three of four recorded losses mostly lost the comparison, not the idea. omni: wrong reference (above).
  Old "one judge": the head stayed at rank-corr .95 with raw c2 q and *replaced* the .510 order; raw q through the
  same reader loses -.356 and a decoy placebo loses as much. A judge over independent evidence was never run.
- F vs c2 q (.28/.32/.75 vs .66/.51/.73) compared a likelihood with q = PMI + structure prior. PMI alone is
  .106/.129/.568. With the same prior and fitting freedom, raw F - c2 is np +.006 +- .028, pub +.034 +- .015,
  e180 -.036 +- .018.
- Lower held-out NLL never improved ranking (kinetics, Poisson builds, d512, omni-all). Measured ranking gains came
  from discriminative stages: donor-centred matching (+.04 to +.05), fwd_readout (+.05 to +.07 over fwd_ll).
- omni-s Poisson loss is real under likelihood-only training; untested causes: uniform peak weighting (kinetics
  weights by sqrt-intensity share) and a fixed share = intensity link. Its absent-ion compensator hurt as an add-on.
- Rules that follow: read every scorer against a same-information reference, standalone and then fused, never as a
  replacement; keep likelihood and prior as separate terms; get gains from a discriminative objective; archive
  checkpoints and per-row reads for every arm (the 11-18 cleanup deleted all omni checkpoints).

## CPU priority (lead, 2026-11-20)
ananicy-cpp on this machine gives every `bash` process nice -4 (type Doc-View), and children inherit it, so
`nice -n 10 cmd` from an agent shell runs at nice 6 and worker pools have been running *above* normal priority.
Launch CPU work at an absolute priority: `nice -n $((10 - $(nice))) cmd` or `renice -n 10 -p <pid>` right after
start (workers inherit from the parent at fork); keep at most 8 workers per agent.

## Correction (codex-hidden, data/tmp/hidden_20261120/RESULT.md): the hidden test is unprofiled
The local Kaggle `test.parquet` (400 bags, 1,213 scans) is the visible rehearsal: every scan exactly matches an
Enveda-180 training record (adduct, precursor, peaks, intensities). Every "hidden test" acquisition fact in these
briefs (timsTOF 20/40/60 eV, ~79% [M+H]+, ~230 peaks, 18.6% negative-mode scans) describes that rehearsal, i.e.
Enveda-180 synthetic chemistry (median Ertl -1.5, 0% COCONUT/LOTUS), not the private set. The private set's
acquisition and chemistry are unknown; the public board (133 molecules) is the only direct evidence about it.
Consequences: neither held panel is known to match the hidden set; keep reading both (enveda-series for Enveda-like
acquisition, np-series for NP chemistry transfer) plus v3 by source/class, and do not weight them numerically.
Polarity: on v3 e180 C2 the .510 order scores .797 on negative-only bags vs .860 positive-only (-.039 after
matching scan counts); 6.75% of rehearsal bags are negative-only and 24.25% mixed.

## GPU job hygiene (lead, after ~40 GPU-min lost today to avoidable failures)
- Persist raw model outputs immediately after the GPU work, before any post-processing; post-process on CPU.
- Stage host-side inputs outside the lease; a GPU job should start computing within seconds.
- Exercise the full job path (including the final write) on a tiny real input on CPU before queuing.
- Checkpoint at least every 5 minutes of training so a killed slice keeps its progress.

## GPU sharing (lead)
The GPU runs one mlq job at a time only because every job declares `--max-parallel-runs 1`. A job whose peak GPU
memory is under ~12 GB, or that is host-bound (reads, scoring, small models), should declare
`--max-parallel-runs 2` (or 3 if under ~8 GB) so it can share the 5090 with another such job. Keep 1 for large
training runs that saturate the GPU (judge base) and for timing benchmarks.

## Aim (user, restated)
The goal is the model that gets as close to 100% on the board as possible, not the next +.01-.05. The spectra carry
the information (references reach ~.9) and some truths are absent from every catalogue. Judge designs by whether
they can approach that ceiling, not by whether they beat .510 next week; incremental board-transfer arithmetic is a
tool for choosing submissions, not for choosing research directions.

## Approach-level critiques (2026-11-20 evening): what changes
Two independent critiques: `docs/briefs/2026-11-20/macro-1.md` and `data/tmp/critic_20261120/critique.md`. Read both.
They agree on four points, and the lead adopts them:
1. **Measurement first.** No architecture comparison means anything while incumbents trained on the panel spectra
   (clean kin2 .78 vs leaky stage 2 .96 on the Enveda block), and stacking fitted on in-sample component scores trusts
   memorising parts (c2 AUC .989 in-sample vs .827 held out). bench's guard-clean refit is the critical path. The end
   state is K-fold by scaffold cluster, with out-of-fold scores from every component and fusion fitted only on OOF
   scores.
2. **Train on the decision you serve.** Every scorer line trains on lists unlike the served ones (judge 48 rows vs
   about 5,400; dc2 .93 on its own lists vs .47 on bench). A shared served-roster object is being built
   (`.worktrees/roster`): full same-formula pools with no top-500 cut, plus writes, identical for train and test, with
   in-sample/OOF provenance. Lines should sample negatives from it, re-mined from their own mistakes, instead of
   keeping private rosters.
3. **Keep prior and evidence apart.** The evidence score should carry no per-structure offset (donor-centred or
   forward-shaped). The population prior, including P(absent), is a small separate term. Its weight is set on
   test-like data and by board probes, never learned jointly from selection-biased panels.
4. **Use the board to measure the hidden population** (C1 share, absent share, failure share, prior strength), not
   to pick among variants.
They disagree on omni. The macro critic would stop omni-scale (omni + c2 .817 vs stage 2 .838); the independent critic
would fold omni in as an auxiliary or teacher. The lead keeps omni as a candidate evidence trunk: that stage 2 is
leaky, omni wins on every C3 row set, and its gain came from donor-centred discriminative matching, which both
critiques endorse. omni-scale is redirected from steps and width to served-roster hard negatives on full spectra.
Library matching is now a line of its own (`.worktrees/libmatch`): the board fit puts about a quarter of hidden-public
truths in C1, where references read at only .61 against a .98 ceiling.
Agree shared interfaces (roster schema, OOF folds, panel joins) directly with the owning agent. Copy the lead on
decisions, but don't route every exchange through the lead.

## CPU priority: GPU host work above CPU-only work
GPU jobs have starved under load (omni2's slice was killed for GPU idle at load 77-88), because CPU-only prep runs at
the same nice level as GPU jobs' host threads. From now on: CPU-only jobs (prep, builds, CPU reads, sweeps) run at
nice 19, via `nice -n $((19 - $(nice)))`. Processes inside an mlq GPU lease stay at nice 10 and must not lower their
own CPUWeight. Keep total casmi CPU-only workers to about 12 across all agents while a GPU lease is active: about 4
per agent unless the lead approves more. The lead reniced running pools to 19 on 2026-11-20 16:11.

## Negative-eligibility regimes (agreed with bench)
- **Strict, `HELD_EXCLUDE`:** held structures are excluded as negatives as well as their scans. All clean incumbents use
  this regime: staged inverse, the rebuilt W1 LightGBM, guarded F and guarded c2. Any comparison against them trains
  the new learner under `HELD_EXCLUDE` too.
- **Competition, the roster's default:** held structures are eligible as negatives (structures only; their scans and
  analogues stay withheld). Hidden truths are always eligible in reality. Use it for models meant for submission, and
  report it as a separate regime.
- Don't assume the RR direction from decoy eligibility alone: changing negatives also moves rivals and shared
  representations. Every read states its regime. Archived incumbents (W1/.510, served c2) are labelled exposed.

## CPU priority, corrected (omni2's finding)
Under `systemd-run --user --scope` the `nice -n $((19 - $(nice)))` form doesn't hold: jobs were observed at nice 15 or
-4, probably because ananicy-cpp re-applies niceness. For CPU-only jobs use the scope's cgroup instead:
`systemd-run --user --scope -p CPUWeight=idle -p IOWeight=1 -p MemoryMax=<predicted peak + margin> -p MemorySwapMax=0 ...`
(cpu.idle, which renicing can't undo). GPU-lease jobs keep the default CPUWeight. The worker limit is unchanged.

## Target architecture (lead, from data/tmp/architect_20261121/ARCHITECTURE.md; a working target, not settled)
- One served roster per query (catalogue across formulas, edit products, library-only rows, runtime c2 writes), scored by a
  cascade: inverse two-tower over all rows -> inverse cross head -> top-K2 rows get omni (with priced explanation), c2 PMI,
  libmatch, and F only if it earns a place.
- Decision: evidence score with no per-structure offset + beta * log prior + a term for absent truths; softmax per query,
  merge rows by metric key, submit the top 25. beta and the absent share come from board probes. Sorting a calibrated
  posterior is the expected-MRR optimum, so fixed 2*q weights, insert biases and slot quotas are to be retired, not tuned.
- c2 enters the score as PMI only; its memorised structure prior may act only on the proposal side.
- Measured risk: on the exposed inverse, generated-origin truths survive a top-1000 cut at .930 vs .986 for catalogue
  truths. Generated truths are where absent truths live, so the cascade's first stage must be trained for recall on
  served rosters with generated rows (never with a prior in the cut: the H1 trap). Guarded recall is read from bench's
  all-row panel inverse scores.
- Never train with served c2 writes as negatives (they are in-sample and teach "looks generated = wrong"). Use edit
  products, catalogue rows and simulated absent-truth bags so a row's origin carries no label.
- T4 budget: full scoring of every row breaks 9 h (CPU fragment enumeration first). The cascade, shipped
  spectrum-independent artefacts, fp16 and a watchdog bring it to about 1.5-5 h depending on K2. Almost all rates are
  projected from the 5090; a T4 timing kernel is needed early. Packaging may hit Kaggle's 200 GB private cap.

## Hidden-board loss budget (lead, from data/tmp/budget_20261121/BUDGET.md; intervals 10-90%)
- Headroom left over .510 with today's mechanisms: about .19 [.14, .24].
- Shares: C1 (own reference) .22 [.12, .31]; C2 (catalogue, no reference) .55 [.38, .69]; absent .19 [.09, .34];
  formula/adduct/input failures about .04. About a third of hidden queries score roughly zero.
- Hidden truths are lost outright, not demoted: the board's W1 top-1/MRR ratio (.862) matches the eval-predicted .869;
  a CASMI-2022-shaped demotion is 2-3.5 SD away. So present-truth effort goes to truths outside the 25 (recall, no hard
  cut, cross-lab-robust scoring), not to reordering ranks 2-5.
- C2 lost past 25 is the largest lever in expectation (.058 [.015, .11]), but its recoverability is unmeasured.
- The C1 share rests on one anchor (October libonly .151): without it C1 = 0 [0, .19]. rows_library decides libmatch's
  priority.
- Measurements that narrow it most:
  1. where present truths are lost on guard-clean held panels (cut at 500, ranks 26-500, wrong formula), from bench's
     clean rows;
  2. rows_library;
  3. rows_not_pubchem + np_head + the stack on familiar vs series-absent absent panels.
- Correction to the target-architecture note: omni-full's A1 readout numbers are retracted (missing-PMI leak); the clean
  Enveda-block readout A2e (omni + explicit prior + library + formula, no c2) reads .947 vs omni-kin2 .795 and leaky
  stage 2 .956; arms that split it are queued.

## Judge reads novel series better; the inverse reads familiar ones (judge, ABLATIONS 4046253; strict, series-guard v2)
Judge v2 base R2 misses its registration overall (.275 vs .39; judge - inverse -.069 [-.100, -.039]), but the gap is
graded by the truth's nearest training-owner Tanimoto: <.4 +.069 [-.034, +.170]; .4-.6 +.007; .6-.8 -.091; >=.8 -.106.
Judge's own RR falls as the neighbour nears while the inverse's holds, so the inverse (and omni's donor-centred matching)
carry a near-series channel judge lacks; origin adds little within a band. Since hidden truths are likely less familiar
than eval's, judge is a candidate reader for novel series, read as a fusion member by band before any new judge arm.

## Data: allowed labelled spectra are used up (lead, from data/tmp/dataidea_20261121/IDEAS.md)
- New keys by InChIKey-14 over the corpus: MassSpecGym v1.5 232 (99.6% covered), full MoNA export 886 (1.158M of its
  1.317M records are Enveda-180's deposit), MassBank-ext 146, GNPS-NIST14-MATCHES ~5, HMDB 1. Negative mode (27%),
  other adducts and multiple energies are already in training.
- Unused: MULTIPLEX (140k synthetic structures, multi-label), GeMS (unlabelled), 341k dimer spectra (Enveda chemistry),
  Zenodo CCS/isotope/RT (not in test input: auxiliary targets only).
- 30,947 same-(molecule, adduct) groups exist across collections; no objective uses them yet.
- NP on timsTOF is nearly empty (300 of 270k molecules); 16,985 NP molecules have QTOF spectra (QTOF is closest to
  timsTOF, cosine .80 vs Orbitrap .58; "test-like" is a hypothesis).
- Enveda-180 is mostly series-isolated at Tanimoto >= .7 (64% have no neighbour); dense series are in spectraverse.
- So gains now come from how data is selected, weighted and paired: membership-neutral weighting (truth's catalogue/NP
  membership and popularity matched to its rivals), cross-collection contrastive pairs, acquisition-matched
  leave-one-collection-out panels.

## From the agy ideation triage (data/tmp/ideation_20261121/TRIAGE.md)
- Robustness to the unknown hidden acquisition (detection floor, peak density) is unmeasured: omni2 runs serve-time floor
  and peak-cap reads on held panels; if sensitive, omni-scale adds floor/peak-dropout augmentation.
- The decision layer must integrate over the probe posteriors of the population parameters (absent mass, prior weight)
  rather than plug in point estimates, and report worst-case regret across them.
- Writer: rank crossover products with writer A (true join .74) before drawing.
- Open, unowned, lower value: shift-localized analog evidence (transport's follow-up; hidden anchor coverage ~14%),
  inverse tower initialised from the DreaMS SSL checkpoint.

## Host resources are part of make-fast (lead, after a swap storm; this overrides earlier per-job cap advice)
What happened: omni-scale's `mine store` grew past 20 GB twice under a 20 GB cap while the machine had ~14 GB free, so
it pushed everyone else into 25 GB of swap before its own cap fired. Our MemoryMax caps summed to ~160 GB on a 60 GB
machine. Bench's critical-path staging read ~200x the bytes it needed (readahead on zstd-compressed btrfs plus reclaim)
and ran at <1 core. We optimised GPU seconds while host memory and I/O were broken, and that cost more wall time than
all the GPU tuning saved.
Rules:
1. Memory is a shared budget. Before launching any job capped above 4 GB, check `MemAvailable` and the sum of live caps
   (`cat /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/*/memory.max`). Cap at
   min(measured peak + 20%, MemAvailable - 6 GB). Default per CPU job: 6 GB.
2. A CPU job that needs more than ~8 GB is a design bug until shown otherwise: stream, chunk, or memory-map instead of
   materialising. Don't raise a cap to get past an OOM: find what grows (memory.stat anon vs file) and fix it.
3. A job that OOMs or swaps doesn't relaunch unchanged.
4. Make-fast reports host cost beside GPU cost: peak anon memory, physical bytes read and written against the minimum
   the job needs, and CPU-s. Random access into stores on compressed btrfs must be sorted or marked random-access.
5. Make-fast starts from the measured whole-machine bottleneck (memory pressure, I/O, CPU, queue), not from the
   component that is easiest to profile.

## Architecture test result: evidence + a separately set prior does not match the trees (omni-full, interim; strict)
On bench v3 dev against stage2_q: free trees over evidence and prior inputs -.004 [-.014, +.005]; two additive terms
fitted jointly -.023; evidence plus a standalone prior with one weight -.066 (log popularity -.097). The useful prior is
learned against what evidence leaves unexplained, and the evidence x prior interaction is worth ~.02 (e180 C2, where the
prior alone is uninformative: a tie-break among spectrally close rivals, not selection learning). On the clean Enveda
block the interaction is also +.036 [+.018, +.057]. So the target architecture's decision layer is a learned joint
readout over evidence and a few explicit prior inputs, not evidence + beta * log prior; board probes calibrate it rather
than set beta. Membership/popularity-balanced weighting (dataidea #1) is closed for now: -.014 overall on dev, +.000 on
the clean block (125 of 128 truths unannotated); it moves rankings only where rivals are dense in annotated compounds.

## I/O baseline: check any I/O estimate against the hardware (lead, 2026-11-21)

`data/` sits on a Crucial T705 (Gen5 NVMe, btrfs zstd:3). The machine has 24 cores. Measured under normal contention with
`scripts/host/readbench.py` on the 747 GB molecule cache:
- parallel 8 MB preads, 16-24 threads: 2.9-3.0 GiB/s logical (after decompression);
- one thread: 0.38 GiB/s.

So reading the whole cache takes about 4-5 min. An estimate in hours, or a measured rate in MB/s, means the access
pattern is wrong: small synchronous reads, each decompressing a whole 128 KB extent at queue depth 1, or a weight of 1
held for hours. Before you quote an I/O cost, compare it with these figures. For gathers, coalesce sorted byte ranges
into 4-16 MB requests, read with a thread pool (os.preadv releases the GIL), and drop pages behind you with
posix_fadvise(DONTNEED). Prefer a short burst at default IOWeight to hours at IOWeight=1.

Two loader findings from omni2 (2026-11-21, commits 98bf9b5 and 78ff617 on omni2) that apply to every line:
- One `madvise(WILLNEED)` over a long span reads only about the read-ahead window and silently drops the rest. On a
  cold 32 MiB span, one call left 3-12% of it resident; issuing it in 256 KiB pieces left 100%. The pages that weren't
  read then fault in one by one (about 20 KB per I/O at about 3k IOPS). Use `casmi.cache.page_spans`, which cuts spans
  into 256 KiB pieces.
- Don't use a DataLoader for large padded batches. Allocating, copying to shm and copying again to pin costs about 40x
  the collation, and the batches waiting in shm are invisible to rss, which caused the OOMs. Use `casmi.batchring`
  instead: fixed pinned shared slots that workers collate into in place.
Result: omni's W1 read went from 215 s (182 s of it waiting on the loader) to 44 s (4 s waiting) under host load 95-115.

## The board is NP/pub-like, and on NP our gains over the inverse come from the prior and c2 (lead, 2026-11-21)

- **Board:**
  - np_head read .390, so F = .765. The e180-like share is .14 [.08, .23] (CORRECTED from ~.03: the first rule
    ignored that np_head's credit share depends on truth status; kaggle ABLATIONS 8bfad7a).
  - rows_not_pubchem read .063.
  - The hidden board is mostly NP/pub-like. Enveda-like queries are a minority of about .14: weight Enveda results
    accordingly, don't ignore them.
  - Details: kaggle's ABLATIONS entry; the joint (a, RR_a, RR_p) posterior is pending there.
- **NP C2, bench v3 dev, strict, out of fold** (omni-full ABLATIONS 9adaba1). The stack reads .891 (S2o-lm+2q). Building it
  up one group at a time:
  - inverse + formula .672;
  - + fwd/omni +.001;
  - + analogue/libmatch +.024;
  - + PRIOR +.160 raw (+.097 with 2q).
  - PRIOR and c2 together make up .19-.22 of the .891. Neither is guard-clean: PRIOR has COCONUT selection (249/250), and c2
    trained on the panel structures.
  - About .70 is the believable upper bound for clean channels. Even that inherits stage 1's prior-reading top-500 cut.
  - On e180, by contrast, fwd/omni add +.233.
- **Bench's clean inverse alone:** .51 on NP dev and .84 on Enveda dev, flat across familiarity bands. The board's implied
  present-truth RR is about .53-.56.
- **Failure mechanism on present truths** (omni-full anatomy 871f633): a measured rival beats an unmeasured truth through
  the analogue channel, because the rival matches its own reference. A library rival triples NP's failure rate (.10 to .34).
- **Consequences:**
  - The NP series panel is the development target.
  - The open lever for the board is spectral reading on sparse NP/pub spectra, which today adds nothing over the inverse on
    NP.
  - The prior and c2 gains on internal panels should be treated as non-transferring until a guard-clean panel shows
    otherwise.

## The NP panel carries a precursor-precision recall cap (the board's is unknown) (lead, 2026-11-21)

72 np-series truths (49 in dev) fall outside the 10 ppm window because their public-library spectra (riken, gnps, mona,
massbank) report precursor m/z to 1-2 decimals: 87% of their scans, against 38% of in-window bags. Under 500 Da that is
10-25 ppm, and the bag median takes the rounded majority. The local Kaggle test file has 4-decimal precursors (379 of 400
molecules), but that file is the Enveda-180 rehearsal copy, not the private set (correction, same day), so whether the
board shares this cap is unknown. Report every NP-series number on all bags and on in-window bags; arm comparisons are
mostly unaffected. Source: the recall line's ABLATIONS amendment.

The other recall results:
- Catalogue recall is cost-only: A0@1k is .997 on Enveda, and .986 on NP given the window.
- Generated-truth reach on pub is worth about .002 on the board.
- The e180/pub C3 gap between "in pool" and "scored by stage 1" was a measurement artefact: c2's writes carry no stage-1
  score.

Posterior over the hidden population (kaggle ABLATIONS 8bfad7a), untied | tied deficits:
- absent share .27 [.12, .47] | .20 [.13, .30];
- RR_absent .24 | .32;
- RR_present .62 [.48, .81] | .56 [.48, .63].
Robust to the tying: the e180 share (.14), the present-truth deficit of about 30% against eval, and the floor
predictive. The absent-vs-present split depends on the tying. The pub/np split isn't identified.

## Generated rows bury NP truths under any provenance-blind spectral score; rank them with non-spectral features (lead, 2026-11-21; corrected after recall's review)

"Generated" means reached by generation, not uncatalogued: a row can be both known (in PubChem, COCONUT, LOTUS or the
library) and an edit product. The fair contrast is the truth's rank among known rows against all rows. On today's roster
(provenance b6612a58, edits d3bcd99ef80a), on a 20 + 20 bag CPU sample:
- A0: np @100 .90 among known rows against .45 among all rows, and @500 .95 against .70. 96% of the outranking rows are
  edit products, mostly not from the truth's own seed; one bag fell from rank 8 to 7,078. Enveda is unaffected.
- W1's own inverse score (inv_mean) dilutes as much: np C2 @100 .876 against .469, @500 .965 against .761; pub C2 @25
  .817 against .481. So the dilution belongs to spectral scores in general, not to A0.
- W1's stage-1 ranker over the same rows costs at most .025 @25 (np C1), .054 @1 (e180 C2), and at most .004 from @100
  on. Its non-spectral features (membership flags, prior counts, formula and route features) fix the dilution; which of
  them does the work isn't separated.
- A0's loss sits mostly with truths that are themselves edit products (11 of 19 np): @100 .27 among all rows against
  1.0 among known rows.

So:
- Never rank generated and known rows together under a spectral score alone. The design with direct evidence is to feed
  the spectral score (A0 or an inverse) into a W1-style ranker with provenance and prior features. A separately budgeted
  generated channel is safe for known truths by construction, but costs generated reach, and its budget is unmeasured.
- Any recall or held-panel read on roster v2 must say which pool it ranks over and report known-only and all rows
  separately. omni-full's inverse halves on NP between the two: .30-.34 on catalogued keys against .13-.16 on all keys,
  where generated rows are 88% of the truth formula's keys.
Source: recall ABLATIONS amendment 4 (corrected in 3c04744; scripts/recall/w1_gen_dilution.py), omni-full npspec
catalogue_scope.

## omni is weak on NP chemistry, not on NP acquisition; split np reads by truth multiplicity (lead, 2026-11-21)

The np panel (enveda-np-examples) is Enveda timsTOF, the same lab and instrument as e180. On bench v3 dev C2 with strict
HELD_EXCLUDE, untrained omni reads .28 on np against .77 on e180, and e180 reweighted to np's collision-energy, mode and
peak profile still reads .74-.75. So acquisition is not the lever. (CORRECTED for the inverse, lead 2026-11-21: bench's within-truth swap on 76
bench v3 np bags gives f844f216 .218 on enveda-np-examples timsTOF against .333 on QTOF spectra of the same truths,
+.115 [.045, .186], with source, spectra and domain token bundled; inverse2 is separating the domain token. The omni
statement stands as measured.) Nearest-neighbour coverage isn't either: np and pub
truths have closer Morgan neighbours among omni's training members than e180's truths do (.70-.72 against .64), and
omni's score is flat in that similarity. The e180 family is synthetic (median RDKit NP-likeness -1.49, against 1.51 on
np), and with both in the model, omni's score falls with NP-likeness (-.085 [-.11, -.06]). Whether that is training
composition or architecture is open; omni-full's CPU test crosses held members by e180 flag and NP-likeness at matched
exposure. Within pub: orbitrap .33, qtof .24.
RESOLVED (omni-full 10c5d13, corrected by its follow-up the same day): np "multi-truth" bags have one truth molecule
present in the pool as several tautomer spellings (keto/enol, amide/imidic acid, quinoid) with distinct standard
InChIKeys. Both our metric_key and the official scorer (canonicalize_smiles_to_ik14, RDKit TautomerEnumerator +
InChIKey14 at the scorer's pinned RDKit 2026.03.3) merge every spelling to the one key in 60/60 np C2 and 110/110 pub C2
multi-drawing bags. The scorer credits the first guess whose canonical key matches, so for a submission deduplicated by
key, the key's slot is its best-ranked spelling. Best-of-drawings is therefore the correct metric, and panels keep it.
RECONCILED (lead, 2026-11-21; data/tmp/audit_merge_20261121/MERGED.md and recon/). On bench v3 np C2's shortlist,
truth keys carry 2.65 drawings (1.35 catalogue, 1.31 uncatalogued, mostly guided products) against about 1.04 for
catalogued rivals (1.012 catalogue). So most of the extra drawings are pipeline-generated, not database content. But:
- In the served ranker, dropping every uncatalogued drawing of catalogued keys moves C1/C2 RR by .0000 in every np and
  pub cell. Its whole best-of-drawings effect on np C2 (.881 against .854) comes from extra catalogue drawings (30% of
  np C2 truths have two or more, against 0.5% of rivals). Formula retrieval brings those back on the board too, though
  the size depends on how well studied the truth is, and the np panel selects for well-studied truths.
- In C3, every truth drawing is generated, and keeping one arbitrary drawing costs np C3 −.107 and pub C3 −.044.
- Provenance-blind spectral scores do pick up the generated drawings: omni np C2 .276 falls to .253 without them, and
  fwd_ll .216 to .175. Standalone np spectral reads are inflated by about .02-.06; read them on catalogue rows too.
- The real risk is the route features. guided_routes and n_routes follow the rank of the stage 1 that seeds guided
  generation, for rivals too. That seeding is out of fold, but folded by query, not family, and it has the truth in
  its top 5 for np C2 .94, pub C2 .86 and e180 C2 .92. The board's stage 1 won't match that, so part of the route signal
  moves to rivals there. The ranker line is reading S2o-nbL without the route features by stratum.
- The as-issued read is metric-correct (omni np C2 .276, served S2o-nbL+2q .898). The canonical-drawing read (.231,
  .871) is a pessimistic bound for truths with one spelling. Report both.
- Never split np by "truth count". About .085 of omni's np number comes from extra chances across spellings.
- Known metric caveat: metric_key strips stereo before tautomer canonicalisation and the official scorer doesn't; on
  these bags it changes nothing.
Also from prior2: on this slice the static prior alone reads .836 (popularity) and .848 (NP-first) against .259/.089 for
the strict inverse, so bench v3 np is prior-inflated while NP-series is inverse-easy. Neither NP panel stands for the
board (the prior-only probe reads .119 at obscurity 1).

## The desktop must stay responsive: all agent work runs in agents.slice, with sized worker pools (lead, 2026-11-21)

The user's machine froze repeatedly on 11-21: load 90-150 on 24 CPUs, 15 GB in swap, kswapd busy, and memory and I/O
stalls. Every job and agent session was its own unit in app.slice beside the user's terminal and browser, each with
equal CPU weight, so about 40 of ours left the desktop roughly 1/40 of the machine. Agent shells also run at niceness
-4, which their children inherit. Rules from now on:
- **Slice.** ~/.config/systemd/user/agents.slice caps all agent work together: CPUWeight 20, IOWeight 20,
  MemoryHigh 42G, MemoryMax 48G, MemorySwapMax 6G. Unnamed `systemd-run --user` scopes and services (run-*) and new
  cagents sessions land there automatically. A NAMED unit (`--unit=foo`) does not: pass `--slice=agents.slice` with it.
  mlqd runs at CPUWeight 20 and IOWeight 20. Never launch bulk work outside these.
- **Worker pools are a share, not the machine.** Never size a pool to os.cpu_count(). Six to ten lines run at once on 24
  CPUs, so a line's bulk CPU job defaults to 4 workers, at most 8. Ask the lead before going above 8.
- **Niceness.** Launch bulk CPU jobs at niceness 0 or higher (systemd-run does this; from an agent shell use
  `nice -n 4` or more). Use Nice=10-19 for work nobody is waiting on.
- **Memory.** The per-job cap and the 8 GB design line stand. The slice's MemoryHigh means a job over budget gets
  throttled, and the whole slice slows. Fix the design rather than raise the cap.
- **CPU is a cost, like GPU.** Price bulk CPU work in CPU-s before running it, as you do GPU-min. If a job is 10x its
  price, stop it and find out why. The writer did this with tautomer enumeration.

## Release models train on all allowed data; the evaluation guards are for development only (lead, 2026-11-21)

An independent audit of training data measured what the evaluation guards (series guard v2 plus the whole-source
guard, src/casmi/data/held_panels.py:128-186) remove from training: 18.7% of all scans, but 51.4% of scans with
NP-likeness above 1 against 5.1% below -1, 39% of RIKEN and 34% of QTOF, and 32% of NP-like molecules. NP chemistry
sits in dense series, so a Tanimoto .70 neighbourhood around 3,294 panel truths catches a third of it. The 250
Enveda-NP molecules, the only NP timsTOF data, are evaluation-only. Consistent with lost data, the clean inverse refit
trails split-only inv_v3 by -.065 [-.112, -.021] on matched NP but ties it on e180 (-.003 [-.025, +.020]); recipe
differences confound this.
Rule: guards define development, selection and panel reads. Every model that ships is refit with the same recipe and
step count on all allowed data: panel truths, eval and confirmation keys, and the np-examples. The same holds for
masks that block evaluation-shortlist rows from training negatives (e2s/kgroups competitor mask). Held keys are not
board molecules, so including them is legitimate for release. A line that ships a model states which data its release
fit used.
Also from the audit: about 15% of NP-like public spectra (26% of RIKEN) are below half explained by any subformula of
their labelled molecule, against 0% for Enveda-180. NP-series queries whose best spectrum is below .8 explained hold
about 30% of omni's outright losses. Part of "NP truths lose to unrelated structures" is label or calibration noise.
14.5% of NP-like spectra are exact copies (MoNA 34%, MS-DIAL 50%). The 20 ppm precursor filter drops 7.3% of NP-like
spectra, mostly correct records with rounded precursors.

## No board proxy: report every read by stratum, with NP-database membership as a standing stratum (lead, 2026-11-21; from bench's NP-gap result, data/tmp/np_gap_20261121)
Bench reconciled NP-series (.508) against bench v3 np (.259), both using the clean inverse f844f216:
- Catalogue coverage isn't the cause. Every IsomerStore representative for the 113 bench bags is scored. Under the same
  one-representative convention, bench falls to .214 (its multi-drawing bonus is +.043 [.014, .077], real board credit).
- Reweighting series to bench's roster widths gives .474; adding fitted-formula status gives .467; adding truth
  NP-database membership gives .318 (all 113 bags covered, source effective size 557). Membership, not instrument or width,
  carries most of the difficulty.
- NP-series timsTOF is all Enveda-180 (.803 on 225 bags; 1 of 225 is an NP-database member). No series bag comes from
  bench's enveda-np-examples deposit, so instrument plus NP membership can't be reweighted credibly.
So no panel or reweighting is a board proxy, and with the private mix unknown, no single mixed number is honest. Every model
read reports separately: bench v3 np (NP-database-member timsTOF), Enveda-180, pub, and NP-series QTOF where relevant,
each with the NP-member flag as a stratum. Best-of-spellings stays the primary read and the one-representative read
the bound beside it. A decision that wins on one stratum and loses on another goes to the lead with both numbers.

## Metric keys: use the indexed store, in batches (lead, 2026-11-21; keyfast merged d290177)
`chem.metric_keys(smiles, workers)` is the single entry point: one indexed store (data/cache/rdkit-2026.03.3/
metric_keys_s14) keyed by the exact input string, with b"" meaning no key. Warm lookups are 20-30x cheaper (100k keys
0.5 s / 0.22 CPU-s, from 10.2 s), and keys are bit-identical to `metric_key` (0 mismatches over 35M migrated rows).
Never loop `metric_key` per row over many structures. `candidates.KEY_CACHE` and `_keys` are gone (the old cache is
`candidates.LEGACY_KEY_CACHE`, read-only and frozen), so a branch using them must switch when it merges main. A new key
still costs about 0.6 ms per tautomer, dominated by molecules near RDKit's 1000-tautomer limit.

## Compiles must hit the persistent cache: static shapes in size classes, never fitted exactly (omni2, 2026-11-21)
Inductor's FX graph and AOTAutograd caches are on, persistent and shared (`TORCHINDUCTOR_CACHE_DIR`, which snap_submit
sets to /var/tmp/torchinductor_marvin). They are keyed by graph content; snapshot paths, hash seeds and the entry point
(`-m` or imported) don't move a key. Reads still compiled cold at 98-162 s a network, because every static capacity
was fitted to its dataset exactly and the widest match window (`hits`) was baked into the graph as an int. Each new
table was a new graph and a new key. Measured on omni-kin2 over enveda-s1 (jobs 22557-22570): cold 114 s at 8 compile
threads (162 s at 2), warm 28-41 s, 3/3 FX and AOTAutograd hits. Warm remainder: Dynamo tracing 10-13 s (never cached),
graph loads 3 s, a Triton re-benchmark of 11 s that the autotune cache does not yet skip. Training plans already
snapped (f865d92: a warm start 69 s against 265-391 s cold).
Rules:
1. A static shape's capacity is `kpack.size_class(fitted, SIZE_BITS[dim])` (and `canonical` for a whole shape), never
   the fitted value, and never a Python int that varies with the data. Training plans, QueryLayout, ktrain.Reader,
   `hits` and lattice caps do this as of f6950de. A new static dimension gets a SIZE_BITS entry.
2. Before claiming a compile is cold for a reason outside the key, run it twice in fresh processes and read the second
   run's `compile` record (a read's JSON; `omni.train.compile_record`): `fxgraph_cache_hit` against `_miss`.
   A miss on the repeat means something in the graph varies; find it (`TORCH_LOGS=recompiles,graph_breaks`, or the
   keys' "cache hash details" at DEBUG). Don't add process-level workarounds.
3. Jobs that should share graphs (arms of one fine-tune, reads of several tables) must produce identical shape tuples.
   Check that on CPU (diff `plan.comb_shapes` or `QueryLayout(...).shapes`) before pricing them as warm.
4. Cold compile time scales with `--compile-threads` (2 by default): 8 threads saved 48 s per cold read compile for
   +0.3 GiB host memory. Training compiles' memory at 8 is unmeasured; measure it before raising a training job's.
5. The cache is LRU-pruned to 48 GiB (`casmi.compile_cache`, 3c4cb7a: entries used in the last 24 h are never pruned).
   Every process that imports `casmi` stamps the entries it uses; at most once every 6 h, one of them starts the prune
   detached at idle priority, and its report is in `<cache>/.pruned`. Don't delete cache files by hand. A tool that
   compiles without importing `casmi` must call `casmi.compile_cache.track()`, or the prune will take its warm graphs
   by creation date.

## omni reads at fp16 or fp32, never bf16 (lead, 2026-11-21; omni2's fp16-gate arbitration)
bf16 reads are deterministic for fixed code and batch shapes: a same-day bf16 re-read of W1 matched its first read
to a median 2.4e-7. They shift with any change to code or layout, though. Two bf16 reads of omni-kin2 on the
128-query enveda-s1 panel, 11-20 and 11-21, with size-classed read shapes and a merge in between, disagree by .0066
MRR@25 (7 queries), which is above our decision bars. fp16 sits about 9x closer to fp32 (score |diff| median .0008
against bf16's .0074, p99 .007 against .059), and kaggle's 982efda fp16 read matches fp32 on every query (mlq 22577).
Rules:
1. Omni dev, panel and reference reads use fp16 (the serving precision, the default since 3894180) or fp32 (the
   arbiter). Never bf16.
2. Every omni read made before b598b23 (11-20 21:49), and every `auto` read from then until 3894180 (11-21 10:38),
   is bf16. Its JSON has no "precision" field, or says bfloat16. Don't use one as a gate reference or a parity
   baseline; re-read it at fp16 or fp32. The omni128 qualification reference now is
   data/e2s/omni/enveda-s1/scores/omni-kin2-fp32now_channels.parquet.
3. A model trained on omni channels (a stage-2 ranker) states its channels' precision. S2o-nbL's
   (cands_omni-kin2.parquet, 11-20 21:01) are bf16. Served against fp16 channels, the skew is negligible: board-mix
   +.0002 (SE .0004), every pool and class cell within 1.3 SE of zero (shipped fold boosters re-scored out of fold on
   the 787k W1 rows that have an fp16 read; data/tmp/omni2_20261121/skew/). Raw scores without + 2q move more (np C2
   -.011, SE .006), and + 2q absorbs it. Refits train on fp16 channels anyway.

## NP truths lose to ordinary database rivals, not generated ones or more NP-like ones (lead, 2026-11-21; omni-full)
Measured on S1 non-e180 queries, against the stage-2 database slice (ABLATIONS e0bf3f2).
- Provenance is ruled out. With generated rivals removed, the NP-minus-synthetic excess of losses to unrelated
  rivals moves by .01 at most, for omni-kin2, kin2 and fwd-v2.
  - omni-kin2, all rivals / database slice only: all +.090 / +.086; clean +.127 / +.127; size-matched
    +.135 / +.131. The clean and size-matched intervals exclude 0 for all three models.
  - Losses to generated rivals alone run .004-.017 in every cell.
- The beating rivals aren't especially NP-like. Against matched controls (the same queries' unrelated slice rivals
  that don't beat the truth), their NP_Score is only +.10 [-.07, .26] higher for omni-kin2. The registered
  prediction was at least .3, so it failed. Beaters score about 1.35, against 2.0 for their truths.
- What this means: the models rank ordinary NP-like database structures of the same formula above a more NP-like
  truth, close to at random within NP-likeness. A fix should make the model read the spectrum better on NP
  scaffolds. Reweighting candidates by NP-likeness won't do it.

## Spectrum quality: the explained share is a reusable measure (omni-full, 0302a47)
`casmi.quality.explained_share` computes it, and data/corpus/explained_share.parquet holds it for every corpus
spectrum (spec_id, row, explained). It rebuilds in about 540 CPU-s.
- The median is .88. RIKEN and MS-DIAL have about 38% of spectra below .6, against 4-7% for pluskal and Enveda-180.
- It is NOT chemistry-neutral on training spectra (omni-scale, m1's 1.90M kmine spectra). The share below .6 by
  NP_Score quintile, least to most NP-like, is .048 / .057 / .071 / .123 / .266 (Spearman -.10 per spectrum). The
  correlation is negative inside every large library (pluskal -.05 to mona -.44), so library mix doesn't explain it.
  A plain .6 cut would drop 27% of the most NP-like fifth. Part of a low share on NP spectra may be the subformula
  explainer missing NP rearrangements, not bad spectra. Only use it ranked within NP-likeness x library bins, and
  judge it on the NP-member stratum.

## A price is a performance claim: profile it before asking for budget (lead, 2026-11-21)
Several quotes today were accepted as facts when they were performance bugs:
- inverse retrains at 30 GPU-min plus 4k CPU-s of spool per arm, with a 37.5 GB spool and no staged path in main's
  trainer;
- omni steps of 85 ms that need six CPU loader workers, so runs die for GPU idle whenever the host is loaded;
- 25-35 min stage-2 fits repeated over about 190 cells.
Raising CPU priority does not fix loader starvation. A GPU job's scope at CPUWeight 2000 still starved (npchem 22601),
because the contention is between agents.slice and the rest of the host, not inside the slice.
Rules:
1. Each line profiles its own expensive work and closes the gap to the analytic minimum before running it. This is
   part of the line's job, not a lead approval step (AGENTS.md, "Speed is everyone's job"). Work that repeats per arm
   (staging, binning, keying, canonicalising) is built once per content hash and shared.
2. GPU training must not depend on spare host CPU. Batches come from packed, memory-mapped or GPU-resident stores,
   assembled on the GPU, with about 0-1 loader workers.
3. The current passes: invfast (inverse retrain path), omni2 (omni's input pipeline and compile), ranker (lab fits:
   Dataset reuse, one model per rung ladder, LightGBM CUDA), writer (a shared cache of canonical drawings).

## Stage-2 fit noise: what a refit moves, and what it does not (ranker, 2026-11-21; ranker ABLATIONS ef18dd7 and after)

- The two "same recipe" S2o-nbL OOF fits that correlate .996 per row and differ by +.013 on np were not the same
  recipe. The second was fitted after omni-full's strict HELD_EXCLUDE guard (95d7a99, 2,557 held and
  confirmation-key rows dropped from training). Its features match the first's on every row. So the .013 is the
  guard's effect on np, a training-set difference. Don't quote it as fit noise.
- With the recipe and folds fixed, a refit is exact: deterministic=True, seed 0. The lab's `inc` reproduces
  `S2o-nbL.npy` to 2.4e-7, and a serial refit reproduces `inc` bit for bit.
- The real fit noise is LightGBM's seed: the bagging (.8) and feature_fraction (.8) draws. The incumbent recipe at 8
  seeds, 600 rounds, gives this SD of mean RR (+2q best-of) per population:

  | population | seed SD |
  |---|---|
  | np·non | .0072 |
  | np·member | .0059 |
  | np/C2 | .0082 |
  | pub·non | .0020 |
  | pub·member | .0016 |
  | e180/C2 | .0017 |
  | e180·non | .0006 |

  A single-seed paired delta has about √2× this: about .010-.012 on np's populations, .0024 on e180 C2. Quote it
  beside any stage-2 delta.
- Bagging 8 seeds does not move the level: within ±.0035 of the single-seed mean on every population.
- Turning subsampling off is not a noise fix. It changes the trade: np·non +.021 [+.005, +.040], e180 −.0035.

## A population trade-off is a bug report (lead, 2026-11-21)
When a change that adds capacity or signal helps one population and hurts another (omni-scale m1: pub/C2 +.031, np/C3 -.063), first assume the objective or data rewards a shortcut that the stronger model exploits better. Don't assume capacity competition. Three shortcuts were measured today: catalogue popularity (the gain sits only in popular truths), the inverse model's timstof token (an Enveda-180 chemistry prior), and generator route counts (C3). A bigger model fits each of these more sharply, and each one fails on obscure, absent or non-Enveda truths. Before reaching for architectural fixes (MoE, routing, separate heads), show the trade-off is not a shortcut:
1. Audit what moved: compare the rivals that overtake the truth under the new model with those under the old, on popularity, library of origin, catalogue membership, e180-likeness and generator routes.
2. Check that training negatives cover the regime that lost. If C3 truths are absent from the catalogue, the training lists must contain truths competing against catalogue rivals with no "in the catalogue" cue available.
3. Fix it in the objective or data (remove the cue, reweight to the target mix, add invariance), then re-read both populations. The goal is gains on both, not a better compromise.
