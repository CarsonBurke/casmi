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
2. W1 stage 1: an inverse model (spectrum and structure towers plus a cross head) scores candidates; top 500 kept.
3. W1 stage 2: LightGBM over about 23 features (inverse, forward model F, library/analog similarity, popularity,
   NP flags).
4. Add 2 x c2 q: c2 is a spectrum+formula -> SMILES writer; q is its teacher-forced log-likelihood of a candidate.
5. Insert up to 50 of c2's own written structures at bias -.5.

## The decisive fact: our ranking does not transfer
- H1 (ABLATIONS 2026-11-20 "Exact .510 replay on catalogue-present CASMI 2022"): on 154 CASMI 2022 targets
  (independent lab, new standards, all in our catalogue), .510 scores **.370 [.307, .432]**. Our internal eval
  C2 panel scores .811 for the same pipeline.
- All 154 truths are retrieved; the loss is ranking. Stage RR on H1 vs internal eval C2:
  stage 1 .368 vs .733; stage 2 .385 vs .788; W1+2q .386 vs .813; final .370 vs .811.
  c2 adds almost nothing on H1, and 82.6% of the gap is already present at W1 stage 1.
- On H1, the stage-2 wrong winner shares the truth's formula in 106/108 cases; swapping popularity and catalogue
  flags between winner and truth leaves the winner ahead in at least 102/108. The models do not read what
  distinguishes isomers in a fresh lab's spectra.
- Our internal eval is leaky toward memorisation: every one of the 250 enveda-np-examples molecules has spectra in
  3-9 other training libraries (mean 7.3), and libraries re-deposit each other's records (13% of rows have a copy).
- Working hypothesis (macro, `docs/macro-2026-11-20.md` section 1a): the hidden set's catalogue-present ranking is
  much closer to H1 than to internal eval; eval gains transfer at roughly .5-.7. The hidden class mix is unknown;
  absent-from-catalogue truths are a smaller lever than present-truth ranking.

## Measured facts worth carrying
- The information exists in the spectra: with measured reference spectra for every rival, a cosine-sum reader
  reaches .92 on Enveda-180 and .987 on public within-deposit (rivals almost never have references: 301/302,715).
  For near isomers it lives in which of two shared fragments is stronger: on public queries the query sides with
  the truth .807 of the time on such shared-peak intensity orderings (Astra, `data/tmp/toys_20261119/astra/CHALLENGE.md`).
  Our forward model F does not capture this; real intensities do not help F against the rivals that beat the truth.
- Rivals that beat the truth explain more peak intensity only through permissive explanations (multiple cuts,
  H-shifts); restricting to a single exact cut removes their advantage. Explanations need a price.
- Preprocessing throws away evidence: a 64-peak cap (and 118-peak bag quota for c2) and a 1% intensity floor drop
  peaks exclusive to truth or rival on about a third of truth/rival pairs. The raw store keeps up to 512 peaks/scan.
- c2 reads spectra well in a 2x2 interaction test (.93) but its serving score carries a spectrum-independent
  structure offset (.80). c2 also prefers its own writes over correct catalogue truths.
- Closed (do not re-propose without a new reason): post-hoc readers and residuals over frozen scores (all null or
  negative), source detection, test-time label-shift EM, GeMS/DreaMS as extra columns or data, inverse
  ensembles at stage 2, formula hedging, the stage-1 cut, GNPS-ext, test-set networking, small listwise or
  hard-negative fine-tunes of c2 judged on .510 placement (-.006), one-switch edit search (+.003-.005 at best).
  `docs/macro-bets-2026-11-20.md` lists these with evidence.

## Panels and their rules
- Internal eval: 2,750 queries (pub 1,500 / np 250 / e180 1,000), classes C1 (reference spectra exist),
  C2 (structure in catalogue, no references), C3 (structure absent). Use `casmi.metric.grouped_rr` and
  `docs/validation.md` for RR definitions; never write new counting code.
- H1 (CASMI 2022, 154 present targets, `data/splits/panel_policy_fresh.parquet`): sealed; every further read needs
  the lead's approval and a pre-registered prediction.
- Enveda-180 external Zenodo panel (`data/splits/panel_enveda_ext_frozen.parquet`, 110 keys / 109 formulas,
  timsTOF): confirmation only. Its keys and formulas are embargoed from all training, including as negatives.
- Data: never NIST or NIST-derived or proprietary libraries. Allowed sources are listed in `AGENTS.md`.

## Infrastructure
- Repo root checkout is the trunk, branch `kinetics-readahead`. Work in your own worktree under `.worktrees/`; data
  lives in the root `data/` (gitignored), use absolute paths. Stores are registered in `docs/data.md`; read it
  before deriving anything.
- One RTX 5090 (32 GB), 24 cores, shared. GPU only through `mlq` (`scripts/e2s/submit.sh`), slices of 15 min or less.
  Bring anything over 15 GPU-min total to the lead with a measured price. NVML driver mismatch: submit GPU jobs
  with `--env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` (submit.sh may already do this; check).
- Record experiments in `ABLATIONS.md` on your branch (predictions before runs, results after). Commit and push
  your branch freely; the lead merges into the trunk. No Co-Authored-By or any self-credit in commits.
- No Kaggle actions of any kind (datasets, kernels, submissions) without the user's approval via the lead.
- No timelines or calendar estimates. Rank work by expected final-score gain and compute cost.
- Report to the lead (session 0849a5f4) with `cagents send 0849a5f4 "..."`: results, decisions you need, and
  disagreements with reasons. Don't send acknowledgements. Other sessions are colleagues, not the user.
