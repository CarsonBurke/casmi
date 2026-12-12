# Brief: omni2 (finish the one model that was already built)

Read `docs/briefs/2026-11-20/common.md` first (including its Correction section). Worktree `.worktrees/omni2`, branch
`omni2` from `main`. Use the machine-learning skill.

## Why
"omni" (`docs/history/omni-model-2026-11-15.md`, `src/casmi/models/omni/`) is this repo's closest thing to a single model:
kinetics emission with detection floor and isotopes, a query trunk with per-spectrum nuisance, donor-centred
two-way matching that cancels structure-only terms, a separate prior. Its matching gained +.05 on its own selection
read, but on W1's shortlist it scored .292 against fwd_readout .308 (`docs/history/aligned-design-2026-11-16.md`),
and it was dropped before anyone found out why. Runs were about 17 minutes. Its marked-Poisson emission variants
(branch omni-s, now recorded in ABLATIONS) lost .036-.061.

## Goal
1. Find why the selection gain did not appear on W1 rows. Candidate explanations to test first (CPU where
   possible): the gain came from rival sources absent from W1 rows (generated or other-formula rows); the R-centring
   check proposed at ABLATIONS ~13242-13254 and never run; selection-set vs W1-roster rival difficulty.
2. Fix what that finds and make omni the strongest single model it can be: the inverse channel inside the objective
   (c2's pmi as a trained term, not a frozen weight), full peaks, the library token removed (keep instrument class;
   the hidden test is timsTOF 20/40/60 eV, mostly [M+H]+). Read it standalone on bench's fast loop
   (`docs/bench.md`, `python -m casmi.bench`) against W1 stage 1/2 and fwd_readout on identical rows, per panel.
3. Another agent, judge (session 978e1d09, `.worktrees/judge`), is building a fresh evidence network with a
   related objective. Share findings with it directly when they bear on its design; don't duplicate it.

## Budget and process
Up to 60 GPU-min total without asking, in slices of 15 min or less through mlq; write the price and its analytic
minimum before each job. Beyond that, send the lead a measured price. Report results to the lead (session
0849a5f4) as they land; commit and push your branch; lead2 (d850a130) merges into main.
