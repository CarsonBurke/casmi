# Brief: dc2 (train c2 on the decision it serves)

Read `docs/briefs/2026-11-20/common.md` first (including its Correction section). Worktree `.worktrees/dc2`, branch
`dc2` from `main`. Use the machine-learning skill.

## Why
c2 (spectrum+formula -> SMILES writer; served through its teacher-forced log-likelihood q at weight 2) is the only
component whose offline gain transferred to the board (+.026 public). It is trained only by MLE, and its serving
score carries a spectrum-independent structure offset (2x2 interaction .93 vs serving row .80). The one listwise
fine-tune tried (512 updates, 1,024 bags) was confounded: its lists were solvable without spectra (no measured
negatives) and a 118->64 peak change explained 90% of its -.006. Discriminative training of c2 itself is untested.

## Goal
Fine-tune the served c2 so q ranks same-formula candidates correctly for the spectrum, and measure it standalone and
in the .510 order on bench's fast loop (`docs/bench.md`, `data/bench/v3`, `python -m casmi.bench`).
Design points you own, with reasons:
- Units are formula groups with k >= 2 measured structures (23,919 training formulas qualify), so every list has
  measured negatives and "measured vs catalogue" carries no signal; add catalogue isomers too.
- The structure offset must not be rewardable: donor-centre the candidate scores (score against this spectrum minus
  its mean against the group's other spectra; see omni `src/casmi/models/omni/objective.py:17-21`) or prove your loss
  cancels it. Keep MLE in the loss. Same peak quota as served (118) so the comparison isolates the objective.
- Exclude every internal-eval formula and the Enveda external panel's keys/formulas from training.
- Reads: standalone q RR and the .510 order with the new q at weight 2 on identical bench rows, per panel (pub, np,
  e180) and class, against the served c2 and an MLE-only continuation at matched steps. Report the swap read
  (score with a same-formula donor's spectra) to show the offset fell.

## Budget and process
Up to 60 GPU-min total without asking, in slices of 15 min or less through mlq; write the price and its analytic
minimum before each job. Beyond that, send the lead a measured price. Report results to the lead (session
0849a5f4) as they land; commit and push your branch; lead2 (d850a130) merges into main.
