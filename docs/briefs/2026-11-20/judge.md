# Brief: judge (a same-formula ranker that transfers)

Read `docs/briefs/2026-11-20/common.md` first. Worktree `.worktrees/judge`, branch `judge` (from `kinetics-readahead`).

## Goal
Build the model that ranks same-formula candidates for a query's spectra and transfers to new compounds and labs.
It replaces W1's stage 1 and stage 2 plus the c2 term, judged standalone against them on a transfer-faithful panel,
not as a feature fused into them. The ceiling evidence (references reach about .9) says the information is in the
spectra; the H1 evidence (.37) says our models read it in a way that does not generalise.

## What is decided and what is not
- Decided: the objective is ranking among the candidates retrieval yields for the query's formula, so the training
  loss should be the listwise cross-entropy (or the exact likelihood it approximates) over those candidate sets,
  with spectra read in full (no peak caps or intensity floors; model noise and detection instead). Training negatives
  are real same-formula catalogue isomers, which are free and abundant; c2 writes are optional.
- Undecided, your call with reasons: architecture (for example candidate x peak cross-attention over fragment
  hypotheses, a forward/likelihood factorisation, a structure encoder pretrained on the 91M catalogue), how
  physics enters (subformula assignment of each peak per candidate, bond-cleavage paths, explanation cost), how
  nuisance (lab, instrument, collision energy) is handled so it does not become a shortcut, and how training avoids
  memorising structure identity. Previous recipes for parts of this failed (see the closed list in the common
  brief; the "one judge" listwise head over frozen cached latents lost to .510). Read why before reusing anything.
- An ideation agent is producing first-principles ideas in parallel (`docs/briefs/2026-11-20/ideation-result.md`
  when it lands); the lead will forward the relevant ones. A bench agent is building the transfer-faithful panel
  and the fast loop; until it lands, use internal eval C2 with the truth's library-relative exposure reported as a
  stratum, and say that the read is provisional.

## Process
Write a short design note first (mechanism, why it should transfer, predicted standalone RR vs W1 stage 1 on the
transfer-faithful panel, cost per training run and its analytic minimum) and send its path to the lead before
spending GPU beyond a 15-minute profile. Have a subagent red-team the design before you send it. Then build it fully
and well: compiled, bf16, packed batches, cached structure and spectrum arrays, near the hardware minimum. Iteration
speed is a goal in itself: aim for a full train-and-read cycle in minutes, so many design variants can be compared.
