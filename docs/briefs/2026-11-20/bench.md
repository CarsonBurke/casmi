# Brief: bench (transfer-faithful, fast development loop)

Read `docs/briefs/2026-11-20/common.md` first. Worktree `.worktrees/bench`, branch `bench` (from `kinetics-readahead`).

## Why this exists
Two things bottleneck the project: ideas that generalise, and the time from an idea to a trustworthy read. Today a
read either uses the internal eval panels, which reward memorisation (.811 internal vs .370 on CASMI 2022 for the
same pipeline), or spends the sealed 154-query H1 panel. Every model decision made on internal eval is suspect.
Without a development panel whose numbers move like H1's, the team optimises the wrong thing however fast it runs.

## Goal
1. **A development panel that behaves like a fresh lab's standards**, large enough to resolve differences of about
   .02-.03 in paired RR. Find what separates internal eval from H1. Candidates include: whether the truth or close
   relatives (series, scaffold, Tanimoto bands) have spectra in training libraries, including mirrored copies;
   deposit/lab and instrument match with training; selection of compounds; spectrum count and quality. Use existing
   per-query scores (stage 1, stage 2, c2 q, final) on internal eval and H1's already-computed results; do not spend
   new H1 reads. Then define the panel: either a subset of existing eval queries whose
   stage profile matches H1 (stage 1 about .37, c2 adding little), or a new held-out split if no subset does.
   Be explicit about which existing checkpoints trained on which records, since the frozen W1/c2/F checkpoints
   trained on most allowed data. A panel where they are leaky is only acceptable if you show it still reproduces
   the H1 profile (so it is conservative toward incumbents).
2. **A fast loop for any candidate scorer.** Per development and training query: the same-formula candidate roster
   (what retrieval actually yields, including the truth only where retrieval holds it), metric keys, the raw peak
   lists (no caps), metadata, and pointers to existing per-candidate scores and structure arrays. Packed, mmapped,
   built once (`casmi.cache` / `docs/data.md` conventions). One command takes a scorer (a function or a
   checkpoint plus a reader) and reports RR by panel and stratum with query-bootstrap paired intervals against
   the incumbents (W1 stage 1, stage 2, c2 q, the .510 order) on identical rows. A matching training set of rosters,
   disjoint from the panel by the separating factors you found, so new models can be trained and read in one loop.
3. Measure idea-to-read latency of this loop for a typical small model (train on the training rosters, read the
   panel) and bring it as close to the analytic minimum as you can.

## Constraints and judgment
- You choose the method. Correctness first: the panel's value is entirely in whether it predicts transfer. Report
  the evidence for that and its limits honestly.
- Keep existing stores; extend rather than duplicate. Register new artefacts in `docs/data.md`.
- Other new agents (a judge builder, an ideation agent, a test-time-adaptation agent) will consume your loop. Tell the
  lead as soon as the panel definition is decided, before the full harness, so they can start using it.
