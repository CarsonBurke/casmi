---
date: 2026-11-21
line: recall
arm: closing-entry-the-recall-line-ends
status: completed
result: recall line closed: catalogue recall cost-only, np panel mass cap is precursor precision, generated reach ~.002 board, edit rows dilute bare A0 (use budgeted channel or ranker); embed make-fast 615 -> 187 s
topics: retrieval-recall, generation, speed
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28008 at b2b89c7b
---
### Closing entry (2026-11-21): the recall line ends

What the line found, each with its regime:
- **Catalogue recall is cost-only.** On guard-clean reads (strict, HELD_EXCLUDE, series-guard v2), A0 over full
  rosters (catalogue + library) trails the joint scorer by .003-.006 at @500-@1k (amendment 2). Given the truth is
  in its window, np A0@1k is .9865 and @3k .9964 (amendment 3). One residual: np truths far from training (train_nn
  < .4, 16% of np bags) reach A0@1k .957 against .992 near (amendment 4). That's the only place a better first stage
  would pay on catalogue truths. Enveda has no such band (3 far bags).
- **The np panel's mass cap is library precursor precision.** Its 3.6 points come from 2-decimal precursors outside
  the 10 ppm window, which the timsTOF board doesn't have (amendment 3). Enveda is 0 of 2,000 out of window, so not
  a lever. Report np on in-window bags beside all bags.
- **Generated reach is small on the board.** The stage-1 "unscored" gap was a measurement artefact (c2-written rows
  have no stage-1 score). The real stage-1 cut is .024 of pub C3. Pub C3 truths reached by nothing are worth about
  .002 at an assumed C3 RR of .3 (amendment 3, bench v3 dev, W1 served).
- **Generated rows dilute spectral scores; keep them away from bare A0.** Edit products push np truths down under A0
  (sample A0@500 .95 among catalogue rows against .70 among all rows), mostly truths that are themselves edit
  products. W1's own inverse score dilutes as much, and its ranker with non-spectral features undoes it to at most
  .025 at @25 (amendment 4). Rule (in common.md, from the lead): generated rows go in a budgeted channel or behind a
  ranker with non-spectral features, never pooled with catalogue rows under bare A0.
- **Shared make-fast.** All of it is on branch `recall`, not main:
  - device pair codes (`molgraph.graph_pairs`, f268987): exact against the host build on CPU and CUDA, eager and
    compiled; used by score.py, training, pretraining and the probe;
  - records staged in prepare and a threaded durable writer (3f91844);
  - chunk plans made in prepare, and collation into a caller's buffer (1416935);
  - omni2's BatchRing on the embed path (ce4142f).
  The full-roster embed went from 615 s to 187 s, with the tower now 94% of the catalogue loop and 3.4 s of loader
  wait. Embeddings shift numerically (95.64% bitwise; ranks move by at most 3 in 83 of 3,999 bags); the cause is
  the compiled program, not the codes (make-fast section).

Handed on, not done here:
- Roster v2's `is_truth` misses tautomer and absent-key truths. The lead passed it to the roster builder with the
  element-graph prefilter design (amendment 3).
- K_gen for a budgeted generated channel needs generated truths' rank among generated rows, under simulated absence.
- Whether A0 scores in a W1-style ranker hold the ranker's .01-.025 cost, and which non-spectral features carry it.
- The far familiarity band, if the first stage is revisited.

Artefacts: `data/tmp/recall_20261121/` (601 MB after deleting every catalogue.npy) and `scripts/recall/`. No GPU
work is pending. The recall worktree's branch carries the code above for merging at the lead's call.

