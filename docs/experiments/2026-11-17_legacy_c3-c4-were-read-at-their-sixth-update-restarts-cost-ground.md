---
date: 2026-11-17
line: legacy
arm: c3-c4-were-read-at-their-sixth-update-restarts-cost-ground
status: legacy
result: c3/c4 reads were c2 plus 6 updates (best.pt kept by dev nll); restarts dip at 1,000 updates; c5 warm-optimizer restart S1 sel .745 -> .757, other .621 -> .643
topics: writer, checkpoints-ema, training-recipe
parent: 2026-11-17: aligned, the board (refuted), W1 fused with the writer, and an evaluation aligned with the competition
moved_from: ABLATIONS.md line 13606 at b2b89c7b
---
### c3/c4 were read at their sixth update; restarts cost ground; c5 (2026-11-17)

- `best.pt` was kept at the lowest `dev/nll`. Under catalogue weighting that likelihood rises while the ranking
  improves, so c3 and c4 kept `best.pt` at step 6: job 21059's "c4" shortlist read (cross-fitted +.0339) was of
  c2's weights plus six updates, and says nothing about c4. Selection and culling now use `read/s1_slice_own_rr_sel`.
- Every c-run dipped at 1,000 updates (S1 sel, c4: .752 -> .730 -> .743 -> .751; c2: .731 -> .721 -> .741 -> .749):
  fresh optimizers and a full-rate restart. c4's 3,000 updates netted nothing.
- c5 (job 21074): from c2's `last.pt` with its optimizer moments (`init` now carries them), warmup 0, lr 1e-4 / muon
  .0017, np_share .85, 3,000 updates. S1 sel .745 (raw start; c2 averaged .749) -> .745 -> .748 -> .757; other
  .621 -> .643; e180 .870 -> .872. No dip. The catalogue lever is not spent but slow, and the gain came as the
  rate decayed. Not read on the shortlist.
- Drawings: the whole-bucket read found truths scored near zero where the database representative's drawing
  differs from the training one (tautomers, zwitterions). On 20,000 natural-product prior rows the corpus drawing
  equals the store's on 99.995%, so catalogued structures without spectra are not exposed; the mismatch is of
  measured molecules, trained in their library drawing. An InChI-derived drawing agrees between the two sources
  on 99.975% and equals RDKit's canonical drawing on 80% (0.6 ms a structure).

