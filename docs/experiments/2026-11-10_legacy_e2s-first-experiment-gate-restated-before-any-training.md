---
date: 2026-11-10
line: legacy
arm: e2s-first-experiment-gate-restated-before-any-training
status: legacy
result: pre-registration only: E2S gate restated on scored queries (pass np/pub C2/C3 macro >= gf_ll_80, fail > .03 below fwd_ll); 32-atom cap covers only 67-78% of np/pub truths; point prediction P(pass) .4; read in 2026-11-10_legacy_e2s-t1-scored-result.md
topics: architecture, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9858 at b2b89c7b
---
### E2S first experiment: gate restated before any training (2026-11-10)

The correctness red-team measured that a 32-atom cap covers only 67 to 78 % of np/pub C2/C3 truths (96 to 98 %
at 64), so the revision-1 thresholds (.28 / .22 against all-query references .250 / .279) cannot be read as
written. Restated: the gate is read on queries whose truth is scored, with `fwd_ll` and `gf_ll_80` recomputed
on the same queries on the A3 frozen shortlist (`data/tmp/repair_top_20261025/gate/a3_short.parquet`; the
.398 / .459 references are on that shortlist, not W1's). Pass: np/pub C2/C3 macro at or above `gf_ll_80`
with validation rival-region information gain clearly above 0. Fail: more than .03 below `fwd_ll` with gain
near 0. Between: undecided; the trainable-trunk run decides. C1 cells are excluded (the frozen trunk,
`runs/inverse/v3_frag/best.pt`, trained on C1 truths' spectra and carries no split binding). My point
prediction is unchanged in relative terms: slightly above `fwd_ll`, P(pass) = .4.

Known before training, from the code review: `train.main` had never run end to end (startup crash); rival
regions did not exist for held-out owners, so the health metric would have been train-only; the truth's SMILES
string order was a weak channel into mask shapes (14.1 % of truth rows vs .04 % of others share a corpus
string). All three are being fixed before the first run.

