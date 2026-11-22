---
date: 2026-11-22
line: inverse2
arm: inverse5-can-the-inverse-learn-the-corpus-like-structure
status: planned
result: pre-registration only: structure-only corpus-vs-database origin probe (LightGBM on Morgan bits and descriptors, 4,000 f844f216 lists); predicts training truth vs db decoys AUC .78 [.70,.85], np250 board proxy .55 [.48,.62]; standing-bias bar .65; no read in this record
topics: inverse, shortcut-leakage, catalogue-prior
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### 2026-11-22 · inverse5: can the inverse learn "the corpus-like structure wins" from structure alone? (lead, e2bb4562) · registered before the read

The inverse's contrastive lists pit a truth, always a corpus structure (measured in some library), against
same-formula decoys from data/decoys/decoys.parquet, which are 88% database rows. If structure alone (well-studied
scaffolds, size, stereo written, NP-likeness) separates corpus from database rows, every inverse trained on these
lists can rank the corpus-like candidate first without reading the spectrum. On the board, many truths are not
corpus-like.
- Probe (`s2design/origin_probe.py`, CPU): LightGBM on Morgan bits plus nine structural descriptors and the NP
  score, corpus vs db, cross-fitted in four folds by formula. Run on 4,000 of f844f216's training lists (its mask
  262119f6), up to 50 decoys each. Within-list AUC of the out-of-fold probe, then applied to S2o-nbL's shortlist
  rows of the 250 np-examples and 600 other dev queries (up to 100 rivals each, formula-folded).
- Predictions:

  | read | AUC |
  |---|---|
  | training, truth vs db decoys | .78 [.70, .85] |
  | training, truth vs corpus decoys (control) | .56 [.50, .62] |
  | board proxy, np250, truth vs shortlist rivals | .55 [.48, .62] |
  | board proxy, truth not a PubChem row | .40 [.30, .50] |

- Decision: training vs db at .65 or more makes it a standing bias of the inverse. Then price matched-origin
  negatives (corpus-structure rivals, or decoys reweighted to the truths' origin mix) as an arm on the S1/S2 line,
  and add an origin-stratified read (truths in and out of PubChem) to every inverse read. Under .6: the lists carry
  no usable origin cue, and the inverse's weak non-PubChem rows have another cause.

