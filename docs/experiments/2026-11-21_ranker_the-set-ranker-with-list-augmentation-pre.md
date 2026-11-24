---
date: 2026-11-21
line: ranker
arm: the-set-ranker-with-list-augmentation-pre
status: legacy
result: pre-registration only: n-aug and n-aug-row (feature dropout .15, rival subsample) to stop memorisation, predicting boardw +.02 over n-m1; no read found
topics: neural-ranker, training-recipe
moved_from: ABLATIONS.md line 30994 at b2b89c7b
---
### 2026-11-21 · ranker: the set ranker with list augmentation (n-aug, n-aug-row) · pre-registration

Each training list is drawn anew every time it is seen (`setrank.augment`):
- per list, each feature reads as missing with probability .15 (the whole feature: the trees' column sampling,
  applied per list);
- per list, a uniform [.5, 1] share of the rivals is kept (true drawings always stay).

Shapes stay static. Everything else is n-m1's, and n-aug-row is the same without attention.

Predictions (+2q, epoch 40, against n-m1):
- train RR at epoch 40 below .97 (no more memorisation);
- boardw up by at least +.02, with members closing most of n-m1's −.03 gap to e-m1, and pub/C1 by at least +.04;
- against e-m1: boardw within ±.02, P(n-aug ≥ e-m1 on boardw) ≈ .25;
- n-aug minus n-aug-row on C3 is ≥ 0 (list context helps where generated rivals compete).

If augmentation leaves train RR near 1, the capacity is the lever (d 64, one block) rather than the data.

