---
date: 2026-11-22
line: inverse2
arm: serve-time-acquisition-render-on-the-board-condition-pre
status: completed
result: pre-registration only: serve-time render of query spectra to a public QTOF acquisition (floor, count, CE from 200,000 qtof spectra); predicts np render+qtof - qtof .00 [-.04,+.04], render+own +.05; read in serve-time-acquisition-render-result (-.027 / -.018)
topics: domain-token, spectrum-density, instrument-shift
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Serve-time acquisition render on the board condition, pre-registration (lead 21:55; `render_rescore.py`, `render_read.py`)

Question: does rendering a dense query spectrum down to a public QTOF acquisition, then reading it under qtof or
unknown, put board-condition spectra where the served inverse saw NP chemistry? This needs no training.
Model and harness are kaggle 22716's: v3_frag best.pt, S2o-nbL's shortlist roster over bench v3 dev, score_joint
under the d1c229d2 snapshot, and token_read's RR@25 with family-cluster 90% bootstrap.

Render, applied to every query spectrum: one public QTOF acquisition, drawn per spectrum from 200,000 high-res,
non-Enveda, domain-qtof spectra (floor q10/50/90 .0014/.015/.75, peak count 2/14/146). The spectrum keeps its peaks
at or above that floor, then the strongest up to that count, and takes that acquisition's CE row.

Arms: 22716's own, qtof and unknown, against render+own, render+qtof and render+unknown.

Predictions, RR@25 (22716: np own .065, qtof .203, unknown .143; e180 own .249, qtof .134; pub own .171, qtof .161):

| arm | np | e180 | pub |
|---|---|---|---|
| render+qtof | qtof + .00 [-.04, +.04] | qtof - .03 [-.06, .00] | qtof +- .01 |
| render+own | own + .05 [.00, +.10] | own - .04 | own +- .01 |
| render+unknown | unknown + .02 | | |

The lead's prediction differs: render+qtof np at +.03 [-.02, +.08] over qtof. My reasoning: the qtof gain is mostly
the token's prior. The render strips the remaining physics route to e180 identity (the frozen probe falls from .9999
to .68 under it). But it also removes peaks the model reads: at the median it cuts 210 peaks to 14.

Decision:
- render+qtof >= qtof + .02 on np: a rendered inverse column goes to the ranker (kaggle line), and the ranker routes
  the e180 cost.
- Otherwise the qtof gain is the token's alone, and serving keeps the plain qtof column.
Either way the training route stays PF. render+own minus own sizes the physics route on its own, which S1-P/PF
then test in training.

Cost, predicted (GPU rules, 2026-11-21), job 22829. It's pri 2 and max-parallel 2, so it shares the card and holds no
exclusive lease.
- Basis: 22716 scored the same roster under five domains in 215 s wall, 391 CPU-s and 6.2 GB peak anon. This job has
  three domains, so about 150 s wall and 6 GB anon, under MemoryMax 10G / MemoryHigh 8G in mlq-jobs.slice. That fits
  beside one 8 GB trainer.
- About half of its wall is CPU work: store and roster load, the render (about 6,000 spectra, under 1 s), and
  collation. In that time the card's capacity stays with whatever runs beside it.
- Mean power is about 150-250 W while it scores: small scoring batches that cannot fill a 5090. It isn't worth making
  faster first, since it is about 3 GPU-min and runs once. Mean W and peak GiB from gpulog are recorded with the
  result.

