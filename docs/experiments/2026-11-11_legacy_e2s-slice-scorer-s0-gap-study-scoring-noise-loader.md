---
date: 2026-11-11
line: legacy
arm: e2s-slice-scorer-s0-gap-study-scoring-noise-loader
status: legacy
result: s0 gap: train/val rr .529/.249 on pool other (e180 .715/.712); same A3 rows np/pub far below fwd_readout (pub all .131 vs .332); sampled log Z noise median 2.2 nats; underfitting best supported (interpretation)
topics: neural-ranker, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10719 at b2b89c7b
---
### E2S slice scorer s0: gap study, scoring noise, loader (2026-11-11; agent e2s-build; `data/tmp/e2s_20261109/s0/gap/{read.txt,peaks.txt,gap.json}`; jobs 19713-19736; `scripts/e2s/precision_probe.py`, `loader_profile.py`)

Weights `runs/e2s/s0/best.pt` (EMA step 38,768). RR@25.
Fit against generalisation, same nested rival sets, pool other (not e180-only): training sample (1,000) /
validation (582): whole slice .529 / .249 (training reweighted to validation's library mix .42), database
.555 / .320, one-edit generated .818 / .565, uniform-255 .712 / .459, nearest-8 .717 / .538, nearest-64
.625 / .382 (reweighted .52), nearest-450 .587 / .337. e180-only: whole slice .715 / .712, nearest-64
.793 / .768. By library (training / validation): gnps only .62 / .33, pluskal only .63 / .27, spectraverse
.20 / .19. Training molecules lose to their own near rivals after 4 epochs; a gap of .14-.17 (+-.02) to
held-out molecules sits on top, in gnps and pluskal.
Identical A3 rows, s0 / `fwd_readout` (truths in A3: 629 e180, 1,331 pub, 248 np; readout heads not verified
out-of-fold and use listwise features):

| pool | all | database | generated | nearest-8 | nearest-64 |
| --- | --- | --- | --- | --- | --- |
| e180 | .353 / .767 | .719 / .899 | .399 / .809 | .795 / .917 | .729 / .901 |
| pub | .131 / .332 | .340 / .601 | .180 / .384 | .510 / .709 | .362 / .616 |
| np | .046 / .246 | .185 / .475 | .081 / .301 | .388 / .595 | .199 / .488 |

Deciding peaks, truth-losing near pairs on np/pub (257 pairs, mean score difference -2.46): a peak only the
truth can form within 3 breaks exists in .463 of pairs, rival-only in .416; intensity shares truth-only .025,
rival-only .015, both .745, unmatched .164; -2.405 of the deficit is on peaks both can form. Generated rivals
(273 pairs): -2.60 of -2.72. Part of this is mechanical (log Z is spread over matched peaks). Formability
within 3 breaks at formula level separates few near pairs. Fragment-slot cost if wanted: k<=3 enumeration
median 453 fragments / 208 formulas, 0.20 ms a database structure, about 150 GB of keys for 90.8M.
Validation against evaluation on like rival sets: pub nearest-64 .353 against validation .382; np .184.
Spectrum swap on validation: other .052 (chance .013), e180 .022 (.004); donors under Tanimoto .3 .012 (.005).
Queries without [M+H]+/[M-H]-: 16.4 % of training spectra but 3.3 % of training molecules have no proton
spectrum; training-molecule rr .186 (79 queries) against .55-.72; evaluation database rr .133 against .402;
identical rows s0 .206, `fwd_readout` .492, chance .110. [M+NH4]+ .110 (98), [M+Na]+ .141 (58),
[M+CH2O2-H]- .176 (53), [M-H2O+H]+ .113 (20).
Scoring noise: the sampled-token estimate of log Z moves a row's score by a median 2.2 nats (p99 18) between
draws at fixed weights; validation RR .4042 against .4100, mean per-query change .079, .41 of queries change.
s0 differences under about .01 RR on 882 queries are inside this. The noise is the size of the near-pair
deficit above, so the pair reading and the s0 evaluation both carry it.
Slot size: bf16 on the query side (token embeddings, tau about 16) made scores depend on batch shape (32
against 256 a slot: median .4 nats, max 25). Query side now float32: median 3e-5, p99 .035, RR .4085 / .4084;
387 of 2.72M rows still differ by more than .5 (unlocated). Default 256 a slot; warm scoring 77.5k rows/s.
Loader: subformula lookup indexed (exact), training batch 266 -> 81-86 ms per worker (like-for-like before
about 163 ms); scoring build at 256 a slot 45-47 ms. Validation buffers file-mapped.
Reading (revisable): underfitting is best supported; the rival kind in training explains the generated
cells; a form limit is not excluded and the log Z estimate is a candidate for one.

