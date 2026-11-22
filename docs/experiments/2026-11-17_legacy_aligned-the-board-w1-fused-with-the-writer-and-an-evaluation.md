---
date: 2026-11-17
line: legacy
arm: aligned-the-board-w1-fused-with-the-writer-and-an-evaluation
status: legacy
result: guessing board refuted (sequential-own -.004); W1+writer fusion headline .5415 -> .558 (w0), .574 (c2); np_share .85 lifts S1 other .528 -> .626; whole-bucket writer RR@25 .53-.72, top-256 keeps .94-1.00
topics: writer, catalogue-prior, ranker-gbdt
moved_from: ABLATIONS.md line 13490 at b2b89c7b
---
## 2026-11-17: aligned, the board (refuted), W1 fused with the writer, and an evaluation aligned with the competition

Predictions and outcomes: `data/tmp/aligned_20261116/predictions.md`; scripts and reports `data/tmp/aligned_20261116/union/`.

**The board (guessing game; commits a3032d5, fe9d918; job 21042, run b1).** One conditional p(structure | spectra,
formula, board): up to 8 whole candidate structures in the memory, each open or ruled out; training reads the truth
given a board of the network's own best 8 of 20 same-formula candidates, at a turn its own game reaches, drawn in
proportion to 1 / (turn + 1); the list is emitted by guessing, ruling out, guessing again. 1,000 updates from ws0
step 12,000 (417 s in all).
- S1 slice RR sel, own / sequential / board: .688 / .567 / .580 at the start (board embeddings untrained), .683 /
  .681 / .683 at 500, .691 / .687 / .688 at 1,000 (other .537 / .530 / .532).
- Training: the board takes .30 nats off the truth's NLL where the truth is on it, .53 on turns with a guess ruled
  out (5-6% of turns), .68 where the truth is off it; list top-1 .88 (measured .92, synthesised .83).
- Supported: the board trains and changes no held-out ranking in 1,000 updates (sequential - own -.004; predicted
  +.000 to +.015). Ruling out a miss renormalises a posterior and cannot reorder it, so a gain here could only come
  from misspecification the board repairs; none showed. Not run longer.
- An earlier submission (b0, 6,000 updates in four slices) never trained: wrong interpreter path, a buffer left on
  the CPU, then out of GPU memory beside a 17 GB job.

**What the writer writes (w0, CPU).** Merging w0's written structures (top 256 of 1,024 samples) with W1's
same-formula shortlist rows under one likelihood gives the written-only MRR@25 (e180 C2 .579; rows alone .744):
82-91% of the distinct structures it writes are not database rows, and its most probable one is a row on .55-.85 of
queries. Rows first, written structures behind: at or above rows alone in 6 of 8 cells. The writer has not learnt
which structures exist.

**W1 fused with the writer's likelihood (w0, job 20927's scores; CPU).** W1's truth-present formula groups reordered
by z(W1) + lambda x z(writer_canon), z within (query, formula):
- Headline (obscurity weights, non-NP mix .22): W1 .5415; lambda .2 .550, .5 .556, .75 .558, 1 .557, 2 .535.
- Unweighted paired at lambda 1, 2,750 queries: +.0245 (CI90 .020 to .030); np C3 +.069, pub C3 +.051, np C2 +.036,
  e180 C2 +.027, e180 C3 +.015, pub C2 +.005 (CI spans 0). `writer_pmi` is worse (.549 at best).
- Lambda was read on these queries (one parameter, a smooth curve). Predicted +.000 to +.012: wrong, W1's forward
  features do not hold what the generator's likelihood holds. No query structure was a w0 target in any form.

**The evaluation was not aligned with the competition.** The de novo corpus behind the prior left out every query's
structure (0 of 3,632 query keys among 8,378,423 rows), so a C1/C2 truth was never met even as a bare structure;
97% of those truths are in the corpus's mined source and would have been rows. In the competition the truths are
mostly rows of the database we train on.
- `data/aligned/wpack2`: the pack with 2,453 catalogued truths appended to the prior (C1/C2 evaluation queries; S1
  queries the database holds) as formula-only rows. No measured spectrum of theirs trains; C3 stays out.
  `data/aligned/synth2`: synthesised spectra over the whole new prior (building). Recipe field `np_share`: the share
  of prior-row draws spent on the natural-product rows (383,442 of 8,380,876).
- Membership is a signal by itself: on W1's shortlist .525 of true rows and .139 of the others are prior rows (S1
  lists: truths .938, rivals .194). Writer + beta for a prior row, fused with W1 at .75: beta 0 .5583, 1 .5615, 4
  .5643, 8 .5637, rows-first .520. It moves weight between classes: at beta 4 e180 C2 .864 -> .891 and pub C2 .736
  -> .746 while np C3 .516 -> .499 and pub C3 .362 -> .343. Its worth on the hidden set depends on the C3 share.
- Not measured yet: a writer trained on the aligned stores; whether weighting the catalogue helps measured queries.

**Astra 6.2 consult** (problem and measured facts only, no code; `astra_prompt.md`, `astra_answer.md`): the
renormalisation argument above; an exact expected-reciprocal-rank estimator for a pointer over database rows by an
exponential race (not built); a gate between a pointer over rows and the open writer as the stated form of rows
first; its fragment-join scorer is fwd-v2's readout.

**The writer on the aligned stores, catalogue-weighted (runs c0-c3; jobs 21046, 21047, 21050, 21051, 21054).** One
job each, 3,000 updates (~440 s), from ws0 step 12,000 on `wpack2` + `synth2`; `np_share` is the share of prior-row
draws spent on the natural-product rows. S1 slice own RR e180 / other / sel, dev nll e180 / other:

| run | from | np_share | e180 | other | sel | nll e180 | nll other |
|---|---|---|---|---|---|---|---|
| ws0 | step 12,000 | - | .850 | .528 | .689 | 4.10 | 10.05 |
| c1 | ws0 12k | 0 | .853 | .564 | .708 | 3.78 | 9.44 |
| c0 | ws0 12k | .5 | .853 | .606 | .729 | 3.87 | 8.08 |
| c3 | c0 3k | .5 | .857 | .618 | .738 | 3.94 | 8.04 |
| c2 | c0 3k | .85 | .872 | .626 | .749 | 3.68 | 7.19 |

- Catalogue weighting: +.042 other over uniform at equal updates, nothing lost on e180. The slope falls: +.078 over
  the first 3,000 weighted updates, +.012 to +.020 over the next.
- c1's own +.036 over its start is not attributed (whole synth store, truths as rows, or 3,000 more updates).
- c2 on W1's shortlist: writer_canon alone .398 headline (w0 .299). Fused, W1 + lambda x z(writer_canon): .569 at
  .75, .574 at 2 (W1 .5415; w0 fused .558). Unweighted paired at lambda 1 +.026 (CI90 .022 to .030); np C3 +.081,
  np C2 +.055, pub C3 +.049. The membership bonus adds nothing to c2. Lambda read on the same queries.
- Not shown: how much of the S1 gain is the truths being catalogue rows against the catalogue's chemistry being
  better learnt (the C3 cells, whose truths are not rows, also gained on the shortlist, which points at the second).
- c4 (3,000 more from c2 at .85; jobs 21058 / 21059): S1 e180 / other / sel .862 / .640 / .751, dev nll 3.78 / 7.15.
  Cross-fitted fusion weight (a random half chooses lambda, the other is read; 200 halvings; unweighted
  expected-tie RR@25, W1 .5714): w0 +.0235, c2 +.0355, c4 +.0339 (in-sample within .001 of each). What the writer
  adds to W1 stopped growing between c2 and c4 while S1 other still rose .626 -> .640; every restart first loses
  ground (c4 at 1,000: other .606) under a fresh warm-up at 2e-4.
- W1 + a z(writer_canon) + b z(writer_prior) on c4, a in {1.5, 2, 3}, b in {-1 .. 1}: best at b = 0 or within .0002
  of it. The likelihood as the writer gives it is the mix; neither more nor less of its prior term helps.

**The writer over whole same-formula buckets, no cascade in front (jobs 21069, 21070; `casmi.aligned.score --lists
bucket`, store `data/aligned/cands_bucket`; `data/tmp/aligned_20261116/agents/whole-bucket/`).** `writer_canon` of
every identity the 91M-row database holds of the truth's formula (isomer-store representatives, one drawing each),
true formula given, 700 queries (all np, 300 pub C2, 150 e180 C2, seed 0). c4/best.pt is step 6, so c4 here is c2 +
6 updates (c2's own read agrees within .013 in every cell); c4's step-3,000 weights are unread, and job 21059's
"c4" shortlist read was of the same step-6 file. Unweighted; RR@25 with CI90 by query bootstrap.

| cell | n | bucket median | RR@25 | top-1 | in top 25 / 64 / 256 | members + truth | best drawing | W1 | W1 + 2 z(writer) |
|---|---|---|---|---|---|---|---|---|---|
| np C1 | 40 | 1,104 | .539 (.43-.65) | .450 | .775 / .850 / .950 | .713 | .663 | .920 | .923 |
| np C2 | 113 | 767 | .590 (.53-.65) | .442 | .894 / .920 / 1.00 | .720 | .690 | .822 | .879 |
| np C3 (truth left in the bucket) | 97 | 884 | .535 (.47-.60) | .381 | .866 / .928 / .938 | .656 | .579 | .449 | .546 |
| pub C2 | 300 | 480 | .531 (.49-.57) | .383 | .890 / .940 / .983 | .682 | .551 | .769 | .777 |
| e180 C2 | 150 | 3,474 | .717 (.67-.76) | .573 | .967 / .973 / .993 | .987 (oracle: no truth is a member) | .717 | .850 | .872 |

- Thresholds: e180 C2 .717 (refuted under .55) and top-64 recall .937 over all 700 (refuted under .85; np C1 .850,
  CI90 .75-.93) are not crossed. As a ranker the single pass is .15-.38 under W1 on every C1/C2 cell (paired
  writer - fused: e180 C2 -.155, pub C2 -.246, np C2 -.289, np C1 -.384; all CIs exclude 0). It holds as a filter:
  top 256 keeps .94-1.00 of truths.
- By bucket size (all cells): under 300 .630, 300-1k .558, 1k-3k .542, 3k-10k .572, over 10k .579: size is not what
  costs. By catalogue members in the bucket: 0-5 .687, 6-25 .630, 26-100 .496, over 100 .443.
- Members + truth: +.13 to +.17 on np and pub C2. Of the rivals above the truth 10-34% are catalogue members (np C2
  .32, pub C2 .34, e180 C2 .01), 11-40% prior rows (12% of bucket rows are): most are bulk rows the writer never met.
- `best drawing`: the truth's best-scored drawing on hand (its representative or a tautomer on W1's shortlist)
  against the same rivals. Where the representative's drawing differs from the corpus's (np C1 11 of 40, np C2 17 of
  113, np C3 12 of 97, pub C2 31 of 300) RR is .01-.15 on np; job 21059's .676 np C2 on the shortlist rows was the
  best of ~2.7 true drawings a query. One drawing per identity understates the writer; an upper reading, since
  rivals keep one drawing.
- The same score on W1's truth-formula shortlist rows (+ the truth) is lower than on the whole bucket (np C2 .548,
  bucket and made rows together .511): generated rows are harder rivals than database rows.
- Cost: 2,205,672 reads in 140 GPU-s with compile (c2 105), steady 22k rows/s at 1.25 GB; spelling .19 CPU-ms a
  structure. At 1/8 on a T4: ~2.8k rows/s, about 1.1 s a query at this draw's 3.2k rows a query (inferred, not run).
- Scope: the true formula and adduct are given (W1 infers the formula: W1 inside the truth's formula is within .02 of
  W1). C2 truths are prior rows the writer met as bare structures (91 of 113 np C2 by key: RR .686 against .193 for
  the 22 whose database key differs from the appended one); whether hidden truths are as aligned is not shown.

