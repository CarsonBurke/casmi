---
date: 2026-11-17
line: legacy
arm: one-ordering-over-database-rows-and-written-structures
status: legacy
result: inserting written structures with one bias: e180 C3 +.374, pub C3 +.041 over fused W1+writer, C1/C2 cost under .003 (in-sample bias); headline .5681 -> .5765; row reordering gain is a flag-carried class-prior artefact
topics: generation, writer, shortcut-leakage
parent: 2026-11-17: aligned, the board (refuted), W1 fused with the writer, and an evaluation aligned with the competition
moved_from: ABLATIONS.md line 13623 at b2b89c7b
---
### One ordering over database rows and written structures (2026-11-17)

Question: can one ordering of W1's truth-formula rows and c2's freshly written structures beat ranking rows alone?
Scratch: `data/tmp/aligned_20261116/agents/open-set/` (`prep.py`, `score_group.py`, `score_union.py`,
`fwd_union.py`, `analysis.py`; `report.json`, `per_query.parquet`, `analysis.log`). Predictions were written first
(`predictions.md`, "Open set").

Setup. c2 free-decoded the 2,750 evaluation queries under the truth's formula (`runs/aligned/c2/reach`, 512 draws).
Union per query: the truth-formula shortlist rows in the top 48 by W1 or by the fusion, every such row the writer
wrote, and the writer's top 50 distinct structures (metric key) that are no such row: 169,577 rows and 124,121
written structures. Every candidate got c2's canonical likelihood and fwd-v2's `fwd_ll` and readout by the code
used on rows (`fwd_ll` reproduces the stored row scores at r = .999994; the readout, whose context is the list, at
within-query r .990). A C3 truth is marked as no database structure. Systems: W1; (b) W1 fused with the writer at
lambda 1 (reproduces the official .5681); `c insert`, where rows keep (b)'s order and a cross-fitted linear listwise
model scores each written structure into (b)'s units (5 random halves); `c gate`/`c gbm`, which also reorder the
rows (linear, LightGBM lambdarank). A written structure takes the list position just above the next group row
below it; rows of other formulas keep W1's positions.

Unweighted expected-tie MRR@25:

| cell | n | W1 | (b) | c insert | insert, bias -1 | c gate | c gbm | writer alone | best of (b), writer |
|---|---|---|---|---|---|---|---|---|---|
| e180 C2 | 536 | .840 | .855 | .848 | .866 | .808 | .830 | .546 | .888 |
| e180 C3 | 464 | .165 | .174 | .605 | .548 | .601 | .685 | .592 | .626 |
| np C1 | 40 | .920 | .915 | .912 | .915 | .924 | .915 | .556 | .935 |
| np C2 | 113 | .822 | .877 | .877 | .877 | .865 | .872 | .578 | .900 |
| np C3 | 97 | .449 | .530 | .526 | .532 | .612 | .728 | .492 | .662 |
| pub C1 | 136 | .767 | .791 | .790 | .791 | .769 | .763 | .373 | .808 |
| pub C2 | 779 | .746 | .762 | .753 | .760 | .741 | .739 | .380 | .784 |
| pub C3 | 585 | .318 | .366 | .419 | .408 | .507 | .563 | .381 | .529 |
| headline | | .5415 | .5681 | .5754 | .5765 | .5828 | .6147 | | |

- Thresholds (fixed beforehand: over (b), at least +.10 on e180 C3 and +.03 on pub C3, no C1/C2 cell down more than
  .005). `c insert` as fitted: +.431 [90% +.398, +.465] and +.053 [+.038, +.067], but pub C2 -.009 [-.012, -.005]
  and e180 C2 -.007: the cost line fails. With one bias on written structures (in (b)'s units; chosen on the whole
  set, not cross-fitted) every bias from -2 to -0.5 passes all three: at -1, e180 C3 +.374, pub C3 +.042, worst
  C1/C2 cell -.002 (pub C2), e180 C2 +.011. At -3 pub C3 falls to +.028. The hypothesis survives, on a one-parameter
  in-sample choice with a wide passing range.
- The gain is where the truth is no shortlist row: 309 of 464 e180 C3 queries (`c insert` .655, the writer alone
  .651), 74 of 585 pub C3 (.471 against .575), 1 of 97 np C3. Share of (best of two - (b)) realised by `c insert`:
  e180 C3 .95, pub C3 .32, np C3 none. Headline +.007 to +.008: its pools hold few such queries.
- Rows reordered too (`c gate`, `c gbm`): larger C3 and headline numbers, C1/C2 costs of .02 to .05 (fails the
  cost line). Leaving the written structures out of `c gate` keeps most of it (pub C3 +.085, np C3 +.079 over (b);
  e180 C2 -.046): that part is a reordering of rows by the writer's free-decode score, the readout and the
  database flag, a different lever from the open set, strongest where the truth is a row the writer also wrote
  (pub C3, 320 queries: (b) .524, `c gate` .654, `c gbm` .781, best of two .688). `c gbm` beats the best-of-two
  oracle there; it is cross-fitted by query, and not otherwise audited for leakage.
- The database and NP flags on written structures carry nothing: `c insert` without them is equal to .003 in
  every cell.
- By the truth's nearest known structure (C3, `c insert` minus (b), bands <.6, .6-.7, .7-.85, >=.85): e180 +.34
  (n 49), +.47 (173), +.41 (217), +.52 (25); pub +.13 (31), +.07 (66), +.06 (263), +.03 (225); np none. No e180 or
  pub band without gain, and on pub the gain is largest for the most novel truths; the writer alone falls from .61
  to .37 below .6 on e180.
- Not measured: the writer was given the true formula (reach and group both); the union reads 48 rows a group, so
  a tail row never competes with a written structure (margin rows are under 1% of the learned top 25); a written
  tautomer of an unread tail row counts as a separate wrong entry; 12-21% of C1/C2 truth rows carry no database
  flag by InChIKey14, a labelling asymmetry not chased.
- Cost: reach 584 s wall (539 s decode); group likelihoods 78 s; union likelihoods 97 s; forward 264 s + 309 s; the
  readout's fold map 110 s; prep 1.0 CPU-h (metric keys of the top 100 written a query), ~126k molstore records
  appended.

#### Follow-ups: a writer-only insert, the row reordering audited, the forensic mixture (2026-11-17, CPU)

`data/tmp/aligned_20261116/agents/open-set/followup.py` (`followup.log`, `followup.json`,
`followup_per_query.parquet`), on the same union. Bias nested: on the fitting half's inner cross-fitted scores, the
largest bias of {-4 .. +0.5} with e180 C2 and pooled np/pub C1+C2 each within .003 of (b) (rule fixed beforehand).

Minus (b), unweighted MRR@25 (5 repeats; gbm 2):

| design | e180 C2 | e180 C3 | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 |
|---|---|---|---|---|---|---|---|---|
| insert full, nested bias | +.009 | +.374 | .000 | .000 | +.001 | .000 | -.002 | +.041 |
| insert writer-only, fitted | -.011 | +.341 | -.003 | .000 | .000 | -.005 | -.007 | +.039 |
| insert writer-only, nested bias | +.004 | +.276 | .000 | .000 | +.003 | .000 | -.002 | +.031 |
| gate | -.048 | +.426 | +.010 | -.012 | +.082 | -.022 | -.021 | +.141 |
| gbm | -.031 | +.509 | -.003 | +.007 | +.190 | -.035 | -.020 | +.194 |
| gbm, rows only | -.016 | +.025 | -.003 | +.008 | +.190 | -.034 | -.012 | +.142 |
| gbm, no flags, rows only | -.015 | +.018 | +.007 | -.016 | +.097 | -.037 | -.024 | +.066 |
| gate, fitted at the forensic mixture | +.029 | +.337 | +.027 | +.019 | -.172 | +.007 | +.024 | -.040 |
| gbm, fitted at the forensic mixture | +.005 | +.465 | -.004 | +.015 | .000 | .000 | .000 | +.047 |
| gbm, forensic mixture, rows only | +.004 | +.014 | -.004 | +.015 | +.004 | +.001 | +.003 | .000 |
| rows: (b) + "the writer wrote it", fit on C1/C2 | +.006 | +.005 | +.022 | .000 | +.013 | -.003 | -.002 | +.020 |

- Writer-only insert (no forward score on written structures) at the nested bias passes the three thresholds: e180
  C3 +.276 [90% +.249, +.304], pub C3 +.031 [+.021, +.042] (the interval straddles the +.03 line), worst C1/C2 cell
  -.002. It keeps about three quarters of the full insert's gain. Rule, in (b)'s units, for a written structure
  that is no shortlist row of its formula: s = 3.774 + .1348 wc_gap - .0199 pmi + .5922 wl - .0962 ln_rank - .0714
  margin - .2616 ln_n - .4878 top_row + .7311 bmax - .2086 no_wc, then bias -0.5 (the rule's choice over all
  queries, 5 of 5 splits; the per-half choices were -1 or -0.5); it sits below every group row with b >= s.
  Definitions in `followup.py` (`WRITER_ONLY`). ln_n and the ranks are of a 512-draw decode under the true formula.
- The row reordering does not survive as a result. (a) Without the database/NP flags (dropped, or permuted within
  query: equal) gbm's rows-only gain halves (np C3 +.190 -> +.097, pub C3 +.142 -> +.066) and what is left still
  costs pooled C1/C2 -.021 [-.029, -.013]. (b) Fitted with C3 at .10 of the mix and e180 C2 at .16, gbm's rows-only
  gain on np/pub C3 is +.001 [-.012, +.014], and the linear gate's flips sign (np C3 -.172, pub C3 -.040, C2 up
  .02-.03): the reordering is a class-prior trade carried by the flags, the mechanism of P6
  (docs/history/lb-forensics-2026-11-09.md, 3). What gbm keeps at that mixture is the open set (e180 C3 +.465, pub
  C3 +.047), the same as the insert. (c) "The writer wrote this row", fitted on C1/C2 alone, takes a positive
  weight (+1.6 against b's 1.7 a unit) but moves pooled C1/C2 by +.001 [-.002, +.005]; unseen C3 rows gain +.019
  [+.013, +.026] on np/pub. Real evidence in sign, small, and not shown to help C2.
- Forensic mixture (np/pub C2 .39, n 892; e180 C2 .16, n 536; np/pub C3 .23, n 682; zero stratum .22 at 0; e180 C3
  is in no stratum), value minus (b) [90% stratified bootstrap]: W1 -.023; insert full +.009 [+.006, +.012]; insert
  writer-only +.006 [+.004, +.009]; gate +.015 and gbm +.033 as first fitted, which is the artefact above; fitted at
  the forensic mixture gate +.000 [-.005, +.006], gbm +.011 [+.005, +.017] (open set only); rows + "wrote" (C1/C2
  fit) +.005 [+.002, +.007]. With the low-coverage strata of basis Kc (nn_lib <= .6; C2 n 187, C3 n 137): insert
  full +.011, writer-only +.007. The judge's own error is about .02 a system, and every C3 term here is a simulated
  deletion.

