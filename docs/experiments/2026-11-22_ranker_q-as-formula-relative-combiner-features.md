---
date: 2026-11-22
line: ranker
arm: q-as-formula-relative-combiner-features
status: completed
result: q as formula-relative ranker features fails "beat q"; at the release rung @300 (re-read; first read was at @1500 by a bare-name default) e-m1:mk-qf at held-out w vs e-m1:mk +2q board -.0127 [-.028,+.001], C1+C2 -.0249 [-.042,-.011], np/C3 +.064; ql-qf C1+C2 -.0011 [-.010,+.008] (the @1500 list-term cost does not hold); board-mix follow-up closed (omni-full A4h)
topics: ranker-gbdt, likelihood-q, decision-layer-2q, training-recipe
---

## 2026-11-22: q as formula-relative combiner features (ranker)

**Question.** From the lead (casmi-ce), after the 2q read: "any gain has to beat q itself". The cheapest test is q
entering the combiner as features. It is priced on CPU over stored scores, with held-out folds.

**Prior art** (`casmi.records find`):
- `2026-11-21_omni-full_s2o-nbl-c2q-c2-s-q-inside-the-ranker-results.md`. Raw c2_q with casmi.rank's six contexts:
  board -.010 [-.021, +.001]; C3 up, C1/C2 down.
- `2026-11-21_omni-full_c2-q-s-fusion-weight-conditioned-on-the-row-s.md`. Row-conditioned fusion weights: null.

This arm tests what those left open. 5 of the 6 contexts compare q's level across formulas, while q is a likelihood
within a formula (H).

**Design.** Scratch: `data/tmp/ranker_20261121/diag/qfeat/`. PREDICTIONS.md was written before any fit, with its
addenda dated.
- `build.py`: per lab row, the bench's q (c2_columns' c2_q). Within each (query, formula) group it computes `q_fz`,
  `q_fgap` (q minus the group's best) and `q_frank`. For mk-ql it adds `q_lz`, q's z over the whole list.
  - q is present on .983 of rows.
  - c2_columns itself can't run any more, because its reread table is gone from disk. It feeds only pmi and prior.
- `lab.py variant mk-qf|mk-ql --parent mk --raw`: the new `--raw` flag (6224a2bf) enters the columns as-is. Each arm
  is the e-m1 recipe at about 1,070 s of CPU.
- `read.py`: each arm A is read at A + w·q for w in {0, .5, 1, 2, 3}.
  - w is chosen on one half of the families (np and pub together, board mix) and read on the other, both ways round.
  - It is paired against e-m1:mk + 2q, with a 95% family bootstrap.
  - A subagent red-team found no defects.
- `decomp.py`: twoq's places/within 2x2 against ref.

**Re-read at the release rung (2026-11-23).** The read above called `lab.scores_of("e-m1:mk")` without a rung,
which read each fit's last rung, @1500. Decisions on e-m1 are taken at the release rung, @300
(`2026-11-21_ranker_the-release-rung-for-e-m1-read.md`). `scores_of` now refuses a bare arm name (0623ac22). The same
read at @300 (`diag/qfeat/read.py _r300 e-m1:mk@300 e-m1:mk-qf@300 e-m1:mk-ql@300`, `read_r300.json`, 17 s):

| arm at held-out w (picks) | board | C1+C2 | np/C1 | pub/C1 | np/C2 | pub/C2 | np/C3 | pub/C3 |
|---|---|---|---|---|---|---|---|---|
| mk-qf (1, .5) | -.0127 [-.028, +.001] | -.0249 [-.042, -.011] | -.025 | -.023 | -.015 | -.036 | +.064 | +.009 |
| mk-ql (.5, 1) | -.0177 [-.035, -.002] | -.0259 [-.043, -.012] | -.038 | -.046 | -.013 | -.026 | +.023 | +.008 |
| ql - qf | -.0050 [-.016, +.005] | -.0011 [-.010, +.008] | | | | | | |

- The decision stands, more clearly: neither arm beats e-m1:mk + 2q, and C1+C2 costs about twice what it did at @1500.
- ref's own held-out w is 2 and 3 (board -.0058 against w = 2): served 2q is still about right.
- P3's H criterion no longer holds: at @300, ql - qf on C1+C2 is -.0011 with its interval covering 0. The list-level
  term's extra cost was a property of the 1,500-round fits. The diagnosis below (one within-formula trust strength
  fits neither class) is unchanged; the @1500 tables are kept as first read.

**Results at @1500, as first read** (board mix; np and pub at C1 .22 / C2 .55 / C3 .19 of .96; obscurity-weighted):

| arm at held-out w (picks) | board | C1+C2 | np/C1 | pub/C1 | np/C2 | pub/C2 | np/C3 | pub/C3 | e180/C2 |
|---|---|---|---|---|---|---|---|---|---|
| mk-qf (1, 1) | -.0044 [-.015, +.006] | -.0175 [-.027, -.009] | -.013 | -.059 | -.009 | -.011 | +.091 | +.007 | -.002 |
| mk-ql (1, 1) | -.0123 [-.026, -.000] | -.0267 [-.041, -.015] | -.038 | -.069 | -.020 | -.012 | +.092 | +.001 | -.002 |
| ql - qf | -.0079 [-.017, -.001] | -.0092 [-.021, -.001] | | | | | | | |

- ref's own held-out w is 2 on both halves; served 2q is not miscalibrated.
- At w = 2, qf scores -.024 [-.043, -.007].
- Raw, at w = 0, qf beats ref raw by +.012.

**Decomposition** (qf against ref, at the same w):
- **Places:** about -.0015 at every w. The features do not move which formulas rank where.
- **Within at w = 0:** +.013 board (np/C3 +.108, np/C1 -.023). The ranker gets less than half of fusion's own
  within-formula gain from q: ref + 2q over ref raw is +.028.
- **Within at w = 2:** -.023. Fusion on top double-counts q.
- ql shows the same pattern.

**Against the predictions:**
- P1 held: qf's board, -.0044, is in -.008 to +.006. It fails the rule.
- P2 held only in part.
  - The C3 gain was larger than predicted (np/C3 +.091 against +.01 to +.05).
  - pub/C1 fell by more than .02 (-.059). By the registered test, that refutes H as the explanation of C1's cost.
- P3 met the registered H criterion: ql - qf on C1+C2 is -.009, CI below 0. q's list-level, cross-formula term does
  hurt. But q_lz correlates .92 with q_fz, and qf alone still costs C1/C2, so H is at most a small part of the cost.
- P4 held: w = 1, below 2.

**Diagnosis.** The trade sits wholly in how strongly q is trusted within a formula. On C3 the truth has no library
rival and q's order is right. On C1/C2, `2026-11-21_omni-full_c2-s-q-and-familiarity-on-base-failed-queries.md`
found that c2_q prefers the truth's close library rivals: an offset of +.73 SD on pub C2, concentrated at rival
Tanimoto >= .6. One trust strength fits neither class. The class can't be seen when a list is served, and the
row-conditioned weights were null (omni-full cq-row/cq-gate).

**Board-mix follow-up: closed.** e-m1 trains at CLASS_MIX, with C3 at .39, twice the board's .20.
- The registered follow-up was e-m1-bm:mk and e-m1-bm:mk-qf.
- `records find` then found `2026-11-20_omni-full_an-omni-centred-readout-in-place-of-stage-2.md`: A4h, trained
  at the board mix, was -.001 against stage2_q; "class weights only slide the C3 vs C1/C2 point".
- With B3 at about .08, the lead closed the follow-up. e-m1-bm:mk was fitted (844 s) and not read. mk-qf at the
  board mix was not run. The arm `e-m1-bm` stays in lab.py (0d8126ef).

**Decision.** "Beat q" through combiner features is closed for the ranker line: neither formula-relative nor
list-level q features beat e-m1:mk + 2q. The lever is in q itself: its preference for close library rivals. The lead
routes that to the q-replacement read (w0 against c2_prior; npchem with gen).

**Price.**
- Three CPU fits ran: mk-qf (808 s wall, 3,556 CPU-s), mk-ql (1,091 s, 4,202 CPU-s) and bm:mk (857 s, 3,626 CPU-s;
  not read). Anonymous memory peaked at 1.9-2.9 GB.
- That is 3.2 CPU-h against the 2.4 CPU-h priced. The overrun is bm:mk, which the follow-up added.
- Each read took about 35 s. GPU: 0.
