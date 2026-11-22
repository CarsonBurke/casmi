---
date: 2026-11-21
line: omni-full
arm: c2-q-s-fusion-weight-conditioned-on-the-row-s
status: legacy
result: pre-registration only: c2_q late-fusion weight conditioned on the row's reference match (cq-row, cq-gate) on S2o-nbL; predicts board mix +.000 to +.008 (point +.003), C1 pooled -.010 to +.005; ship rule mix >= +.003 and C1 >= -.010
topics: decision-layer-2q, library-matching
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26755 at b2b89c7b
---
### 2026-11-21 · omni-full: c2_q's fusion weight conditioned on the row's reference match · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, out of fold; S2o-nbL's raw OOF score (no ranker refit). The lead asked for a conditioned arm after S2o-nbLq: C3 gained (np +.066, pub +.036), C1/C2 lost (pub C1 -.038, np C1 -.033). The condition must be observable at test time, since class is not. The C1 loss is the thing to beat. librival owns the likelihood-ratio channel for referenced rivals; this arm owns only how c2_q enters, and will take librival's LR as its conditioner when it exists.

**Mechanism under test.** c2_q's per-row offset tracks library-ness (c2fam: +.86 on library rows, exposed or not). So + 2q credits a library rival for having a reference even when the query does not match that reference. The fix: keep c2_q's weight on a library row only when the query matches that row's own references.

**Arms** (conditioned late fusion, script `data/tmp/omnifull_20261120/cq.py`). Within each (query, formula) group the score is z(s) + w(row) z(q), reordered as the served fusion does (`casmi.fusion`).
- **cq-row.** Rows without a library reference get w_nr. A library row gets w_hi if lm_llr ≥ tau, else w_lo. lm_llr is libmatch's reader LLR for that row's own references; it covers 95% of library rows.
- **cq-gate.** The same, but the library-row condition is the query's best lm_llr over its shortlist: a C1 detector.
- Grids:
  - w_nr {1, 2, 3}, w_lo {-1, 0, 1, 2}, w_hi {1, 2, 3, 4};
  - tau at the 25th/50th/75th percentile of the conditioner over np/pub, or +inf (all library rows at w_lo).
  - The served (2, 2, 2) is in each grid. The script asserts that w = 2 reproduces the served fusion's RR exactly.
- Cross-fitted over the 5 formula folds: each fold gets the grid point that maximises the class-mix objective (C1 .22 / C2 .55 / C3 .19, np and pub equal within class) on the other folds' np/pub queries. e180 is never fitted on.

**Known going in:**
- Library rows are 2.1% of shortlist rows.
- S2o-nbLq's C3 gain was not recovered by late fusion at any uniform k, which is why the weight must vary by row.
- On pub C2, the library-rival failure rate is .107 under S2o-nbL + 2q.

**Predictions** (cq-row - (S2o-nbL + 2q), paired, board mix as in nblq_pairs):
- C1 pooled (np + pub): -.010 to +.005, beating S2o-nbLq's -.03 to -.04.
- C3: np +.01 to +.04, pub +.005 to +.025, e180 -.005 to +.01. A row-conditioned fusion recovers part of the ranker's C3 gain, not all, because the ranker also used other features.
- C2: pub -.005 to +.010, np -.010 to +.020, e180 -.010 to +.005.
- Board mix +.000 to +.008, point +.003.
- The cross-fitted parameters put w_lo below w_hi in at least 4 of 5 folds, i.e. the fit discounts unmatched library rows. If they do not, the mechanism is wrong whatever the RR.
- cq-gate does no better than cq-row on board mix (within ±.003) and worse on C2. A query-level gate cannot tell the truth's matched reference from a rival's unmatched one.

**Decision rule.** The arm becomes a ship candidate (S2o-nbL with a conditioned fusion; the boosters unchanged, serve.json's fusion changed) only if all three hold:
- board mix at least +.003, with the interval's lower bound above -.002;
- C1 pooled at least -.010;
- the w_lo < w_hi direction holds in at least 4 of 5 folds.
Otherwise the + 2q fusion stays, and the conditioner waits for librival's LR.

**Price.** CPU, no refit: 2 arms × 192 grid points, each one fused scoring and one RR pass (about 3 s), about 20-25 minutes of one core, under 2 GB. Niceness 0, agents.slice.

