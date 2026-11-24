---
date: 2026-11-21
line: omni-full
arm: c2-aware-analogue-read-pre-registration
status: legacy
result: pre-registration only: S2o-nb (analogue features withhold own structure) vs S2o-lm; predicts NP C2 +.02 to +.06, NP C1 -.08 to 0, e180 C2 0 to +.03; read in c2-aware-analogue-read-results
topics: analogs, library-matching, neural-ranker
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25862 at b2b89c7b
---
### 2026-11-21 · omni-full: C2-aware analogue read · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, readout recipe, out of fold, each arm read raw and with the served +2q c2 fusion. Written before any neighbour-only feature or arm was computed.

**Why.** The anatomy found NP's present-truth failures are mostly a measured rival against an unmeasured truth. The analogue channel prefers the rival in 95% of NP C2 failures. A library candidate is usually one of its query's 25 analogues itself, so it scores sim × Tanimoto 1. A C2 truth never is: its own structure is withheld by the search, and it has no spectra anyway.

**Build.**
- `casmi.analogs.analog_features(withhold_own=True)` scores every row against its query's analogues other than its own structure (same ik14). The analogue search is unchanged: W1's `data/eval_v2/analogs_k.parquet`, 25 per query.
- The script first reproduces the served ana_* from that search, so served and neighbour-only differ only by the withholding.
- Output: anb_* (max, wmean, t1, tmax5, s1) and ana_self = ana_max − anb_max, the self-match excess.
- One approximation: withholding leaves 24 analogues where an unmeasured candidate is read against 25. The 26th analogue would need a new search, and it rarely sets a max.

**Arms.**
- S2o-nb: S2o-lm with ANA replaced by ANB. The self-match excess is dropped from the analogue channel. A candidate's own reference stays where it is C1 evidence: LM, libmatch's calibrated reference reader.
- S2o-nbs: S2o-nb + ana_self as a family of its own (ANS). The ranker may relearn the self-match. This is the control that tells whether the gain comes from the footing or from losing information.

**Predictions** (S2o-nb − S2o-lm, RR, +2q; raw the same within .01):

| pool / class | S2o-nb − S2o-lm | S2o-nbs − S2o-lm |
|---|---|---|
| NP C2 (113) | +.02 to +.06 | .00 to +.03 |
| NP C2, failure rate with a library rival (.34 now) | .18 to .28 | .25 to .34 |
| NP C1 (40) | −.08 to .00 | −.02 to +.02 |
| e180 C2 (536) | .00 to +.03 | .00 to +.02 |
| pub C1 (136) | −.05 to .00 | −.02 to +.02 |
| pub C2 (779) | .00 to +.02 | .00 to +.01 |
| C3, any pool | ±.01 | ±.01 |

- The analogue channel (now anb_max) prefers the rival in at most 60% of NP C2 failures with a library rival, down from 95%.
- Its familiarity gap (how often it prefers a library vs a non-library best non-truth row) shrinks from .4-.5 to under .15 on both pools.
- C1 losses stay small, because LM still reads the candidate's own references. If NP C1 falls by more than .08, LM does not carry the self-match, and the excess has to come back through its own reader.
- S2o-nbs recovers most of S2o-lm's C1. Given the self-match as a feature, the ranker relearns part of the C2 bias, so its C2 gain is about half of S2o-nb's.
- Failure modes I'd read as a miss:
  - (a) NP C2 does not move. Then the ranker's library bias rides on LM and PRIOR's in_library rather than on ANA.
  - (b) NP C2 moves but C1 drops by more. Then the fix needs the regime posterior (the excess as evidence scaled by P(C1 | q)), not removal.

**Addendum, before its fit (S2o-nb and S2o-nbs read, S2o-nbc not).** S2o-nbs relearned the C2 bias in full, so the self-match cannot be handed to the ranker as a free feature. S2o-nbc gives it back as C1 evidence only:
- Feature: ana_self_r = ana_self × P(R | q), family ANC. P(R | q) is the regime gate's balanced, out-of-fold posterior (S2o-lm's v2 gate, the readout's formula folds).
- Caveat: the gate for one fold is trained on the other folds' labels, which then train the readout. This is the usual second-order stacking leak.
- Predictions, +2q, against S2o-lm:
  - NP C2 +.02 to +.04: most of S2o-nb's gain. The gate's R-vs-F AUC is .95 on NP, so P(R | q) is low on C2 queries.
  - NP C1 −.02 to +.01: most of S2o-nb's C1 loss recovered.
  - e180 C2 within .005 of S2o-nb.
  - Mix +.003 to +.010.

