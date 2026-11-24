---
date: 2026-10-02
line: legacy
arm: eval-audit-against-the-lb
status: completed
result: metric correct, no material leakage; headline composition (2 knobs fit to probes) was the problem; LB-calibrated composition predicted k_np22 0.343 vs LB 0.346 (headline 0.42), NP-last 0.032 vs 0.010; ~0.5 of test is C3/unreachable
topics: eval-protocol, c3-absent-truth, dev-panels
moved_from: ABLATIONS.md line 2172 at b2b89c7b
---
### Eval audit against the LB (2026-10-02)

An independent audit (CPU only, new scripts under `src/casmi/studies/`) found the metric correct and
no material leakage:
- The metric key matches the official function.
- Tie handling is negligible (0.1194 vs 0.1195).
- Ranker folds are grouped by query (= molecule), and saved boosters reproduce the OOF tables exactly.

**The headline composition was the problem.** Its two knobs were each fitted to one probe
(obscurity = 1 to the prior probe, f = 0.22 to the NP-first probe), so neither probe match was
validation. The composition fitted to all five LB scores together (`casmi.studies.lb_calibration`,
chi2 1.8 vs 11 for the headline) is roughly:
- C1 0.2
- popular COCONUT-member C2 0.13–0.15
- unpopular C2 0.1
- the rest (about 0.5) C3 or unreachable truths that score about 0

The non-NP share alone cannot close the gap.

**Held-out confirmation.** Both submissions were predicted before scoring:

| submission | headline predicts | audit predicts | LB |
|---|---|---|---|
| k_np22 | 0.42 offline | 0.343 [0.27, 0.42] | **0.346** |
| NP-last probe | 0.038–0.069 | 0.006 (best fit), 0.032 [0.005, 0.083] posterior | **0.010** |

The k-series ranker's offline gain was mostly a C2-for-C3 trade (np C3 −0.14 ± 0.03), and the test
holds little C2. e7fix_k is pending (predicted 0.313).

**Consequences for how we decide:**
- Score every system against the LB-calibrated composition. Re-run
  `python -m casmi.studies.lb_calibration --rr … --lb …` with each new LB score, and report the
  posterior-averaged paired difference to e7 with composition uncertainty, not only the query bootstrap.
- Weight the np (timsTOF) cells far more. The headline was 96% pub in C2.
- Set `TEST_SPECTRA_COUNTS` to the official distribution (1–16 per molecule, median 3), not the
  placeholder's.
- Build the missing hard cells (C3 with nearest-relative Tanimoto < 0.6, non-member out-of-database
  truths): about half the test, currently invisible offline.
- Don't adopt changes that trade C3 for C2 unless the LB shows a large C2 share.
- Biggest lever: reaching novel structures (generation recall) and ranking them. Inverse-model gains
  (isomer and cross-formula ranking) help both C2 and C3 when the truth is a candidate.
- Data-rule gray area: COCONUT aggregates NPASS, NPAtlas and HMDB collections, so the
  `coconut_collections` count feature and the membership flag encode those sources. Check with the
  host or drop those collections.

