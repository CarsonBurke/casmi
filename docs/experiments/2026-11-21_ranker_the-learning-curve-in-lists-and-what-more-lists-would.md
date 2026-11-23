---
date: 2026-11-21
line: ranker
arm: the-learning-curve-in-lists-and-what-more-lists-would
status: completed
result: dev np MRR still rises from 12.5 to 100% of the training lists (evidence-only .607 to .742, all features .745 to .876, +2q); pub lists buy less per list; more lists need cross-fit producers (supply/NOTES.md)
---
### 2026-11-21 · ranker: the learning curve in lists, and what more lists would cost · read, costing

Lead (e8daf2ec). Curve: `diag/list_curve.py` → `diag/bound/list_curve.json`. CPU, 564 s, 2.9 GB anon. Supply:
`supply/NOTES.md` (a research pass over the roster, the served path's receipts and the cross-fit plan; M measured,
E estimated, as marked there).

**Curve.** The evidence bound's out-of-fold setup:
- e-m1's capacity, unweighted LambdaRank, full lists, e-m1's family folds.
- Each fold's np + e180 training queries are subsampled as nested subsets, stratified by pool (one random order).
- The held fold is always scored whole.
- The 100% points reproduce the bound's A-oof and A-all-oof exactly.

| training lists a fold (+2q) | 87 | 175 | 350 | 700 | 700 + all pub (1,772) |
|---|---|---|---|---|---|
| evidence-only, np | .607 | .675 | .717 | .742 | .762 |
| evidence-only, np/C3 | .612 | .630 | .677 | .699 | .713 |
| all features, np | .745 | .817 | .832 | .876 | .887 |
| all features, np/C3 | .589 | .650 | .669 | .750 | .774 |
| all features, e180/C2 | .862 | .896 | .901 | .909 | .902 |

- **Still rising at 100%.**
  - Evidence-only np gains +.068, +.042 and +.025 per doubling, diminishing but not flat.
  - All features gain +.072, +.015 and +.044. Single steps are noisy: one subsample order, np n=250 and np/C3
    n=97, so the per-step SE is about ±.02.
  - np/C3 with all features gains +.081 on the last doubling.
- **Lists from another population buy less per list.** Adding every pub list multiplies training lists by 2.5 and
  buys np +.011 to +.020 and np/C3 +.014 to +.024. A within-population doubling bought +.025 to +.044. e180/C2
  doesn't move.
- **Reading.** List volume is a lever, and np-like lists are what count. Extrapolating the evidence-only slope, one
  more doubling of np-like lists is worth about +.02 to +.03 on np at fixed capacity. That is the same size as the
  class-oracle ceiling of a class-aware decision layer (+.0125 boardw, +.10 np/C3), and it compounds with it.

**Supply (the research pass; E unless marked).**
- **The binding constraint is in-sample component scores.** The served inverse, forward and c2 trained on every
  non-eval spectrum. c2's PMI AUC is .989 in sample against .827 held out (M, ABLATIONS:21077). So roster training
  bags (~300k) give lists the ranker would learn to over-trust.
- **Clean or nearly clean lists:**

| source | lists | clean for | cost |
|---|---|---|---|
| series panels, dev role: np 1,488 (NP chemistry, mixed libraries) + enveda 1,550 (timsTOF) | 3,038 | omni-kin2 and the guard-clean inverse only | 3.9 GPU-h + 26 CPU-h on the served path, plus a guard-clean forward fit (23–26 GPU-min, prepared, not run) and c2 (88–114 GPU-min) |
| validation structures | 1,599 (764 keys) | every served component (c2 inferred) | 2.1 GPU-h, 13 CPU-h; C2 only; used for checkpoint selection |
| other acquisitions of dev truths | 4,980 (2,222 dev keys) | every served component | 6.4 GPU-h, 42 CPU-h; same structures as dev, so they must share the dev query's family fold. Acquisition variety, not structures |

- **Per 1,000 lists on the served path:** 1.29 GPU-h and 8.4 CPU-h (M from the 128-bag enveda-series pilot ×7.8;
  analog search is 4.6 CPU-h of it), and about 260 GB of transient packs.
- **C3 is buildable only for NP chemistry.** The truth is one edit from a catalogue seed for 1,149 of 2,000
  np-panel bags, but for 1 of 2,000 enveda-panel bags.
- **Beyond about 10k lists, the components must be cross-fitted first.** A 20k-bag holdback costs 105–169 GPU-min
  for the forward and writer fits and writes; five-fold fits 12–17 GPU-h (E, `.worktrees/bench/docs/bench-crossfit.md`).
  About 30 GPU-h and 170 CPU-h for 20k out-of-fold lists (E).
- **Excluded:**
  - MassSpecGym, which is NIST-filtered and 99% corpus structures;
  - GNPS MULTIPLEX: 83% relabels, synthetic, and catalogue-absent truths that would give in_pubchem = 0, a value no
    real C2 truth has;
  - fresh/v1, the only prospective confirmation panels;
  - the embargoed sets.

**Recommendation.**
- The np series panel first. It is the most np-like source, its C3 is buildable for 57% of bags, and its guard-clean
  inverse exists.
  - Before it, the guard-clean forward and c2 refits run: about 2 GPU-h with the panel's served path.
  - Prediction at fixed capacity: about one more doubling of np-like lists, so np +.02–.04 and np/C3 +.03–.06
    out of fold.
- The enveda panel and the validation structures add C2 lists cheaply.
- The building is upstream work (bench and omni-full own the served path). The ranker's part is the fit and the
  family folds over the joined lists.
