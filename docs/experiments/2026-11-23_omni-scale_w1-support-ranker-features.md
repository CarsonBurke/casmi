---
date: 2026-11-23
line: omni-scale
arm: w1-support-ranker-features
status: completed
result: "e-m1:mk-sup (fwd-v2's matched, H, eta as features) vs served ref+2q @300: board -.0005 [-.0099, +.0069], np/C3 +.018 [-.013, +.052]; fails the qf rule, fwd retrain next"
topics: ranker-gbdt, forward-model, spectrum-density
parent: 2026-11-23_omni-scale_w1-rank-losses-predicted-support.md
code: data/tmp/omniscale_20261121/w1support (support.py, read.py, ranker_jobs.sh); ranker lab .worktrees/ranker 3e427859
runs: mlq 24146 (export), 24177 (variant), 24178 (fit), 24182 (read)
---

## 2026-11-23: w1-support-ranker-features (omni-scale)

**Question.** Do fwd-v2's support terms (matched mass, entropy H, noise share eta) gain as learned ranker features
where a fixed renormalisation (probe 3 of [w1-rank-losses-predicted-support](2026-11-23_omni-scale_w1-rank-losses-predicted-support.md)) lost?

**Predictions.** R1-R4 and the decision were registered before the export (data/tmp/omniscale_20261121/w1support/prediction.md).
Treatment: variant mk-sup is mk plus each term's six per-query contexts. Control: e-m1:mk. Both use the same recipe, family folds and seed.


**Export (mlq 24146).** fwd-v2's support terms over the whole W1 pool:
- 1,371,319 candidates and 3,373,146 acquisitions, 1,545 s;
- fwd_ll corr with fwd_v2_pk .999993;
- 516 rows null on both sides.

**Fit (24178) and read (24182).** matched, H and eta each enter with the lab's six per-query contexts, on mk,
fitted out of fold by family and read @300. Predictions were registered before the export
(w1support/prediction.md).

The results are paired against the served ref+2q, as 95% family bootstrap intervals:
- board: -.0005 [-.0099, +.0069];
- C1+C2: -.0040 [-.0148, +.0038];
- np/C3: +.0183 [-.0129, +.0519].

Against ref at its own held-out w, the board reads +.0053 [-.0047, +.0149] and np/C3 +.0238 [-.0052, +.0570].
ref's held-out w underperforms ref+2q by .0058, so the served rule is the fair reference.

**Reading.** The qf rule fails, and np/C3's interval includes 0. By the registered decision, learned use of the
support terms is not the lever, and the fwd retrain with sparse-target augmentation is next
(w1retrain/prediction.md). That retrain is priced and pre-registered, and its loader profile is measured. np/C3's
point (+.02) is where the losses concentrate, and it is the gain the retrain's np/C3 prediction is read against.
