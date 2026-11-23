---
date: 2026-11-22
line: ranker
arm: c1-provenance-masks
status: completed
result: the served model barely leans on same-provenance references; own-collection mask boardw -.0024 [-.0041,-.0011], own-domain -.0021 [-.0051,+.0004]; pub/C1 -.013 and +.014; the predicted own-domain collapse (-.10 to -.20) did not happen
topics: ranker-gbdt, library-matching, shortcut-leakage
scratch: data/tmp/ranker_20261121/c1_loco/
---

## 2026-11-22: C1 plan step 1, lib_* under provenance masks (ranker)

**Question.** C1 plan step 1 asks whether the served model's C1 accuracy rests on references from the query's own collection or its own instrument domain. If it does, the model would fail on a board whose C1 truths are referenced only from elsewhere.

**Method.**
- `c1_loco/render.py` re-renders lib_sim_max, lib_sim_mean and lib_frag_max on every shortlist row under three masks:
  - served: reproduces data/eval_v2/scores/library_k.parquet to 1e-12;
  - own-lib: minus every reference from the query's own collection;
  - own-dom: minus every reference from any of the query's instrument domains.
- `lab.py variant` turns each into a prepared matrix, recomputing the derived contexts.
- `c1_loco/read.py` scores them with e-m1's stored fold boosters at 300 rounds, out of fold: the deployed model fed deploy-like inputs, not a model retrained under the mask.
- The reference is c1-served itself. A ~1e-12 summation-order difference flips a `lib_sim_mean_pct` tie on 6 of 1.37M rows, so the stored e-m1@300 is not an exact control. Reading against c1-served keeps the render path identical, so only the mask differs.

**Predictions** (before the read) against outcomes, as paired deltas against c1-served with 95% family-bootstrap intervals:

| prediction | outcome | |
|---|---|---|
| own-collection pub C1 +.01 to +.04 | -.0133 [-.0271, -.0023] | miss, opposite sign |
| own-domain pub C1 -.10 to -.20 | +.0142 [-.0119, +.0424] | miss, no collapse |
| np C1 about flat | own-lib +.000; own-dom +.0125 [.000, +.039] (n=40) | hit |

Other cells:
- pub/C2: own-lib -.007, own-dom -.014.
- pub/C3: -.005.
- e180/C2: -.007 (both masks).
- e180/C3: -.009.
- np/C2 and np/C3: .000.
- boardw +2q: own-lib -.0024 [-.0041, -.0011], own-dom -.0021 [-.0051, +.0004].

**Diagnosis of the miss** (pub/C1 rows, lib_served against lib_own_*):
- Only 51% of pub/C1 truth drawings have any served library match. The prediction assumed most C1 truths are found through their library match.
- Own-collection references are never a truth's match. Under own-lib, no truth loses a match and the truth's mean lib_sim_max drop is 0. Only rivals change (0.2% of rival rows lose their match). The -.013 on pub/C1, and the -.005 to -.010 on C2, C3 and e180 where truths have no library match, come from rivals' lib_* and their derived contexts moving. They are not the truth losing evidence.
- Under own-dom, 22% of pub/C1 truth drawings lose every match (mean lib_sim_max drop .19). The share of lists where the truth holds the top lib_sim_max falls from .61 to .51. Yet MRR does not fall (+.014, CI ±.03, n=136). The model's C1 ranking is carried mostly by other evidence.

**Reading.**
- The deployed model's C1 accuracy is not a same-provenance shortcut. Withholding the query's own collection or its own instrument domains costs boardw about .002.
- That cost is a uniform small loss from perturbing rivals' features, not a C1 collapse.
- The C1 plan's premise, that C1 depends on own-domain references, is not supported. Step 2 (training under the mask) has little to gain on this evidence.
