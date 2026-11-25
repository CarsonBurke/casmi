---
date: 2026-11-25
line: c3-iterate
arm: formula-posterior-mixture
status: completed
result: "Selection chooses the drift component alone. Recall@5 174/204 and 447/534, with no mixture gain. The 1,954 precursor-matched assignments reproduce exactly."
topics: formula-adduct, shortlist, eval-protocol, instrument-shift
code: scripts/editsearch/c3_formula_fit_read.py
scratch: data/tmp/c3_formula_fit_20261125/mixture
---

## 2026-11-25 · Combine separately calibrated precursor error hypotheses

The [unweighted ranker](2026-11-25_c3-iterate_formula-posterior.md) reaches 173/204 and 456/534 at five. [Reweighting the fit](2026-11-25_c3-iterate_formula-error-balance.md) loses recall. [Shared-drift features](2026-11-25_c3-iterate_formula-shared-drift.md) add one hit on z_np and lose nine on z_other. Test a probability mixture that can reuse the best shared evidence without changing the learned scores.

On the original disjoint selection bags only, consider convex combinations of the three already fitted probabilities. Mix standard and drift-aware posterior using drift share in {0, .5, 1}, then mix the posterior without fine precursor residuals with share in {0, .125, .25, .5}. The component posteriors use their original temperatures. Choose the maximum selection Recall@5 under the registered half empirical plus half error-band-uniform owner weight. Break ties by weighted log loss. Apply the resulting single mixture to held queries before late truth. Keep matched right and foreign on the same candidate and recipient precursor tape. Include the incumbent reserve as a separate policy. This probes uncertainty across models, with no new fit on held data. Predict at most eight z_np and fifteen z_other added hits over the original fitted rank. The gate remains 88% at five on each panel.

Before scoring, recheck the original signed physical receiver-to-donor mapping over all held scans. The previous feature builder signed peak bytes and relied on deterministic matching. The direct check compares both assignment endpoints and the exact precursor distances. It also validates the reused control policy and exact parameters. Minimum work is one projection of the existing feature files, twelve mixture evaluations on 1,500 selection bags, and three held predictions per view. Forecast 4–18 CPU-s and .7–1.4 GiB anon, with two CPUs and 2 GiB through cpujob. The physical mapping replay and fixture tests reuse the same admission. No GPU work.

### 2026-11-25 · Results

CPU 26214 replays all 1,954 non-null foreign assignments exactly against the original signed pair table. The selection grid chooses drift weight 1.0 and residual-free model weight 0.0, with weighted Recall@5 of 98.76%. The held results therefore reproduce the standalone drift model. Top-five recall is 174/204 and 447/534, or 176/204 and 446/534 with the incumbent reserve. The reserve reaches 180/204 and 475/534 at ten slots. The five-slot gate is still open. The wrapper takes 24.72 CPU-s and 24.23 wall s including 19 focused tests and the pairing audit. Whole-job anonymous peak is 1.04 GiB. [Mixture selection](../../data/tmp/c3_formula_fit_20261125/mixture/fit/manifest.json) · [Held read](../../data/tmp/c3_formula_fit_20261125/mixture/read/read.json)
