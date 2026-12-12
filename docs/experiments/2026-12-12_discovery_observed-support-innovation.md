---
date: 2026-12-12
line: discovery
arm: observed-support-innovation
status: running
result: unknown
topics: architecture, inverse, dev-panels
code: src/casmi/inverse/support_innovation.py, scripts/discovery/observed_support_innovation*.py
scratch: data/tmp/discovery_observed_support_innovation_20261212/
---

## 2026-12-12 · Monotone coarsening of measured evidence

Searches for prior coarsening, matching support, support signature, 40343 and monotonicity found [40343/44](2026-12-12_discovery_prospective-native.md), [40515/16](2026-12-12_discovery_observed-conditional-innovation.md), and no previous identical exact-class trial. [Hypothesis](../ideas/support-conditional-innovation.md). Conditional on the same support pattern, stronger physical evidence for i must improve its posterior odds against j. The fitted Gaussian kernel violates this in ~31% of ordered pairs. Test two alternatives, with scalar training, half training and conditional training held fixed throughout. No new training or graph calls. Use products only, history 845 and prospective 1,438 exposed roles at signed 40512 prices and 40343 support signatures. Seal both rosters and all decisions before reading only the previously exposed 39334 slots, known cells and families. No new raw identity queries, protected populations or test.

For each owner and formula let U be weighted native, P the original prior including U, D the frozen physical response and X=P+D. Scalar treatment uses X−aU within formula, restoring unnormalized mass of X−bU. The baseline per family is scalar, trained half, or conditional D with disabled window at the exact learned a and b. Group positions by the previously authenticated support signature inside each owner and formula.

* Class treatment removes a × (logsumexp(P within class) − logsumexp(P−U within class)), the same amount on every class member. Restore the calibrated formula mass. For the same support and fixed prior, every same-formula odds slope against a rival is one. Own absolute score slope equals one minus corrected conditional probability plus its target formula-mass softmax share, always nonnegative.
* Matched-mass control keeps the scalar probability of each class exact. Reallocate its weight within the class by full X with all native terms restored. The candidate's same-class contrast slope is one. Against another class inside the same formula it is 1 + p_scalar(i|class) − p_full(i|class). Against another formula add p_target(i|formula) − p_scalar(i|formula) to the previous slope. This remains nonnegative because p_scalar(i|class) ≥ p_scalar(i|formula). This isolates changes in within-class odds. Both operators agree with the scalar when every class is a singleton, and retain all native contrasts for identical support.
* A no-calibration comparison uses the actual 40512 fitted-window response too. No adjustment sweep. Verify every formula mass within 1e−10 nat, matched class masses at the same tolerance, one-sided direction for all competitors and finite-difference tests. Require fixed positions and 40515/16 exact RR and NLL. Original raw grades remain distinct.

Primary learned-scalar + class vs learned scalar on RR@25 all owners, history weighted .85/.15, prospective equal. Paired family 8,192 draws. Also matched vs baseline and class vs matched, all three frozen families, plus both coarsenings against the 40512 learned window at its own weights. Simultaneous intervals across the 11 comparisons per role. Compare structure NLL among retained answers split into class-vs-rest and within class. Separate strongest same-formula rivals with identical signature vs different signature under fixed scalar selection. Also report binary NLL over all pairs (equal weight per owner), the strongest baseline rival per subset, and the fixed nominal top-two contests under each comparator's scalar ordering. NLL intervals simultaneous among all 11 comparisons within each reported estimand. Report NP slices and timsTOF for deployment interpretation.

Prediction relative to learned scalar −.003…+.002 RR, structural NLL +.010…+.035 within same-signature strongest-rival contests on prospective, direction uncertain on history. Even within identical support, an intensity model can favor observed chemistry over a self-reinforcing prior. Expect restoring all native to help history's light natural products when support matches, and hurt prospective. Expect both variants to beat the narrow learned window on structural NLL at conditional weights by .010–.040. No promotion inference.

CPU only. 2 CPUs 3 GiB 36s .003 CPU-h fixtures, .7 anonymous and 1.2 RSS vs .5 imports and .001 minimum. 2 CPUs 4 GiB 41s .005 CPU-h pricing, 1.5 anonymous 2.5 RSS vs 40512 7.72 CPU-s, .67 anonymous/1.12 RSS + verified signature and grouped operations. 2 CPUs 4 GiB 55s .008 CPU-h grade, 1.55 anonymous and 2.8 RSS vs .004 CPU-h and .9 anonymous for verified decisions and family reductions. Retain only hashes and aggregate reports.
