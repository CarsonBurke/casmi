---
date: 2026-12-12
line: discovery
arm: observed-support-innovation
status: completed
result: "40576 exposed products RR history/prospective .545285/.757743 scalar → .539827/.753931 exact support. Restoring full native within class alone raises structural NLL .03243/.03121."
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

### 2026-12-12 · Restoring all retrieval odds within an exact support class increases loss

40567 passed three analytic and differential tests, 5.60 s and .56 GiB anonymous. [40568 prices](../../data/tmp/discovery_observed_support_innovation_20261212/prices.json) d8c2dfac, 8.72 CPU-s, 1.14 RSS/.67 anonymous GiB. [40576 grade](../../data/tmp/discovery_observed_support_innovation_20261212/grade.json) 5dad51c1, 10.46 CPU-s, 1.18 RSS/.66 anonymous GiB. Retain 327,182 bytes. All four prior prices reproduced the published values. 33,691/108,096 history and 56,996/180,580 prospective positions had a same-formula rival with identical measured support. Minimum own-score derivatives .639/.503 for class and .339/.283 for matched at scalar fit. Class mass error ≤1.18e−13 nat for matched.

|Frozen model|History RR|Prospective RR|History structure NLL|Prospective structure NLL|
|---|---:|---:|---:|---:|
|Scalar|.545285|.757743|1.29508|.59943|
|Scalar class|.539827|.753931|1.33187|.63347|
|Scalar matched|.540286|.755376|1.32751|.63064|
|Half|.542114|.756655|1.30852|.60533|
|Half class|.539038|.752788|1.34355|.63704|
|Half matched|.538867|.754398|1.33960|.63474|
|Conditional original window|.530825|.749536|1.33209|.63815|
|Conditional window disabled|.535226|.753804|1.28019|.61760|
|Conditional class|.530414|.747114|1.31373|.64925|
|Conditional matched|.530837|.747851|1.31060|.64653|

Class minus scalar RR −.00546 [−.01252,+.00160] history and −.00381 [−.00778,+.00016] prospective, simultaneous 95% over registered comparisons in each panel. Matched −.00500 [−.01158,+.00158] and −.00237 [−.00599,+.00126]. Both point losses exceed forecast on the primary class comparison. Historical member RR .64151 → .63509, masked 0 → 0 on this fixed support. Descriptive scalar → class history C2 NP .57750 → .57287, non-NP .76527 → .75637, low-lit .45945 → .45688, high-lit .62144 → .61539, heavy .66838 → .66680 and np250 .70270 → .69706. History timsTOF .41237 → .40805, other .52969 → .52466. Prospective timsTOF .83966 → .83599, other .67138 → .66742 and train/v13-clear .75811 → .75411. No evidence in these cells that the historical NP population benefits from restoring full native.

Within-formula NLL on retained answers, conditional on each specified competitor set. All competitors and subsets fixed under scalar before any comparison. Report class minus scalar in nats with simultaneous 95% intervals over 11 comparisons separately within each estimand. Multiple descriptive subsets overlap.

|Comparison|History n|History change|Prospective n|Prospective change|
|---|---:|---:|---:|---:|
|All, within formula|519|+.03679 [.00881,.06477]|1,233|+.03404 [.01467,.05340]|
|All, within support class|519|+.03243 [.00897,.05589]|1,233|+.03121 [.01461,.04780]|
|All, class vs other classes|519|+.00436 [−.00049,.00921]|1,233|+.00283 [−.00019,.00585]|
|Formula, strongest rival same signature|105|+.13546 [.01219,.25873]|255|+.12416 [.03913,.20919]|
|Formula, strongest rival different|406|+.01200 [−.00250,.02651]|972|+.01056 [.00272,.01849]|
|Binary mean per owner against same|226|+.04175 [.00842,.07509]|420|+.05720 [.02646,.08793]|
|Binary mean per owner against different|510|+.00197 [−.00083,.00477]|1,223|+.00059 [−.00033,.00150]|
|Binary against strongest same|226|+.06679 [.01545,.11814]|420|+.09397 [.04642,.14152]|
|Binary against strongest different|510|+.01308 [−.00246,.02863]|1,223|+.01092 [.00227,.01957]|
|Nominal top two with answer, same|89|+.07036 [.00121,.13952]|242|+.05772 [.00887,.10657]|
|Nominal top two with answer, different|308|+.00304 [−.00274,.00881]|879|+.00172 [−.00165,.00510]|

Matched makes the within-class loss change identical by construction and the between-class change zero. Its structure loss increase remains +.03243 [.00465,.06022] and +.03121 [.01168,.05074]. That isolates the cost of full native contrasts inside these classes and explains 88%/92% of the class treatment loss. Same-support strongest-rival prospective structural loss was four times the upper prediction. Conditional weights with exact classes improve structural NLL over the fitted window only on history. Sharing the measured incidence pattern does not require intensity and retrieval evidence to be independent. Results constrain full retrieval restoration at fixed weights. Partial shrinkage estimated on independent training families remains open.
