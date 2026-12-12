---
date: 2026-12-12
line: discovery
arm: deployment-innovation
status: completed
result: "40554 → 40642/43 with 40125 balanced + D, historical .57383→.57674 and prospective .76289→.76967. Simultaneous [−.01437,.02018]/[−.00457,.01813]. Heavy79 .7190→.6839. Production diagnostic, added contacts possible."
topics: inverse, training-recipe, eval-protocol, dev-panels
code: scripts/discovery/deployment_innovation.py
scratch: data/tmp/discovery_deployment_innovation_20261212/
---

## 2026-12-12 · Conditional retrieval and a transferable physical likelihood

Search on deployment-innovation found no earlier record. Deployment-repeat, path-context-deploy, trajectory-site-hybrid, conditional-innovation, prior overlap and dual found [39910](2026-12-12_discovery_deployment-repeat.md), [40339](2026-12-12_discovery_path-context-deploy.md), [40392](2026-12-12_discovery_trajectory-site-hybrid.md) and [40469](2026-12-12_discovery_conditional-innovation.md). The 39910 supplement improved order especially in heavy structures. In 40469 the FIT-only learned scalar shrank the native isomer term by .556 and formula term by .388. NLL .65854 vs .77334 for unchanged offsets and .78865 for local redundancy. The latter learned bandwidth .051 comes close to deleting any conditioning on its neighbors. No 40469 raw grades seen at registration. Current 40482/83 production diagnostic with 40125 balanced + 40205 like products .54637/.74544 on historical/prospective. Final ARMS on mixed physical roster and the same angular update:

* Scalar uses [conditional innovation](../ideas/conditional-innovation.md), a learned amount of retrieval evidence to subtract within and across formulas. All competing isomers train the resolved conditional distribution presented in production.
* Dual also uses a second measurement target on these same offers, the posterior of the true key given only the modeled physical response. Share one set of assignments with both targets, average two categorical losses, deploy only the conditional posterior. This requires the physical likelihood to distinguish isomers correctly even when prior and retrieval evidence would have already chosen the right key. It may lead to learning acquisition-dependent priors twice. The first posterior retains trainable overlap correction unlike 39910.

All four passes use the exact 40392 selection of 70,902 raw FIT + 63,190 authorized B4 owners in a single stream, key competition and 128 offers, 1,048 steps each, no pooling label or source indicators. Same 40205 tied roles, 40314 angular geometry maps, sustained LR. Compare each with its own signed prices on the exposed products of 40125 balanced and the deployment correction D. Use 40469 scalar on the same gates to identify the increment of the additional training stream. Produce independent owner-paired intervals, formula and structure errors conditional on retention and check for concentrated errors by chemistry. B4 contains additional contact risks. Production diagnostic only. Prohibit all held comparison and release claims. No other roster use.

Prediction on 845/1,438 without D, 40469 scalar .562/.757, mixed scalar .575/.766 and dual .571/.767. Expect 0.5–0.7 learned isomer subtraction in both arms. Concern that single-carrier supplemental groups will condition the model on easier comparisons and that prior error is aligned with the change of calibration. Forecast larger mixed gains in oxygen-rich and high-mass queries than E180. No score conversion.

Small CPU tests .006 CPU-h vs .001, .95GiB RSS vs .5 imports. 40392 K1/K2 compressed real-data baseline 8.711ms including adjoint. 40455 scalar overhead ~.2ms above angular with 40469 warm 9.05ms. 96-step profile ×2, expected 29–39 GPU-s vs ~23 preflight + 2 replay. Device 26–28GiB vs 23.55 data, 25.84 peak with original adjoints. Host 3.7GiB anon and 5.9GiB mapped RSS vs 3.37 GiB measured staging. Both fits 108–126 GPU-s vs 76–84 actual updates and ~23 preflight. Use profile to refine. 40433 measured 4.75s inference for 232k control and new offers.

### 2026-12-12 · Two complete objectives

40532 eleven tests passed, .51 GiB anonymous. 40535 authenticated profile 29fdfb71292192e63e2c80f255ed45bc3abe7739206d39fa88a65e81951f3e6f, 24.67s, 3.38 GiB anonymous, device 23.55 live and 27.91 GiB reserved. Scalar and dual objectives took .42499 and .42530s per 48 warm updates, 74.26s combined for 4 ×1,048 steps each. Expect ~97s with preflight. 6G host including transient mapped bytes, 29G device, cap 142s with measured loading and compile variation.

### 2026-12-12 · Supplemental chemistry and posterior order

40554 fit 4cd1b8a27a039d3f28736182facca14c28c32aa58eefb2b81b1bfccb84c01de7. 101.33s worker, 118.03 CPU-s, 3.33GiB anon, 27.91GiB device reserved. All 4,192 updates for each fitted reader. Final scalar joint NLL .67839 with .99398 physical and .76347 first. Dual average NLL .79498, physical .92297, first .76748. Isomer and composition subtraction .55049413/.40378791 scalar, .58962274/.40257928 dual.

[40611 and 40642/43](2026-12-12_discovery_regate-supplement.md) production advisory. Reader cfbd36e10710746e40e8e0ffd262cc7709b617d1cc04ff49616e88eac76ffcea, prices 7d42764e94bfd4c03f647c6f20df32f1ac8efdd438c5edff1712bdb091de9fab. Scalar with balanced retrieval +D .57674/.76967 historical/prospective vs .57383/.76289. Differences +.00290 and +.00678, simultaneous intervals include both signs. Dual .57019/.76799. Swapping in the 40469 coefficients moves at most .000081 RR, hence different learned chemical responses matter more than a shift in overlap. Tims .4183→.4210 and .8396→.8495. NP99 .6989→.7084 and NP38 .7552→.7868, E180 .8441→.8529. Heavy historical .7190→.6839 contradicts a prior-based rescue expectation, O-rich N-free .4362→.4340 and .5525→.5459. Aggregate formula NLL +.02196/−.00043 and structure −.01613/−.03001. Keep the cleaner 40469 physical training in the first entry. This supplementary production comparison cannot be interpreted as an independent evaluation.
