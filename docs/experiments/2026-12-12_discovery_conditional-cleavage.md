---
date: 2026-12-12
line: discovery
arm: conditional-cleavage
status: running
result: unknown
topics: inverse, architecture, training-recipe, dev-panels
code: src/casmi/inverse/conditional_cleavage.py, scripts/discovery/conditional_cleavage_fit.py
scratch: data/tmp/discovery_conditional_cleavage_20261212/
---

## 2026-12-12 · What did the bond observation change?

Records searches for internal transition, activity conditioning, posterior innovation, conditional loss, scan-marks and shared activity found [39802/03](2026-12-12_discovery_observed-internal-loss.md), [39963](2026-12-12_discovery_scan-marks.md), [39614](2026-12-12_discovery_path-marginal.md) and [39003](2026-12-12_discovery_composition-evidence.md). No record found for a directed change in posterior probability controlling the chemistry of charged products. 39976/79 on 39845 found .88225→.93989 historical physical preference among formula rivals, but essentially no change on isomers. 39724 improved within-formula identification on a different training nomination set. Unclear whether it used transition evidence or a second encoding of the direct ion. 39998 showed .74438 on supplied transfer quality and .74464 complete. Quality had .78201 vs .78154 on joint, the target prior. Use the smaller quality response for this trial.

[Conditional cleavage](../ideas/conditional-cleavage.md). For each directed primary cleavage, r is an exposure-dependent hazard estimated before observing transitions. Its prior activation probability is 1−exp(−r). Given a witnessed likelihood ratio L relative to background, posterior odds are expm1(r) L. Add the marginal log evidence log1p(expm1(r) L)−r once. Use the difference between posterior and prior probability to modulate the directing site and its opposite and therefore the rates and integrated opportunity of single and joint products. For no useful observation (L=1) both effects vanish. First approximation treats the marks as conditional covariates, with dependence remaining where the two likelihoods share measurements. No exact joint generative interpretation.

Use 39845 cross-formula FIT with all 70,902 menus, actual misses, four passes and catalogue offsets. Same 48 scan features, only the reliability pathway as in 39963 quality. 40000 virtual binding and 39946 neutral transition projection. Five arms. Factor charges only transition log evidence. Raw also conditions on all 32 raw moments, following 39724. Internal also conditions on only the seven precursor-suppressed moment channels and fits transition strength to these alone. Posterior conditions both direct and joint reactions on the calibrated change, using seven internal channels for the likelihood ratio. Rich also allows all moments to influence that ratio. Reverse the posterior direction after pricing the marginal, erase the posterior update, erase the entire evidence branch. Controls reproduce 39963 quality and 39845 cross.

Primary posterior vs quality, secondaries vs factor, raw, internal, rich and the controls, prospective 1,438 and historical 845 products plus full. Original 18,038 and mixed historical menus as supplied diagnostics. Charge raw misses. Predict .735/.518 products vs .728/.505 estimated for quality, .787 supplied joint vs .782. Expect the unconstrained raw stimulation .733/.510 and +.002 over factor. Predict suppressing internal direction costs at least .003 on 18,038, concentrated on spectra with at least two scans of the same carrier. Main failure risks are weak support on larger molecules, precursor reuse, inadequate scalar activation to distinguish typed losses, a joint hazard that is still endpoint-factorized, and conditional accuracy sacrificed to calibration. No reserved roles, repeated development comparisons. Report simultaneous family intervals.

Unit checks and plan .007 CPU-h vs .002, .9 GiB RAM vs .5 imports. Profile 5×96 steps from real FIT. From 39948 .23s base per 48, 39717 .03s extra and 40000 .000012s/batch new lookup, expect .26–.32s/48, 19–25 GPU-s profile vs ~14 auth and replay. 3 GiB host vs 1.8, 19.6 GiB device vs 17.4. Full training ~82 GPU-s vs 72s projection floor, 4 CPUs, 3 GiB anonymous vs 2.35. Both issues ~16–24s each vs 10s, 3 GiB host vs 1.9, 9GiB device. Grades .025 CPU-h vs .007, 3 GiB vs .8 imports.

### 2026-12-12 · Measured cost

40056 passed 19 tests, .51 GiB anon, including derivatives at missing, uninformative and strong witnesses, centering and unchanged marginal under reversal. 40057 plan. 40067 B128 × 96, .220/.223/.227/.228/.238s per 48 warm steps with fused primary path, 17.27 GiB allocated vs 18.75 reserved, 14.17s including 10.43s authenticated loading, 1.75 GiB anon and 2.76 RSS. 52.45s projected replay plus ~15s staging, use 112s cap allowing cold pressure and publication. 4 GiB host / 21GiB device.
