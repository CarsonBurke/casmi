---
date: 2026-12-12
line: discovery
arm: concerted-fragmentation
status: completed
result: "40736/56/57 products .755168/.544710 prospective/historical vs .757743/.545285 scalar. Equal typed physical AUC +.018 both, posterior AUC −.006 on each. Isomer log-gain initial +.06980 prospective, at full −.05669."
topics: inverse, architecture, training-recipe, dev-panels
code: src/casmi/inverse/concerted_fragmentation.py, scripts/discovery/concerted_fragmentation_fit.py
scratch: data/tmp/discovery_concerted_fragmentation_20261212/
---

## 2026-12-12 · Are the observed products compatible with one chemical state?

Searches on collision energy, peak competition, cooperative, fragment family, covariance, latent mixture, yield and shared chemistry found [39338/39](2026-12-12_discovery_observed-yield.md), [39451/52](2026-12-12_discovery_withheld-ion.md), [40205](2026-12-12_discovery_cooperative-cleavage.md), [40556/57](2026-12-12_discovery_fragment-lineage.md) and [40470](2026-12-12_discovery_conditional-product-power.md). Overall yield did little. Sparse one-step ancestry changed few actual edges on equal typed support. A triangular message using shared assignments improved supplied RR .00299 and lost .00510 on historical raw. Chemistry in six directed hops improved assignment on equal support. No matched test found for a common fragmentation state with every one-peak likelihood preserved.

[Claim](../ideas/concerted-fragmentation.md). For latent state k=1..8, define positive peak mass S_pk and total opportunity A_k, both including unit background. Their state means S_p and A equal the complete independent model by construction. Choose a prior π_k=A_k/(8A), conditional evidence ratio r_pk=S_pk A/(S_p A_k). Then Σπr=1 for every measured peak. Add log Σ_k π_k ∏_p (1−ρ_p+ρ_p r_pk) to the unscaled score, with ρ half the learned reliability in [0,1]. It vanishes at one live observation regardless of chemistry, uncertainty or area. Disjoint route preferences can produce a negative update. Zero observations or eight identical states give zero. Learn by conditional admission likelihood of observed keys. The earlier K1 exchange, neutral transitions, propensity integral and scan tempering remain shared with 40469. This is a score with algebraically matched marginals, no assertion of a normalized mass density.

Each directed primary site allocates its nonnegative rate across eight states by softmax. Each secondary bond uses symmetric chemistry and its route uses the arithmetic mean of the two allocations. In 40469 both cooperative factors use the same normalized role, permitting linear time state integrals by weighting each endpoint's sum over all its peers. The products arm also conditions observed state shares on the assigned mark and retained product. Each mean is still fixed. Candidate-independent states, winner residuals and first-order price changes cannot alone produce a multi-ion advantage at fixed rates. Erase the covariance in each trained model for controls.

Predictions on pre-regate raw products 1,438/845 prospective/historical, primary products−40469 scalar .764/.551 vs .75774/.54529, bonds .760/.548. Products−own erasure +.004/+.003. Concern unsupervised segmentation will model easy foreground/background variation or induce dependence between unmatched measurements. Require a nontrivial matched ablation and grade independently. No training labels from either panel, no sealed sets. Shared 70,902 FIT menus and 2,216 angular updates as 40469.

Estimated fixtures .005 CPU-h and 1.4GiB vs .001/.6 imports. GPU real path profile 2×96, 19–28 GPU-s vs 16 staging and 2 updates. B128×128×96×8 score and adjoint ~200MB minimum FP32 accesses per step. Fuse latent marginal and adjoint by candidate and avoid a state expansion of the quadratic absent space. Baseline 9.05ms, target 10–12ms update incl adjoint. At 2×2216 steps 62–73 GPU-s vs 40.1+16 minimum before latent. Host 3GiB anon 4 RSS vs 2.05/2.85. Device 24–27GiB vs 23.50 on 40635. Raw issuance and grading estimated 18–34 GPU-s vs 15, device 4GiB vs 2.6, host 3.5 vs 2.2. CPU .018h vs .006 at 3.2GiB vs 1.3. Verify gradients against FP64 and measured profile before fitting.

### 2026-12-12 · Marginal and gradient checks

40728 passes 21 fixtures, including all Bernoulli choices, opportunity and adjoint enumeration, opposite covariances at identical marginals, trained-map disturbances and padding. 0.59GiB anonymous. 40731 pins. 40732 compared fused candidate reductions with independent FP64 autograd at extreme positive ratios, single observations, empty products and maximum reliability. Peak absolute errors value / mass / area / weight 2.12e-5 / 2.09e-6 / 6.93e-5 / 5.64e-5. Profile 17.82 GPU-s, 1.99GiB anon and 2.96 RSS, 21.32 active and 24.10 reserved. 48 warm steps .50126/.53896, 10.44/11.23ms. Predict 48.02s replay plus 16 preflight, 4GiB host, 26GiB device, guard 103s allowing 60% relative variation based on prior heavy jobs.

### 2026-12-12 · FIT closure and blind release

40736 frozen 5baa1b02490ff2f294e0c0bac8d3e8c15a2ae20f3b93f84f9e59f13eb7241a59. 64.16s worker, 80.65 CPU-s, 2.59GiB anon. Final reached FIT NLL .65363 / .64721 and 76.66% / 76.78% firsts. [Matched erasure](2026-12-12_discovery_observed-concerted-fragmentation.md) retains learned chemistry. Independent raw assessment pending.

### 2026-12-12 · The activation is informative but too strong

[40750/53/56/57](2026-12-12_discovery_observed-concerted-fragmentation.md). 2.23GiB anonymous, 3.29 RSS, 2.85 device. Prospective/history products−scalar −.002575 [−.01115,.00600] / −.000574 [−.01607,.01492]. Products−own erasure +.000037/+.003263. Bonds .758609/.544256 vs .761630/.542027 erased. Restricting to nonempty K1, K2 chain and K2 ring coverage ties (388/205 owners) products−erased improves physical AUC by .018 on both. The posterior goes the other way by .006. At fixed chemistry, the slope of prospective within-formula log probability with respect to co-activation strength is +.06980 [.02860,.11101] at zero and −.05669 [−.09719,−.01618] at one. Historical full −.12656 [−.21824,−.03489]. These are derivatives on a reused panel. No claim of improvement and no release change. Test whether the prior and the new response are counting the same observations again.
