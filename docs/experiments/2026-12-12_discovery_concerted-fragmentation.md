---
date: 2026-12-12
line: discovery
arm: concerted-fragmentation
status: running
result: unknown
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
