---
date: 2026-12-12
line: discovery
arm: crossfit-mass-centering
status: completed
result: "39957 exposed TRAIN. Removing other-family scale-aligned leaders residual lost .03233 RR@25 on 12,195 eligible, reverse transport lost .03033. Extra contacts lost .00469 on removal. All native ranks reproduced."
topics: inverse, eval-protocol, training-recipe, shortcut-leakage
code: scripts/discovery/crossfit_mass_centering.py, tests/test_discovery_crossfit_mass_centering.py
---

## 2026-12-12 · Does the treatment shift transfer to the actual catalogue rivals?

Searches for centering, donor probe, residual prior and score-scale located [the prior absolute centering on 337 close measured pairs](2026-12-11_discovery_isomer-exchange.md) and [39912](2026-12-12_discovery_crossfit-mass-reciprocal.md), which found nearly saturated assignment on 7,807 reciprocal pairs. [39872](2026-12-12_discovery_crossfit-mass-grade.md) measured actual losses against the full catalogue after persistent head training. [39870](2026-12-12_discovery_crossfit-mass-pressure.md) measured total probability allocated to the exposed group. No previous record located for transporting only the *change* in candidate preference across the full inventory.

On the same [39846](2026-12-12_discovery_crossfit-mass-issue.md) transcript and the same exposed 18,038 TRAIN receivers, compute a counterfactual restricted to this measurement. For every query align treatment T to fresh uniform U by subtracting each row mean and multiplying centered T by a = sd(U) / sd(T). The centered residual D_q is a × centered T_q − centered U_q, a vector on that query's complete physical inventory. If either spread vanishes use a = 1. For query i take the mean D across every other query of the same composition. Also require a separate comparison using only different families within that composition. Every spectrum contributes, including queries whose own candidate is missing. A missing donor set supplies a zero vector. No answer is consulted for the adjustment.

Remove this mean from T_i in its original coordinate scale by subtracting mean(D) / a_i, and separately transfer mean(D) to U_i. Recompute ranks for the full inventory of each query with the existing target-relative tie tolerance. Verify all native above/tied counts exactly against the signed 39872 grade for all four arms. Each new comparison is a diagnostic of what is predictable on other spectra in this panel. The donor observations and paired trained prices are privileged and cannot serve. Retain only aggregate results. No model selection or new panel.

Predict the leaders shift removed from spectra outside the query's family recovers .001–.004 RR vs leaders among owners with eligible donors, and .008–.024 among answers outside the fresh draw that were extra leading-eight negatives. Transferring the same effect to uniform should reduce RR on those contacts. A null or reversed change after removal can reflect noisy donor estimates. Check formulas with at least four eligible different-family observations and compare priority controls on the full 18,038 and on every answer with a donor. Report effect on the margin between each target and the highest actual distinct rival before correction. No independence claim from a shared-donor intervention. Give nominal 4,096-draw simultaneous bands across three training contrasts with all connected formula and family links, alongside effective count and largest share.

### Cost

CPU only. One CPU via cpujob, 3 GiB, 24s fixtures and 4 GiB, 27s full. Estimate 3–6 CPU-s and .9 GiB RSS for fixtures and 8–16 CPU-s, 1.6 GiB RSS and .75 GiB sampled anonymous for full. Under .008 CPU-h combined. Minimum 1.411 GB streaming authentication once, one pair of score rows active via mmap, three paired reductions over 88,171,434 candidates for alignment, donor means and exact transferred ranks, with two vectors per active composition plus small counter arrays. Lower bound ~5 CPU-s and .55 GiB anonymous based on 39912, adding native intervention loops. Release price mappings between treatments. Keep no per-query data.

### 2026-12-12 · Full-strength transport

39952 passed both fixtures in 4.04 pytest seconds at .49 GB peak sampled anonymous. These include full matrix parity against an independent construction on missing answers, ties, constant scores, singletons, relatives and varying affine scales. 39957 authenticated the final issue and verified every native above/tied count against 39872. Process 6.066 CPU-s, 1.608 GiB peak RSS, .483 GiB sampled anonymous and 2.024 GiB peak including page cache. No predictions stored.

The table gives the change in full-catalogue RR@25 from removing the leaders change estimated on other spectra, followed by the effect of applying the same change to fresh uniform. The margin column is the contribution of the estimated change to leaders' raw target price minus the price of the highest distinct rival on each indexed query before removal. Negative values mean removing that contribution improves the margin over this fixed rival. Reranking permits a different rival to take first.

| Donors and owners | N | Uniform | Leaders | Remove from leaders | Transfer to uniform | Removed contribution |
|---|---:|---:|---:|---:|---:|---:|
| Other query, all | 18,038 | .572922 | .565577 | −.021463 | −.020244 | −.05603 |
| Other query, eligible | 12,750 | .576513 | .569412 | −.030364 | −.028641 | −.07932 |
| Other query, ≥4 donors | 6,894 | .582731 | .576164 | −.013826 | −.013662 | −.06036 |
| Other query, extra leading-eight contact | 1,112 | .713815 | .671608 | −.002891 | −.028403 | −.14143 |
| Different family, all | 18,038 | .572922 | .565577 | −.021857 | −.020507 | −.03799 |
| Different family, eligible | 12,195 | .581014 | .573536 | −.032329 | −.030333 | −.05628 |
| Different family, ≥4 donors | 6,725 | .584876 | .578277 | −.014920 | −.015000 | −.05190 |
| Different family, leading-eight contact | 1,519 | .700396 | .662666 | −.012345 | −.030147 | −.09951 |
| Different family, extra leading-eight contact | 1,101 | .713045 | .671733 | −.004685 | −.029093 | −.13129 |
| Different family, indexed outside leading eight | 10,352 | .581682 | .578408 | −.036273 | −.031310 | −.04993 |

Extra means outside fresh uniform contact. Median scale alignment on all 18,038 was 1.07622 for leaders, 1.07809 uncertainty and 1.09708 stratified. Among the 12,195 with a different-family donor, uncertainty and stratified removal changed RR by −.032608 and −.029928. Transferring their estimated residuals to uniform changed it by −.030436 and −.033500. All four native models retain their own original tie conventions.

| Leaders, different-family donors | Effective components | Largest share | Nominal removal 95% | Nominal transfer 95% |
|---|---:|---:|---:|---:|
| All | 2.09 | 69.20% | [−.02762, −.01609] | [−.02672, −.01429] |
| Eligible | 1.38 | 85.12% | [−.06753, +.00288] | [−.06244, +.00178] |
| ≥4 donors | 1.06 | 97.16% | [−.03796, +.00812] | [−.03923, +.00923] |
| Extra contact | 1.18 | 92.10% | [−.07726, +.06789] | [−.07879, +.02060] |
| Indexed outside leading eight | 1.40 | 84.49% | [−.07100, −.00155] | [−.06749, +.00487] |

The dominant connected component compromises sampling inference. Treat these numbers as finite-roster measurements. The forecast of improved ranking from removal failed. The directionally symmetric losses and their smaller size at higher donor counts are consistent with noise or differences between spectra. The mean removed contribution is more adverse by .08136 price units for extra contacts than for answers outside the leading eight on different-family donors. Removing that shift also does less damage in the exposed subset. Its extent is insufficient to recommend applying the full candidate-level adjustment. No treatment is authorized from this diagnostic.
