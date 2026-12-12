---
date: 2026-12-12
line: discovery
arm: portfolio-treatment
status: completed
result: "41885 W1 first 15 weak at listed +.5 gains .00339 and +.00131 vs offset alone. 41888 a .00886 TV shift erases projection while matching all 19 public moments with 2× caps."
topics: dev-panels, eval-protocol, decision-layer-2q
code: scripts/discovery/portfolio_treatment.py
scratch: data/tmp/discovery_portfolio_ceiling_20261212/
---

## 2026-12-12: portfolio-treatment (discovery)

### 2026-12-12 · Prespecified release sensitivity only

Searches 41652 and origin-frontier found [weak](2026-12-12_discovery_atom-weak.md), [41761](2026-12-12_discovery_atom-routing.md), [41848](2026-12-12_discovery_origin-frontier.md) 25-key shifts and [portable](2026-12-12_discovery_v13-portable-ion.md) deployment. Extend [41876](2026-12-12_discovery_portfolio-response.md) to the requested fixed choices. Signed 41652 joint residual times .25 or zero, both with listing offsets −1, −.5, 0, +.5 and +1, metric-deduplicated first 15 W1 representatives only. A listed representative requires member and no written flag. Verify representative identities and order by the original 421,417 literals, reconstruct the weak issue anchor and positions, check the 41761 aggregate. Simulate portable abstention for <15 distinct, tied anchor or boundary, and unsupported weak addresses. Preserve lower ranks and move every earlier alias of a selected key together. Verify by reissuing the literal order under portable slot score substitution. Do not refit or select weights.

Report Δ vs v13 and paired weak effect at each offset. W1 85/15 and masked fractions .05–.45 plus all 41876 regimes including omission of the v15.9 constraint. Hold raw treatment changes fixed across mass calibrations. Report exact LP ranges within .05 TV in the raw and raw-plus-v7 scenarios. Report concentration on individual owners. Predict positive W1 at +.5, smaller positive at +1, neither sign robust. Weak-only W1 |Δ| <.002 and under stress at least one reversal. These are exposed tests of a previously evaluated claim. They carry no prospective forecast or tuning authority.

Two CPU threads 2G. Profile signed prefix join, alias fixtures and one LP .001 CPU-h .55 GiB RSS .36 anon 14s. Full .005 CPU-h .65 GiB RSS .42 anon 34s. Minimum 76 MiB checksum plus projected literal columns, small prehashed arrays, one sort and bounded prefix updates, about .8 CPU-s plus .03–.10 CPU-s per LP on 41876 profile. Zero GPU. No protected inputs, publication or Kaggle action.

### 2026-12-12 · Prefix profile

[41884 profile](../../data/tmp/discovery_portfolio_ceiling_20261212/treatment_profile.json) .917 CPU-s .486 GiB RSS .316 anon. All 421,417 entries were already unique by owner and metric key. Of 845, 816 have ≥15 entries, none had an anchor tie in 1–16 and 11 complete rows have an all-zero weak update. Keep the zero residual and apply the listing shift independently on all 816 complete rows, as the listing identity is known. Empty and short owners retain their scores. Verify synthetic aliases and exact tie rank separately before aggregate release sensitivity.

### 2026-12-12 · 41885 release comparison

[41885](../../data/tmp/discovery_portfolio_ceiling_20261212/treatment.json) 6342920b .489 GiB RSS .313 anon 2.508 CPU-s. Two [fixtures](../../tests/test_portfolio_treatment.py) passed including a demoted alias and missing slot, stable ties and an exact probability-neighborhood oracle. The weak residual is unrestricted between listing types within the 15. The 29 incomplete prefixes stay fixed. The origin definition, including the exception for written members, matches 41848. All gains relative to v13. Last two columns give the range across five projection centers and the raw projection's fixed-moment TV sensitivity, descriptive only.

| listing | weak | 85/15 | member | masked | centers | ±.05 TV |
|---:|:---:|---:|---:|---:|---:|---:|
| −1 | no | −.01613 | −.02848 | .05383 | −.01111 to −.00915 | −.04096 to .02002 |
| −1 | yes | −.01785 | −.03079 | .05544 | −.01349 to −.01010 | −.04207 to .01866 |
| −.5 | no | −.00702 | −.01146 | .01811 | −.01257 to −.00893 | −.03847 to .01422 |
| −.5 | yes | −.00640 | −.01171 | .02365 | −.01256 to −.00809 | −.03785 to .01481 |
| 0 | no | 0 | 0 | 0 | 0 | 0 |
| 0 | yes | .00038 | −.00045 | .00504 | −.00064 to .00028 | −.01691 to .01328 |
| .5 | no | .00208 | .00697 | −.02561 | .00277 to .00371 | −.02160 to .02797 |
| .5 | yes | .00339 | .00713 | −.01785 | .00413 to .00574 | −.01892 to .02909 |
| 1 | no | .00093 | .01185 | −.06096 | .00196 to .00472 | −.02361 to .02933 |
| 1 | yes | .00257 | .01277 | −.05519 | .00317 to .00653 | −.02250 to .03128 |

Weak at +.5 and +1 improves both stratum means relative to the corresponding no-weak listing arm. These increments are .00119–.00203 and .00104–.00181 across the five projection centers. They only affect 21 and 24 credits and both ranges cross zero within the raw .05 neighborhood. At +.5 with weak, 36 credits improved and 29 decreased. Holding within-stratum means fixed the sign reverses at masked mass .28561 compared to .18788 at +1. Nothing here permits selecting the weights by fitting the public moments.

### 2026-12-12 · Reversal distance extension

Search minimum shift and break-even found [rank transport](2026-12-11_board_rank-transport.md), [pricing sensitivity](2026-12-11_discovery_pricing-sensitivity.md). How much movement suffices to reverse each of these same 13 nonzero contrasts? Compute the minimum TV within exact public moments under both raw regimes, with unconstrained and doubled-per-owner weight caps. Include the unprojected 85/15 mix as a negative control without past-response constraints. Fixed settings, no new choices. Predict that ≤.01 TV suffices for weak-only and both positive offsets with weak in the uncapped nominal raw model. Check the base objective against 41885. scripts/discovery/portfolio_reversal.py one timed projection as a profile from 41885 plus ~78 sparse LPs. Same 2G/2 CPU, .005 CPU-h, 0 GPU-s. Floor .8s prefix plus .03–.1 CPU-s per solve .49 GiB RSS/.31 GiB anon, predict .54/.36 GiB, limit 30s.

### 2026-12-12 · 41888 mass needed for zero net gain

[41888](../../data/tmp/discovery_portfolio_ceiling_20261212/reversal.json) 06a7a4d8 2.50 CPU-s .492 GiB RSS/.317 anon. All 78 reversal problems reach zero. Replayed 41885 deltas within 1e−10, checked exact synthetic and infeasible cases. Minimize probability moved, equal to half the L1 distance, subject to fixed public moments. The cap means each new weight ≤ twice that owner's weight at the original projection. Full-precision score and baseline equality, no confidence claim.

| move | raw gain | free TV | 2× TV | 2× TV and v7 head + reach |
|---|---:|---:|---:|---:|
| weak only | −.00064 | .00149 | .00163 | .00128 |
| +.5 | .00286 | .00498 | .00525 | .00518 |
| +.5 with weak | .00422 | .00780 | .00886 | .00976 |
| +1 | .00248 | .00404 | .00409 | .00325 |
| +1 with weak | .00352 | .00570 | .00587 | .00521 |
| weak increment at +.5 | .00135 | .00504 | .00638 | .00623 |
| weak increment at +1 | .00104 | .00236 | .00280 | .00306 |

Even the strongest positive projection among these five raw contrasts requires less than one percent of the mixture to move before its net gain vanishes. Against that, overcoming the projected losses from negative listing offsets takes at least .01813 TV with the cap in the raw regime. The sign of the positive listing effect is sensitive to exposure composition, despite agreement among projection centers. The LP permits weights to depend on the answer, deliberately granting adversarial redistribution. No conclusion about whether the blind mixture actually moves that way.

### 2026-12-12 · Guard ambiguity check

[Compass](2026-12-12_discovery_v13-compass.md) applies listing on guard success, including valid zero residuals. Explicit guard abstention keeps the owner fixed. Test the largest possible difference from suppressing arbitrary subsets of the 11 non-distinguished blank updates in 41884 at the stated +.5 joint contrast. Prospectively predict zero change in W1 aggregate or projected gains if no such owner changes truth rank. Keep 41885 code and weights, no offset fit. Read-only reduction through the existing signed inputs, 2 threads 2G 10s .001 CPU-h 0 GPU-s, .49/.32 GiB RSS/anon and ~1 CPU-s from the exact previously measured 41884 prefix floor.

41900 under 41885 alignment and replay, restrict active owners to those with no nonzero weak updates. Zero out of 11 changed RR at +.5. For any subset of those 11 held fixed, the complete 845-owner contrast is therefore identical and all aggregate sensitivities for this contrast hold exactly. Other differences between live guard coverage and the exposed issue remain possible. .882 CPU-s .440/.270 GiB RSS/anon. Independent review confirmed the order, alias handling, projection gradient and LP construction. Reversal measures distance to zero, no strict opposite-sign guarantee.
