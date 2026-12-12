---
date: 2026-12-12
line: discovery
arm: mass-allocation-grade
status: completed
result: "38472. 18,038 TRAIN owners, supplied formula. Mass minus Structure RR@25 gap between best and worst quartiles of rare-power change +.00409 [−.01569,+.02387], simultaneous across 18 effects."
topics: inverse, eval-protocol, architecture
code: scripts/discovery/mass_allocation.py, scripts/discovery/mass_allocation_grade.py, tests/test_discovery_mass_allocation.py
---

## 2026-12-12 · Where does a change in lookup exposure help?

Records searches for mass and support recovered [38428](2026-12-12_discovery_challenge-live.md) and no paired grade by m/z exposure. Use the [mass allocation](2026-12-12_discovery_mass-allocation.md) calculation once, retain only the two owner-level shares of fine m/z power in coordinates supported by at most sixteen effective FIT owners in memory. No selection by measured scores. In the same CPU process, separately open the authenticated [mass grade](2026-12-12_discovery_mass-grade.md) after the two projections are summarized. No new predictions or candidate reads. The supplied-formula TRAIN panel is repeatedly inspected development data.

Rank all 18,038 owners by each of three predeclared quantities, using ascending physical owner order to settle ties. Use the top and bottom floor(n/4) owners each. Compare (a) original rare share, (b) adaptive rare share and (c) decrease in rare share from original to adaptive. Report paired RR@25 effects for mass minus Structure, and joint minus anchor. Predict positive effects ≥.005 on the largest rare-share decreases, and ≥.008 more gain there than for the largest increases. A reversal would challenge an explanation based on escaping inadequately trained coordinates. Higher exposure can come from merging distinct ions and may carry weaker evidence.

Use 4,096 common family bootstrap draws and simultaneous 95% max-absolute-standardized bands across all 18 effects including the high minus low differences. Retain every zero-credit owner. Check the signed full-population means before slicing. Fixtures via cpujob 1 CPU 3 GiB cap, 32s ceiling, 2–7 CPU-s, 1 GiB RSS vs 1.5 CPU-s and .45 GiB imports. Combined aggregate and grade read 1 CPU, 4 GiB, 38s ceiling, 6–15 CPU-s (.0042 CPU-h), 1.9 GiB peak process RSS vs 3.5s and 1 GiB for projection reads, grade verification and family draws. One process shares the histogram calculation, retaining no individual summaries.

## 2026-12-12 · Before accessing grade or observations

38447 passed the clustered tail comparison but caught an integer output cast when effective-support inputs were whole numbers. Use explicit FP64 for both squaring and division. Repeat all three fixtures at the same CPU budget.

### 2026-12-12 · Corrected arithmetic

38451 passed all three tests in 1.93s with .43 GiB sampled anonymous. The [fixtures](../../tests/test_discovery_mass_allocation.py) check packed exposure versus direct enumeration, integer zero-visit bins, tail orientation and both independently fitted RR changes.

## 2026-12-12 · 38472 paired read

The [paired analysis](../../scripts/discovery/mass_allocation_grade.py) recovered every full-population mean of [38468](2026-12-12_discovery_mass-grade.md) from its signed compact counts, grade SHA-256 `9ca01b990b7b5efaf45397820129c2065dd7f7c831a7779ddf22721194264d1e`. The [allocation read](2026-12-12_discovery_mass-allocation.md) reported 3.24% to 12.50% of m/z power on coordinates with ≤16 effective FIT owners. There were 4,509 owners in each tail. Bottom and top cutoffs were .0423% and 1.3092% for original rare share, 1.0600% and 15.8228% for adaptive rare share, and −11.0083 and −.7368 percentage points for the decrease. Even in the most favorable quartile the cutoff for a decrease is negative.

| Ranking variable | Tail | Mass minus Structure RR@25 | Joint minus anchor RR@25 |
|---|---|---:|---:|
| Original | Bottom | -.00821 [-.02168, +0.00526] | -.00176 [-.01507, +0.01156] |
| Original | Top | -.00344 [-.01662, +0.00975] | -.00715 [-.02159, +0.00728] |
| Original | Top minus bottom | +0.00477 [-.01388, +0.02343] | -.00540 [-.02456, +0.01376] |
| Adaptive | Bottom | -.00890 [-.02180, +0.00400] | +0.00416 [-.00976, +0.01808] |
| Adaptive | Top | -.00768 [-.02117, +0.00581] | -.00643 [-.02100, +0.00814] |
| Adaptive | Top minus bottom | +0.00122 [-.01773, +0.02016] | -.01059 [-.03063, +0.00946] |
| Decrease | Bottom | -.01098 [-.02517, +0.00321] | -.00504 [-.01950, +0.00943] |
| Decrease | Top | -.00689 [-.02008, +0.00631] | +0.00118 [-.01282, +0.01518] |
| Decrease | Top minus bottom | +0.00409 [-.01569, +0.02387] | +0.00621 [-.01392, +0.02635] |

The two gaps on the decrease axis point in the expected direction but fall short of the predicted +.008. Neither of the point estimates in the highest decrease quartile reached +.005. All 18 simultaneous intervals contain zero. A concentrated loss from weaker coordinate support is plausible and unproven. Family resampling does not cover training variation, repeated use of this panel or confounding by measurement complexity.

The same process as the aggregate allocation read used 4.018 CPU-s, 1.607 GiB peak RSS and 1.012 GiB sampled anonymous. No grade or projection changes.
