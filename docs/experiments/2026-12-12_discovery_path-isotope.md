---
date: 2026-12-12
line: discovery
arm: path-isotope
status: completed
result: "39838 TRAIN FIT only. Equal-prior path error .18515 finite mass and .18182 perfect chemistry on 445,822,513 supported candidate-peaks. Knowing the isotope split cuts .03382 on heavy parents, .000031 overall."
topics: inverse, architecture, formula-adduct, forward-model
code: scripts/discovery/path_isotope*.py
scratch: data/tmp/discovery_path_isotope_20261212/
---

## 2026-12-12 · How much does perfect mass calibration identify about the two-boundary paths?

Searches for isotope, hydrogen, mass calibration, parent drift and path-alias found [38874/75](2026-12-12_discovery_bridge-channel.md), [39125/36](2026-12-12_discovery_observed-two-channel.md), [39205/08](2026-12-12_discovery_path-alias.md), [39283/84](2026-12-12_discovery_observed-path-mass.md), [scan calibration](../ideas/cross-peak-mass-error.md), [the ongoing recurrent atlas](2026-12-12_discovery_charge-calibration.md) and [isotope satellites](2026-11-28_ideate-system_isotope-assignment-contrast.md). Here isolate the information content of signed mass and isotope assignments in the actual raw TRAIN menu. In [39640](2026-12-12_discovery_fit-routes-two.md) an extra H instead of a 13C label fit the same peak, differing by 4.47 mDa. The model counts alternatives with identical chemistry on distinct cuts. Even perfect mass accuracy need not tell which bond broke.

Treat the signed K1 and K2 hypotheses of one physical candidate and peak as a fixed finite experiment. Conditional on those hypotheses assign equal prior to each distinct physical path. A path includes its bond set, retained side, H transfer, carrier and number of parent heavy labels retained. The measured axes include both product and complementary loss. Their sum is the common parent up to rounding, so they provide one scalar mass contrast when the candidate and carrier are fixed. Recover the complete product inventory independently from endpoint counts for each ambiguous observation. Exact observation of formula and retained isotope is an optimistic limit for perfect knowledge of precursor and product error and isotope allocation. For M alternatives in D such classes, irreducible probability of selecting a wrong path under this prior is 1−D/M. Include a uniform chemical-outcome prior sensitivity read by granting each class the same mass. Report signed-tick and isotope-label ties separately.

Counterfactual Gaussian product error uses the exposure scale sqrt((1 mDa)² + (5 ppm × m/z)²). Given ordered predicted product masses, integrate the best possible decision under equal path priors. Correct probability equals (1 + sum erf(gap / (2 sqrt(2) sigma)))/M. For a known isotope allocation, sum one such numerator per retained-count group. Also report half-width error. These are conditional on the recorded hypothesis set. They measure information, not empirical labels or calibrated leaderboard gains. Compare all supported slot-peaks, heavy profiles, explicitly matched H/isotope aliases and the two modalities together. Give per-observation means and per-real-owner means. Do not treat one route from each identical composition as a new ion.

Test the actual supported carrier vocabulary separately. For every multiply-admitted virtual row, candidate and distinct measured precursor, recover the eligible precursor channels under the signed search rule. Integrate the posterior probability excluded by modal selection. Match all nonmodal alternatives directly, holding parent, acquisition, bond, H and isotope rules fixed. Measure new measurement support, alternative displacements, possible gains from changing the carrier once per parent across all its peaks, and the difference from unrestricted per-peak selection. No candidate, identified material, label, grade, held owner, training or test access outside the signed [FIT physical menu](2026-12-12_discovery_fit-routes-two.md).

Predictions before real analysis. At least 20% unrecoverable paths even with exact chemistry under the uniform-path prior. Finite uncertainty adds .002–.025 probability of a wrong path on all fitted peaks, >.03 on heavy parents. Knowing isotope allocation reduces this by <.01 overall. Fewer than 5% of retained positions admit an alternative channel and all alternatives recover fewer than .5% additional slot-peaks, though effect may concentrate on multiply-admitted scans. Use the recorded direct and loss signs, include an independent integral check and synthetic 13C, H, adduct, ion-polarity, ring and multiple-precursor controls.

CPU only. Fixtures two CPUs via cpujob, 3 GiB cap and 47 s per group, estimate .005 CPU-h and ~1 GiB RSS .6 anonymous vs .0015 CPU-h and .45 GiB imports and JIT. Profile disjoint signed FIT windows during the same authenticated scan as final analysis. Cache only aggregate diagnostics and verify shard sums. Forecast 70–180 CPU-s (.05 CPU-h), 4 GiB mapped 2.0 GiB anonymous. Lower bound .006 CPU-h for K1/K2 checks plus .006 CPU-h arithmetic over the ambiguous assignments and grouped support, 1.4 GiB anonymous. Four CPUs via cpujob 7 GiB 126s, adjust after profiling against signed volume. No GPU.

### 2026-12-12 · Synthetic identification checks

39772 exposed a test that changed its own inventory between carrier choices, fixed by copying the expected vector. 39774 four tests passed. 39818 covered two coherent C30H62 precursor channels, [M]+ with 13C or [M+H]+ monoisotopic. Multiple energies share the same choices while the other declared adduct remains fixed. 39831 all six tests passed, 7 s, .61 GiB peak anonymous. This includes signed readonly K1/K2 streams, left and right ring orientations, exact precursor consistency, 13C exchange, Gaussian numerical quadrature and grouped owner invariance. The signed [39816 archive](2026-12-12_discovery_fit-routes-two.md) contains 712,223,803 K2 events. The registered budget still applies.

### 2026-12-12 · 39838 conditional assignment limits

[Signed TRAIN FIT census](../../data/tmp/discovery_path_isotope_20261212/971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f.json) contains all 827,763,970 K1 and K2 paths on 445,822,513 matched candidate-peaks, 70,901 owners with support out of 70,902. There were 567,102,515 distinct product ion inventories including retained isotope counts, counting separately per candidate-peak. 210,735,992 candidate-peaks had multiple paths but only 107,780,027 had multiple inventories. The measured pair of int16 residuals plus isotope split merged different inventories on 26 candidate-peaks. Saturation and the stored mass precision have negligible influence on that distinction in this cohort.

Conditional probability of an incorrect physical path with equal a priori paths. The absent-measurement column grants knowledge of the finite hypothesis list. Finite σ assumes independent Gaussian product noise after the candidate and its precursor channel have been fixed. Exact gives the full product inventory and retained label. This last column is the fraction still lost even if both mass errors and the isotope split were known and exact masses uniquely resolved product inventory.

| Matched candidate-peaks | Count | Absent measurement | Finite σ | Known split at σ | Half σ | Exact |
|---|---:|---:|---:|---:|---:|---:|
| All | 445,822,513 | .28044 | .18515 | .18511 | .18308 | .18182 |
| Owner means | 70,901 | .27386 | .18275 | .18271 | .18073 | .17953 |
| Multiple paths | 210,735,992 | .59329 | .39169 | .39162 | .38731 | .38464 |
| K1 only | 58,260,289 | .04051 | .03318 | .03316 | .03296 | .03284 |
| K2 only | 341,088,232 | .27521 | .18814 | .18811 | .18631 | .18520 |
| Both depths | 46,473,992 | .61959 | .35367 | .35362 | .34752 | .34376 |
| Heavy precursors | 407,574 | .57927 | .24713 | .21331 | .21529 | .20795 |
| Same-cut H and isotope exchange | 278,493 | .73455 | .27981 | .23103 | .23418 | .22406 |
| Same-cut H and 13C exchange | 272,366 | .73550 | .28059 | .23094 | .23417 | .22395 |

The .18182 irreducible fraction was below .20 predicted, still large on multiply supported peaks. A prior uniform over distinct ion inventories then uniform over paths within each lowered that ideal limit to .16971. Predicting the ion inventory under its uniform prior instead of a particular route gives error .00418 overall and .05320 on heavy precursors. Revealing the number of retained isotopes lowers the heavy inventory error to .00746. The extra finite-noise error for path identity was .00333 overall and .03918 on heavy parents, both in forecast. Isotope labels recovered .000031 overall. Only 407,574 of 445,822,513 matches were heavy (.0914%). None of these probabilities imply candidate identity accuracy or limit the value of the residual against the background model.

9,075,427 offers cover 16,976,355 separate measured precursor and offer pairs. 4,814 offers across 734 owners admit at least one alternative. Of 8,153 ambiguous pairs, 4,496 allow another adduct. The 9,137 alternative branches change the heavy count 8,586 times and change the isotope type at fixed count 551 times. The signed engineering weights leave 304.02 expected assignments outside their chosen modes across all pairs (.03729 per ambiguous pair). For these ambiguous pairs rerun K1 and K2 on exactly the proposed alternative channels, requiring the same alternative for each distinct precursor across all energies. The per-peak column may combine incompatible parent assignments.

| Candidate-peak support on ambiguous precursors | Modal | Expected under proposal | Optimistic coherent | Per-peak union |
|---|---:|---:|---:|---:|
| K1 or K2 match | 129,855 | 129,758.26 | 138,685 | 139,616 |
| Both residuals within two assigned widths | 48,096 | 47,742.46 | 50,557 | 52,264 |

Coherent assignment can increase support by 6.80% locally, .00198% globally. Resolving same-composition paths remains a larger question. A model can integrate their rates into the predicted ion and condition on other ions with compatible routes. The carrier finding is conditional on retained offers, the current tolerance and branch prior. It does not cover upstream exclusion of true channels, isotope envelopes outside the marked peak set or test-distribution shift.

39838 four CPU workers, 78.68 CPU-s. First 6,083,568 events 1.074 s including setup, next 23,980,885 events .614 s. Total 6.78 s authentication, 16.83 s physical census and 4.97 s direct alternative replays. Peak RSS 9.65 GiB exceeded 4 GiB forecast because the scan visits nearly every file-backed K1 and K2 page, some shared across cgroups. Anonymous peak 1.51 GiB and cgroup peak including cache 6.65 GiB. No event array copies. Only the aggregate receipt is retained.
