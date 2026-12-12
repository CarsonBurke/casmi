---
date: 2026-12-11
line: v35
arm: common-calibration
status: completed
result: "37937 native v8 common ll_E preserves 94.39% same-formula order and 269.63/328 old shared leaders. Part 5 changes 27/845 raw leader sets, net +1 writer-only. Both calibrations read development outcomes."
topics: eval-protocol, forward-model, shortlist, prior-shift
code: scripts/v35/common_calibration.py
scratch: data/tmp/v35_common_calibration_20261211/
---

## 2026-12-11: common-calibration (v35)

### 2026-12-11 · Registration before numerical reads

Records search for Part-5 weights, full-data prior, factorised_params and common-calibration located [the original v32 architecture](2026-12-11_v32_e-grid-same-formula.md), [family-split calibration](2026-12-11_v32_c2-decomp-and-c3-arbitration.md), [live replay](2026-12-11_discovery_live-replay.md) and [37873](2026-12-11_v35_likelihood-proxy.md). No earlier common-calibration assay. On retained search keys the V34 approximation preserved just 41/328 hidden ll_E leaders. Can we apply the original six-term Part 5 projection to actual common-support E and v8 results? This experiment is replay and score transport, with no truth, labels, grade, identification metric, private data, reserve or tuning.

Source inspection found two different estimators. The released 559f7d91 coefficient file came from export_v32_params_only.py d9c81a7a fitting on both eval_1012_v13cond and extra_2148 labels. It is an engineering control only. In v31_prior_head_and_loco.py 9150d33e the archived OOF six-term output uses a separate fit outside each of five folds. Those weights were never separately exported. Recover their linear action by exact inversion on authenticated OOF predictions and independently verify on untouched rows. Require maximum absolute error below 1e−9 over every known retained score. Use only the visible 845-owner prediction projection. Read no answer identifier, query class, or unneeded prior component. Use the existing fold-only projection. Do not infer query regime from any answer. If measured regime fields are unavailable, eliminate the one owner-constant E slope analytically to recover the three shared auxiliary coefficients within each fold, then identify each owner's E coefficient on independent anchors. Check identification and coefficient support before applying to new rows. Test prediction arithmetic, held-out verification, clipping at ±20 and missing auxiliary terms.

Issue one vector per original Direct slot from the signed common v8 Forward summaries and the newly issued E tape. Compare against the original 24,230 measurements by source and writer overlap, including likelihood leader preservation. Predict that exact coefficient replay will be possible, but changed E rivals and physical conditions will keep recalculated ll_E above .1 MAE. OOF calibration used other development outcomes. It is suitable for engineering diagnostics only. Preserve log_L_E as the separate raw alternative without Part 5 or any new calibration. Report residual exposure to model selection and fixed-support conditioning.

All runs use cpujob and zero GPU. Digest / schema census one CPU/1G/16s, minimum one hash pass and interpreter .2 CPU-s/.08 GiB, estimate .3–3 CPU-s (.00084 CPU-h)/.24 GiB RSS. Synthetic fixtures one CPU/2G/24s, floor .6 CPU-s/.2 GiB, estimate 1–6 CPU-s (.0017 CPU-h)/.55 GiB RSS. Archive inversion plus validation two CPUs/3G/34s, floor 1 CPU-s/.4 GiB for signed projection and joins, estimate 2–13 CPU-s (.0037 CPU-h)/1.25 GiB RSS. Publication and comparison of each pre-issued common arm two CPUs/3G/32s, floor .5 CPU-s/.17 GiB for digest pass and matrix products, estimate 1–10 CPU-s (.0028 CPU-h)/.9 GiB RSS. Retain only coefficient and comparison receipts and the requested score vectors.

### 2026-12-11 · Regime selection and exposure

37886 confirmed the signed all-data export names both panel splits, and the assembled columns lack query_neutral_mass and query_adduct. CPU .230 s/.104 GiB RSS. In the absence of metadata the original block builder (lines 380–405) could use the answer's mass when selecting heavy status. Do not use that fallback. Derive classification solely from the measured 5dc3249f acquisition projection. Use any protonated/deprotonated scan and the median corresponding neutral mass with the 550 Da boundary, or the non-MH regime when no such scan exists. Require the adduct classes to agree with measured v8 MH availability. Test independent alternating owners per fold and class, checking that the calibration owners span the six columns. Exclude shared keys from inversion. Report any numerical disagreement. The inference values in this test come from archived outputs and measured spectra only. Predict no disagreements on the 24,230 primary search slots.

### 2026-12-11 · Disagreement and isolation check

37894 passed four fixtures. 37895 rejected the simple six-column inversion at maximum error 16.75594 (.72 GB anonymous, no output). Use the planned elimination of the one owner-constant E slope. In each fold project each of the three auxiliary features and the archived ll_E orthogonally to raw E within each calibration owner using the exclusive keys. Invert the resulting three-column operator on the same calibration owners only. Then recover each owner's scalar slope on the exclusive keys and require both the residuals on unseen shared rows and the deviation from a known regime coefficient to be under 1e−9. Use a median slope within each measured class of calibration owners to avoid a minority contaminating the estimate. Verify the complete result on disjoint owners. Count any mismatched historical regimes. Never use an outcome-derived assignment for new scores. The issued OOF calibration will use the measured acquisition regime independently of the historical assignment, with any discrepancy clearly disclosed. Same budgets for recovery and fixture validation. If the operator itself disagrees, isolate the misbinding before any issuance.

### 2026-12-11 · Verified decomposition

37904 passed five fixtures. 37906 [recovered](../../scripts/v35/common_calibration_archive.py) all five six-term operators, 3.499 CPU-s, 1.102 GiB RSS and .730 GiB sampled anonymous. Neither uid_to_neutral_mass nor uid_to_adduct existed in the metadata. Of 614 measured MH-light, 120 non-MH and 111 MH-heavy owners, exactly one measured heavy owner had an old light coefficient. This explains the complete 16.75594 discrepancy on the initial read, 25 slots and .013014 MAE over the retained search projection. The signed measurements establish a difference but do not say which historical mass fallback was used on this owner. Avoid either answer or candidate-median dependence at deployment.

The [archive](../../data/tmp/v35_common_calibration_20261211/archive.json) 670bb18e3c8dbbef12a0f51cdda8e5a08cc8ba18d3a745de535cecb3e2b87fe8 records the five operators, the separately authenticated all-data coefficients, measured regimes and no individual historical mass choices. Maximum replay error 2.84e−14 on 24,230 old scores when checking against their own numerically identified coefficients, including all shared offers. The 10,675 exclusive calibration rows on 427 owners identify the six terms per fold with condition number ≤13.91. The other 418 owners (11,926 rows) were outside every extraction solve. Their historical regime was verified using the original outputs on their own exclusive keys. The all-data projection with measured regimes differs from the archived OOF output by .22430 MAE.

Apply both fixed operators to all 34,615 candidates from [common E](2026-12-11_discovery_common-e.md) and [native v8](2026-12-11_v35_common-forward.md) with the v10_48 control as declared in common E. The measured class is held constant under both arms. Verify the float32 Forward anchor against the native float64 aggregation before projection. An independent read after issuance compares remeasured ll_E on both sides of retained pairs. Include uncentered accuracy and owner-centered MAE, same formula, near pairs as in 37873, and preservation of a previous likelihood leader among all 24,230 common keys. Also replace only shared keys to quantify the effect of mixing old and new scales. Comparisons exclude writer-only where the old value is structurally missing. Issuance still includes all these slots. Same preregistered publication-plus-comparison budgets per arm and one additional fixture run.

### 2026-12-11 · Control arm and independent validation

37925 passed eight checks. 37926 issued the v10_48 control. Recomputing ll_E on both sides retained .8430 of same-formula pair order and 151.63/328 old shared leaders. The direct effect of Part 5 is worth isolating. All 15 E slopes are strictly positive. Rank change within an owner between raw and calibrated E can therefore come only from auxiliary terms or rounding. Expect exactly zero changes for single-scan owners where the maximum and present adduct mean equal the sum. Check this and reproduce all published values using the direct scalar formula, independently of the design-matrix routine. Count top sets changed and fractional writer-only leader share before and after, including effect of using the exposed all-data control. No comparison to truth. This concerns downstream calibration only. The common E line covers its own raw residual effects.

One additional joint verification via cpujob one CPU/1G/16s, digest and arithmetic floor .18 CPU-s/.08 GiB, estimate .25–3 CPU-s (.00084 CPU-h)/.3 GiB RSS. Synthetic check under prior fixture budget. No GPU.

37937 issued native v8. Over 24,230 old keys its ll_E differs by .617 MAE, .297 when centered by owner. In the joint check also partition the net change in fractional writer-only leader count among the three auxiliary quantities. Use their three factorial insertion orders with uniform weight, starting from the positive multiplier of E. These arithmetic counterfactuals hold the observed likelihood and Forward summaries fixed, with no authority to select a subset.

### 2026-12-11 · Issuance, paired replay and scope

The [publisher](../../scripts/v35/common_calibration_issue.py) applied both fixed coefficient sets to every one of the 34,615 Direct slots. Inputs were 37935 common E fa6c3278 with 37918 v8 Forward 879662f9, and the E control 0c073975 with corrected V34 physics 22df6343. Both matched the signed E Forward anchor after the reader's float32 cast. The sums, maxima and adduct means themselves enter Part 5 in float64.

| Calibrated OOF score on 24,230 previously observed keys | v8 | v10_48 |
|---|---:|---:|
| MAE | .6168 | 1.0115 |
| Owner-centered MAE | .2965 | .6226 |
| Shared MAE | .6834 | 1.0138 |
| Shared generated MAE | .6863 | 1.0751 |
| Shared catalogue MAE | .6813 | .9714 |
| Bias on shared keys | −.4825 | +.1596 |
| All 77,585 non-tied shared vs exclusive pairs | .9455 | .8486 |
| Same formula, 72,573 pairs | .9439 | .8430 |
| Absolute old gap ≤1, 26,310 pairs | .8497 | .6838 |
| Old likelihood leader credit, all 845 | 619.63 | 282.69 |
| Old shared leader credit, 328 owners | 269.63 | 151.63 |
| Old shared credit replacing only shared, 328 owners | 231.00 | 169.71 |

The first two leader rows remeasure both sides and compare within the previously measured subset. The last replaces 3,105 shared measurements while holding 21,125 search-exclusive values fixed. A new top tie earns the fraction of its candidates also in the old top tie. The 328 owners had at least one shared key among their old likelihood maxima. The original approximate replacement in [37873](2026-12-11_v35_likelihood-proxy.md) retained 41/328. New calibrated v8 retains 231/328 in the matching replacement and 82.20% under common scoring. Both the upstream score scale and rivals change under the common calculation. The 10,385 writer-only keys have no comparable old value. The all-data v8 control gives .7041 MAE and .9439 same-formula order, and v10_48 gives 1.0577 and .8432.

37942 passed all nine [checks](../../tests/test_v35_common_calibration.py). 37943 [independently calculated](../../scripts/v35/common_calibration_check.py) the six terms for all four vectors to maximum discrepancy 7.11e−15. No first-place set changed on the 225 single-scan owners. All E multipliers are positive. On the full 845 slates including writer-only, the OOF auxiliary terms changed 27 v8 top sets. Fractional writer-only leaders went from 78.22 to 79.22, with two gained and one lost. Averaging the six insertion permutations, the maximum term contributed the net one, both adduct mean terms zero. The v10_48 auxiliaries changed 22 sets and left 104.16 fractional writer-only leaders after two gains and two losses. Its signed contributions were +.33 from maximum, +.83 from MH and −1.17 from non-MH. The separate all-data coefficients changed 28 and 18 sets respectively with zero net change in writer-only leaders.

**Use raw log_L_E for model analysis requiring independence from Part 5 fitting.** Load it directly with scripts.discovery.common_e.load on the upstream [common E release](2026-12-11_discovery_common-e.md). This avoids any Part 5 outcome-fitted weights and mass fallback. The fixed support, architecture selection and repeated development use still preclude an independent quality claim. For engineering diagnostics scripts.v35.common_calibration_issue.load accepts the following receipt hashes and an arm. It returns ll_E and the unmodified log_L_E. Explicit engineering=True adds full_ll_E, fitted on this panel. None of these change an existing protocol or establish an improvement in identification.

| Published file under [common calibration](../../data/tmp/v35_common_calibration_20261211/) | SHA-256 |
|---|---|
| v8/receipt.json | `76c9aa928b9a4fa8fe55db68719e47138165d44f16ba74bb23a5f22c5da558fc` |
| v8/comparison.json | `ef8229b184db6d3e03d2483b1f5cce8b37a77d786814a5cf176bbf1cd5846411` |
| v10_48/receipt.json | `94985801243157d433405b086eba663909fa3984ef5a2d84dad9d6487912c638` |
| v10_48/comparison.json | `3b920531d362fe603eab1e80554d97c5a3ca65b03872c348b6fb77f4b4420e49` |
| verification.json | `d4be353dc9ad846ab3d23153586b3c37ea1c36f8b2c2dce991288ff738be626e` |

37937 took .541 CPU-s/.248 GiB peak RSS, 37926 .543 CPU-s/.230 GiB and 37943 .382 CPU-s/.243 GiB. Archive, two calibrated NPZs and receipts, comparison reports and verification total 1,141,114 bytes. No GPU in this study.
