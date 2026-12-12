---
date: 2026-12-12
line: discovery
arm: product-power-opportunity
status: completed
topics: inverse, forward-model, architecture
result: "40288/89/95. Of 1,710 clean supplied within-formula errors, 1,105 have identical K1 product sets including ≥2 in one scan. ≥3 shared products carry 38.6% of selected subprecursor power at K1 vs 75.3% at K1+K2."
---

## 2026-12-12: product-power-opportunity (discovery)

How often do simultaneously supported products offer a route to ordering two structures whose exact fragment locations already agree? [40203](2026-12-12_discovery_branch-mass-contrast.md) found broad one-cut mass support already captured most reciprocal ester assignment among distinct branch inventories, and equal signatures leave no such information. [38955](2026-12-12_discovery_cleavage-audit.md) saw smaller sensitivity to deleting raw power than to changing endpoints. [37297](2026-12-11_v35_likelihood-scale.md) diagnosed concentration from intensity multiplication in an older likelihood. Neither asks what order-specific relative intensity can recover with a normalized product allocation. See [conditional product power](../ideas/conditional-product-power.md).

Use the frozen [39845](2026-12-12_discovery_cross-formula.md) signed supplied receiver and 39862 exposed history and prospective products. Attach post-issue truth with their existing judges only. Keep contact-free supplied separately. No new custody release or fitting, no supplemental labels or blind evaluation. Compare the true offered structure with the highest competing structure of its composition under the frozen model, stratify by errors and report sensitivity to prior-chosen competitors. Report current conditional order under the seed, one-cut hazard and final likelihood, distinct exact observed products supported within a scan at one and two cuts, measured fraction, and concentration versus uniform allocation. Track common products as well as an optimistic truth-side conditional ceiling. Attach all denominators. This is a capacity bound and diagnostic of existing scores, no new measured score.

Predict ≥25% of misordered supplied contact-free truths have two co-supported K1 products with their leading rival in one scan, ≥12% have three, and two-cut proposals increase the latter by ≥10 points. Predict less than half of the selected product power is covered jointly by K1 on these errors. Expect the frozen hazard to improve over seed among prior-chosen pairs whose support count favors truth, but little gain where the supported sets coincide. A low two-product opportunity or small retained mass calls for incomplete-support inference. Variable support can reward abstention, so downstream controls should center increments within support size, preserve scan and mass strata on permutation and test raw formula calibration separately.

Cost before running, 0 GPU-s. Synthetic tests .002 CPU-h, analytic .0008 for imports and tiny segments, .7 GiB RSS minimum, 1.1 expected, 3 GiB cap. Each role .003–.009 CPU-h and 1 CPU, analytic .002 for authentication, loading the menu and sparse pass over selected rivals and targets. Expected 2.6–3.3 GiB mapped RSS, 1.2–1.7 GiB anonymous, minimum 1.1 GiB for authenticated physical and menu plus interpreter, 4 GiB cap and 52 s per role. Store anonymous aggregates only.

### 2026-12-12 · Support overlap is much larger than anticipated

[Reader](../../scripts/discovery/product_power_opportunity.py). Use distinct observed products at measured loss >1 Da, summing within-scan fractions on the 96 retained peaks. Repeated compatible routes and directions are one physical peak. Common support means the same observed peak position, including a common acquisition. It does not imply identical formula, transfer or site. The native one-cut and two-cut windows are permissive. A separate fixed absolute product residual ≤5 mDa checks accidental matches. Comparisons use stable menu order for ties and exclude missing answers and owners with no other offer of the truth composition. The raw roles do not have a second contact-free mask. Supplied clean means no exact answer SID on any FIT positive, negative or unreached menu. Counts are per distinct exposed question. Errors are within the offered answer composition, including those where another formula wins globally.

| Role | Exposed | Reached | With rival | Frozen within-composition errors | ≥2 common K1 | ≥3 common K1 | All K1 equal and ≥2 | ≥3 common K1+K2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Supplied, clean mask on reached onward | 18,038 | 6,423 | 6,416 | 1,710 | 1,613 | 1,513 | 1,105 | 1,694 |
| Prospective products | 1,438 | 1,233 | 1,227 | 270 | 206 | 184 | 115 | 257 |
| History products | 845 | 519 | 511 | 196 | 155 | 132 | 73 | 179 |

One-cut common ≥3 survives the 5 mDa check on 1,436, 165 and 111. Each scan supplies unit total power before 96-peak selection. On these three error populations selected subprecursor sums were 8,169 / 10,437 scans, 1,091 / 1,654 and 351 / 443. Common K1 products in scans with ≥2 of them carried 46.2%, 30.5% and 31.6% of that subprecursor sum. At ≥3, K1 38.6%, 25.5%, 29.4% against K1+K2 75.3%, 57.2%, 65.6%. Requiring ≥3 even after adding K2 therefore leaves 24.7% to 42.8% of selected subprecursor power outside common support, in addition to truncation and precursor signal. The 5 mDa K1+K2 sensitivity yields 64.5%, 48.3%, 55.1%. Errors substantially exceeded the count forecast. The incremental acquisition coverage from K2 was also material despite high K1 coverage by owner.

An independently chosen highest competing seed score isolates the preexisting evidence advantage from selecting on final errors. Among 3,760 clean supplied pairs with more observed K1 positions for the truth, seed, hazard and 39845 joint correctly ordered 2,194, 3,476 and 3,582. Among 1,822 with exactly the same K1 support and ≥2 in a scan, these counts are 909, 963 and 1,006. On 254 and 96 raw counterparts the latter are 152/167/170 and 47/48/50. Same support is a strong target for new chemical discrimination. The concentration in the archived aggregates gives an optimistic per-answer gain in log score if the power vector were given, not a bound on ranking gain or headroom that need be learnable.

40285 three synthetic tests, 4s, .42 GiB anonymous. 40288/89/95 supplied, history, prospective totals 11.61/18.55/12.43 CPU-s, mapped peak RSS 2.77/2.96/3.05 GiB, 1.06/1.27/1.44 GiB anonymous. Aggregate artifacts in data/tmp/discovery_product_power_opportunity_20261212/receiver.json (38,282 B, 9cb860ff), history.json (18,422 B, 92db63c0) and prospective.json (18,677 B, 076a06d2). No candidate-level data retained.
