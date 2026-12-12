---
date: 2026-12-12
line: discovery
arm: observed-tail-inventory
status: completed
result: "39821 raw prospective. 397,015 of 686,517 omitted repeat pairs share a K1/K2 route without a retained witness. Mean within-owner unit-dose price correlation −.393 with inventory vs −.080 with omitted shared routes."
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_tail_inventory.py
scratch: data/tmp/discovery_observed_tail_inventory_20261212/
---

## 2026-12-12 · What limits observation leverage?

Search for 39254, observed-tail-power, repeat-support located [the observation census](2026-12-12_discovery_observed-ion-tail.md) and [the frozen full-scan controls](2026-12-12_discovery_observed-tail-power.md). Strong dose sensitivity was observed on both raw roles, while K1 message sensitivity was small on the leading dose. Analyze only the signed 39698 corrections and 39332 support for observed history and prospective. No targets, evaluation grades, new prices or fitting.

Recover exact reciprocal scan-pair addresses including shifted +11.2334 mDa null among the identical scan pairs. Check against 39254 per-owner totals. Require same adduct, ≤10ppm precursor and unique reciprocal 5ppm fragment. For each mark pair count if any one candidate exposes both marks and if it exposes the same K1 or K2 route, orientation, H transfer, carrier mode, carrier species where used and retained isotope count on both. Ask whether any such route also explains an original retained response on that same candidate. Count response, acquisition and physically shared route evidence against obligations incurred from all potential channels. Examine differences between counting responses and distinct support scans. Distinguish acquired repeats with a retained counterpart from pairs with both responses hidden and no retained explanation, including changed energy. The shifted null is close enough to lie within the signed broad matching tolerance, so exact route overlap on this null is possible.

Measure candidate-centered sensitivity of each frozen physical correction delta against theoretical opportunity counts and incremental observed support. Report raw owner and owner × formula contrasts, average correlations over nonconstant within-group vectors. Compare unit-dose all−zero with sum of repeat−zero and nonrepeat−zero, and capped repeats with message-suppressed scores. Predict unit-dose shifts anticorrelate with physical inventory by at least .3 on average, and added K1 nonlinearity is <10% of all unit-dose variation. Predict >40% of observed both-missing pairs lack any route shared with retained evidence in the menu. No claim of truth-specific causal leverage.

Synthetic fixtures, 1 CPU 2 GiB 40s .003 CPU-h .85 GiB RSS vs .001 CPU-h .4 GiB JIT baseline. Two-role projection via cpujob, 2 CPUs 5 GiB cap 96s, estimate .011 CPU-h 3.4 GiB RSS 1.8 GiB anonymous vs ~9s authenticated openings, .3B linear sparse comparisons and .4 GiB interpreter. Retain only aggregate evidence. No GPU.

### 2026-12-12 · Matched opportunities and physical anchors

[39821 aggregates](../../data/tmp/discovery_observed_tail_inventory_20261212/report.json) reproduce every 39254 owner's scan-pair counts. Receipt 4413a3b4. The candidate must support both responses through exactly the same directed route. A retained witness is a measured ion among the original 96 with the same route on this candidate. A pair counts once at the strongest level found on any candidate. The three rightmost columns partition the both-omitted pairs.

| Acquisition role and control | Reciprocal pairs | Both kept | Both omitted | No shared route | Shared route only | Also witnessed among 96 |
|---|---:|---:|---:|---:|---:|---:|
| History | 88,289 | 13,448 | 65,989 | 10,266 | 39,803 | 15,920 |
| History shifted | 10,288 | 269 | 7,351 | 643 | 4,067 | 2,641 |
| Prospective | 830,750 | 79,212 | 686,517 | 173,445 | 397,015 | 116,057 |
| Prospective shifted | 62,681 | 596 | 52,118 | 8,520 | 29,941 | 13,657 |

Prospective both-omitted responses lack any retained route witness 83.09% of the time. 333,057 pairs have a shared but unwitnessed route and different known energies, versus 27,419 in the shifted control. The conditional rate of shared routes without a retained witness among both-hidden pairs is 57.83%, close to the shifted control's 57.45%. An 11.2334 mDa displacement falls inside the 20 mDa minimum incidence window. These are many genuinely recurrent measured responses. A broad route match alone gives weak evidence that any specific structure generates them.

Compute correlations of each incremental log price against each feature within every nonconstant owner group and average them equally. Inventory counts all directed K1 and K2 alternatives. The shared-route count includes pairs with at least one omitted response. Distinct scans count scans with an assigned omitted repeat. The original column measures association with the unchanged independent score.

| Role | Dose | Inventory | Original | Shared routes | Distinct scans | Matched pair opportunities |
|---|---|---:|---:|---:|---:|---:|
| History | Unit all | −.425 | +.461 | −.121 | −.027 | −.120 |
| History | Capped repeat | −.319 | +.403 | −.003 | +.041 | −.002 |
| Prospective | Unit all | −.393 | +.424 | −.080 | +.037 | −.079 |
| Prospective | Capped repeat | −.309 | +.426 | +.029 | +.085 | +.030 |

Within owner × formula, unit-dose inventory correlations remain −.357 and −.322, respectively. The owner-centered interaction norm of repeat and nonrepeat unit doses is 2.39% and 1.27% of all-dose variation. K1 feedback on the capped-repeat policy is larger, 30.90% and 32.41% of capped-repeat variation. The latter includes changes to already retained K1 responses caused by appended messages. Small nonadditivity cannot exclude a preexisting interaction with those retained observations. The learned conditional sum subtracts a theoretical-rate penalty at every additional response. Its association with the size of the drawing's opportunity set remains strong even within formula. To distinguish physical support from repeated exposure, a next comparison could subtract an expectation matched to the omitted-peak population and measure residual mass agreement over distinct acquisitions. These diagnostics use no truths and establish no ranking gain.

39813 passed three fixtures, including identity of the new reciprocal pair walk, the shifted control and route changes in isotope or carrier. [39821 resource log](../../data/tmp/discovery_observed_tail_inventory_20261212/issue.log) measured 16.99 CPU-s, 2.70 GiB RSS, 1.25 GiB anonymous.
