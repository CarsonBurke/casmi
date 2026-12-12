---
date: 2026-12-12
line: discovery
arm: observed-tail-inventory
status: running
result: unknown
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_tail_inventory.py
scratch: data/tmp/discovery_observed_tail_inventory_20261212/
---

## 2026-12-12 · What limits observation leverage?

Search for 39254, observed-tail-power, repeat-support located [the observation census](2026-12-12_discovery_observed-ion-tail.md) and [the frozen full-scan controls](2026-12-12_discovery_observed-tail-power.md). Strong dose sensitivity was observed on both raw roles, while K1 message sensitivity was small on the leading dose. Analyze only the signed 39698 corrections and 39332 support for observed history and prospective. No targets, evaluation grades, new prices or fitting.

Recover exact reciprocal scan-pair addresses including shifted +11.2334 mDa null among the identical scan pairs. Check against 39254 per-owner totals. Require same adduct, ≤10ppm precursor and unique reciprocal 5ppm fragment. For each mark pair count if any one candidate exposes both marks and if it exposes the same K1 or K2 route, orientation, H transfer, carrier mode, carrier species where used and retained isotope count on both. Ask whether any such route also explains an original retained response on that same candidate. Count response, acquisition and physically shared route evidence against obligations incurred from all potential channels. Examine differences between counting responses and distinct support scans. Distinguish acquired repeats with a retained counterpart from pairs with both responses hidden and no retained explanation, including changed energy. The shifted null is close enough to lie within the signed broad matching tolerance, so exact route overlap on this null is possible.

Measure candidate-centered sensitivity of each frozen physical correction delta against theoretical opportunity counts and incremental observed support. Report raw owner and owner × formula contrasts, average correlations over nonconstant within-group vectors. Compare unit-dose all−zero with sum of repeat−zero and nonrepeat−zero, and capped repeats with message-suppressed scores. Predict unit-dose shifts anticorrelate with physical inventory by at least .3 on average, and added K1 nonlinearity is <10% of all unit-dose variation. Predict >40% of observed both-missing pairs lack any route shared with retained evidence in the menu. No claim of truth-specific causal leverage.

Synthetic fixtures, 1 CPU 2 GiB 40s .003 CPU-h .85 GiB RSS vs .001 CPU-h .4 GiB JIT baseline. Two-role projection via cpujob, 2 CPUs 5 GiB cap 96s, estimate .011 CPU-h 3.4 GiB RSS 1.8 GiB anonymous vs ~9s authenticated openings, .3B linear sparse comparisons and .4 GiB interpreter. Retain only aggregate evidence. No GPU.
