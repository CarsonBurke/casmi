---
date: 2026-12-12
line: discovery
arm: reaction-transfer
status: completed
result: "41692, 4008 FIT-held joint +.00770 SE .00122, independent +.04494. Exposed joint prospective +.00034 [−.00235,.00301], W1 +.00014, history −.00033. Direct independent retained W1 .21151 vs .22122 chance."
topics: library-matching, inverse, forward-model, eval-protocol
code: scripts/discovery/reaction_memory_issue.py, scripts/discovery/reaction_memory_grade.py
scratch: data/tmp/discovery_reaction_memory_20261212/
---

## 2026-12-12 · Pricing identical measured opportunities in a real contest

Searches for reaction-memory and atom-triad point to [41672](2026-12-12_discovery_reaction-memory.md), [41589](2026-12-12_discovery_atom-triad.md), [41581](2026-12-12_discovery_atom-reciprocal.md) and [41394](2026-12-12_discovery_atom-endpoint.md). [Reaction claim](../ideas/reaction-memory.md). Estimate joint K1 activation probabilities from all and only 61,952 eligible FIT owners. Retain physical opportunity and donor weighting exactly as 41672. Apply once to 4,008 family-held rows and atom_challenge_issue positions on exposed history, prospective, W1, H1 and NP500. No reserved inputs. No model selection by any panel, no promotion.

On the signed leading 15 candidate positions, match unambiguous K1 light and heavy masses within .0002 Da simultaneously and with identical opportunity. Accumulate log likelihood differences on each matched partition. Average two observations if quantization changes the ion assignment. Weight each contrast by the opponent's frozen softmax probability. This recovers the pairwise log likelihood difference on a two-item slate and makes the total adjustment average zero under the prior. Use .25 update as primary, 1.0 sensitivity, standalone as in the challenge grader. Controls recorded under that grader's seven required names. Graph is the expected reaction adjustment under opportunity-only activation, global restricts to R0 endpoints, joint uses R2, independent sums own log likelihood versus exposure without any matching requirement, uniform uses equally probable opponents, isolated uses only the direction conditional on exactly one side active, blind subtracts expected null margin and treats opponents as equally probable. Additional controls swap direction, collapse side assignment, and refit on higher-reliability outcomes. No target access to configure or select a contest. In validation, preserve natural first 15 slots; measure all 4,008 with unrecalled zero and also report retained. At evaluation, never change unselected positions. Match all five atom_challenge_grade controls and paired family draws. No tuning.

Prediction +.005 to +.015 internal, +.001 to +.006 prospective, W1 ±.002 and lower transport on H1/NP500. Expect independent to show replacement signal and weak addition to strong baselines. Treat any benefit on exposure-biased history cautiously. Compare direct and anchored evidence, and report how often a nonconstant shared adjustment is even possible. No GPU. First issuance jointly, 3 CPUs 6 GiB 103s guard, predict .009 CPU-h and 4.4 GiB mapped RSS/1.85 anonymous vs 41658 ~10 CPU-s and 41672 ~7 CPU-s with ~.7 anonymous plus hashes of all smaller panels. Freeze the resulting response tape and fitted sparse counts separately, explicit sign check of the directed pair law and same cut. Fixture tests 1 CPU 3 GiB 36s .003 CPU-h and .8 GiB anonymous vs ~6 CPU-s imports. Grade 2 CPUs 5 GiB 66s .006 CPU-h and 2.8 GiB RSS/1.4 anonymous vs contracted roster checks and intervals on five panels ~10 CPU-s. Keep only compact trained frequencies, anchored and control prices and aggregated grades.

### 2026-12-12 · Issuance before grading

41685 passed six fixtures (peak .65 GiB anonymous). 41688 sealed 2458350a2a1010e29925792c39aa230dd1150fbc1825c8644487e8c12adcacb2, 12.56 CPU-s including imports, 3.445 GiB RSS, 1.044 GiB anonymous. Across all six panels no difference in observed activation across opponents sharing a partition. Before grading, add a diagnostic to disambiguate the standard standalone (posterior-weighted with stable order, so still uses incumbent information). Report retained mean reciprocal rank under uniform random ordering within exact ties for every raw arm plus a chance baseline. Independent and uniform here each use no incumbent prices within the selected shortlist.

### 2026-12-12 · No broad transfer to exposed menus

[41692](../../data/tmp/discovery_reaction_memory_20261212/challenge_grade.json) 797206b0, 16.81 process CPU-s incl imports, 2.45 GiB RSS/.94 anonymous. Primary pointwise interval from common paired family draws for exposed panels. FIT-held uncertainty is a normal approximation from family SE .00122. FIT-held excludes unavailable all-128 owners before selecting first 15. Its 477 targets outside those 15 receive zero. Exposed scores retain unchanged original credit as in atom_challenge_grade. Direct reads have a different denominator, only retained answers, no anchor order for ties, and no historical weighting. Uniform is shared evidence vs a uniform opponent. Independent is the sum of K1 log-likelihood ratios to exposure. Chance .22122 for 15.

| Panel | Active / all | Retained | Base | Joint Δ [95%] | Full Δ | Independent Δ | Direct uniform | Direct independent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FIT-held | 3967/4008 | 3531 | .57673 | +.00770 [.00531,.01009] | +.01643 | +.04494 | .38791 | .52666 |
| History | 667/845 | 513 | .57383 | −.00033 [−.00309,.00210] | +.00108 | −.00060 | .25881 | .25763 |
| W1 | 615/845 | 762 | .78051 | +.00014 [−.00010,.00043] | −.00515 | +.00064 | .21340 | .21151 |
| Prospective | 1277/1438 | 1223 | .76289 | +.00034 [−.00235,.00301] | −.00303 | +.00055 | .32673 | .37493 |
| H1 | 71/154 | 122 | .55442 | +.00008 [−.00012,.00030] | −.00010 | +.00450 | .21415 | .22039 |
| NP500 | 371/500 | 474 | .83485 | +.00040 [.00000,.00114] | −.00361 | −.00174 | .19582 | .20494 |

Seven prospective firsts gained and seven lost. No net firsts on W1/H1/NP500. Simultaneous intervals include zero on all exposed panels. Internal swap −.00168, null −.00081, stronger observations +.00898, direction only +.00240. Prospective retained joint NLL −.00183 vs +.00402 swapped. NP500 joint +.00217 vs −.00181 swapped. These small changes do not support deployment. Direct W1 vs history differs despite the same 845 owners, but both retained coverage and competitors differ. Diagnose these separately. [Issue](../../data/tmp/discovery_reaction_memory_20261212/challenge.json) binds library.npz 9.7 MiB and challenge.npz 9.9 MiB, FIT-only counts and six analysis tapes.
