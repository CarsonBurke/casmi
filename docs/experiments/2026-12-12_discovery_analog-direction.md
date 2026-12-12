---
date: 2026-12-12
line: discovery
arm: analog-direction
status: completed
result: "40980. Assignment vs symmetric −.00118 prospective [−.00444,+.00208] and −.00410 historical. Screened vote +.00303 [−.00173,+.00780] prospective, +.00064 historical."
topics: library-matching, analogs, inverse, shortcut-leakage
code: scripts/discovery/analog_direction.py
scratch: data/tmp/discovery_analog_direction_20261212/
---

## 2026-12-12 · How much comes from the match assignment?

Search for donor centering and family withholding found [40584](2026-12-12_discovery_rival-gradient.md) adjusting rival exposure rather than analogs and [38841](2026-12-12_discovery_analog-memory.md) documenting exact donor equals negative on all 659 menus with an exact donor. [40943](2026-12-12_discovery_analog-geometry-kernel.md) projected five spectral responses and one precision term against each of five kinds of similarity to eight query-selected measured donors. Conditioning lifts FIT over an independent control by .00461 nats per exposed target, but the held E180 gain in RR persists even after reversing all responses. [The mechanism](../ideas/analog-geometry-kernel.md) could improve directional information or just learn the difference between familiar chemistry and an exact training identity.

Keep both denominators and all signed inputs, code, prices and splits. Zero new label access before sealing. First isolate exactly the component that is invariant to any permutation of the spectral matches within the same set, averaging the five responses across active donors and retaining the confidence term. Conditional minus this symmetric arm measures the effect of assigning the spectrum to its donor. Conditional minus scalar decomposes exactly on the logit scale into the symmetric correction and the residual contrast. Second, fit a centered model using only this assignment contrast, subtracting the mean over active donors. Include no confidence term. Compare it to an unconstrained fit that excludes every donor similar to *any* offered drawing at ≥.60 joint Tanimoto before centering and solving in the remaining subspace. This excludes known negatives from both training and application, matches neither truth nor role, and shares fixed zero on empty or single-donor bags. Compare a symmetric no-near fit on the same screened donors and a no-near drawing vote, handling inactivity in the same way as 40926. Keep all eight neighbors in the issued tapes and remove at most their contributions. No replacement donors. Analyze masks for exact and ≥.60 donor contact, strong versus weak and per-source as before, all exploratory. The same fingerprint can occur for distinct molecules. External references absent from this experiment. No deployment.

Fit using 40926, same RMS scale, summed ridge 10, all 65,960 retained FIT positions, apply to all historical 845 and prospective 1,438. Compare original conditional vs base and symmetric, symmetric vs base, centered vs base, screened centered vs base and centered, screened symmetric and screened drawing vs base. Eight simultaneous paired family contrasts, 8,192 draws. Predict assignment worth <.002 in RR prospective despite .005−.012 nats NLL improvement, screened symmetric gains below .002 and screened centered operating near +.002 with little movement on history. Expect the ≥.60-contact menus to account for most of symmetric's gain.

Measured 40926 floor features 1.94s including upload, 4.35 GiB CUDA reserved and 1.58 GiB anonymous for two global designs. Retain one design at a time and reuse the two projections. Expect .003 CPU-h and 7–14 GPU-s vs .6s optimizer, .8s projection and 5s imports, authentication and upload. Host RSS ~2.3 GiB, anonymous ~1.6, device ~4.5 GiB. 1 CPU 3 GiB host, 7 GiB CUDA with 39s cap. Fixture 1 CPU 2 GiB 28s, .002 CPU-h, expected .75 GiB RSS vs .0013 and .5 GiB imports. Grade CPU only 2 CPUs 7 GiB 72s, .007 CPU-h, 3 GiB RSS and 1.5 anonymous vs 40943 23.76 CPU-s and 2.97 RSS. No new molecular values.

### 2026-12-12 · Separating resemblance from assignment

40967 passed decomposition fixture including a missing donor, a screened donor and empty menus (.55 GiB peak anonymous). 40972 [signed offers](../../data/tmp/discovery_analog_direction_20261212/orders.json) ec6816c7, maximum reconstruction error 6.97e−6 log units on every held position. 12,252 retained FIT queries with any near donor and 2,028 with an exact fingerprint. The screened voting coefficient is 11.70762, up from 4.42 with all donors. Centered, screened centered, screened symmetric and screened voting fits reduced penalized per-retained FIT loss by .01833, .01366, .01418, .01283. 9.82 CPU-s including optimizer .396s. Peak 2.20 GiB RSS and 1.58 anonymous, 4.79 allocated / 6.53 device reserved. The 1.74 GiB allocator gap reflects retaining both designs to avoid redundant projection and interleaving 25- and 30-column fits. Sampled telemetry set 40952/64/65/71/72/73/74 77 W and 8.4 GiB, with the short optimizer mostly outside the sampler. 40980 [assessment](../../data/tmp/discovery_analog_direction_20261212/grade.json) c5f469ba, 23.84 CPU-s, 2.84 GiB RSS and 1.29 anonymous.

| RR@25 | Scalar | Conditional | Symmetric | Centered | Screened centered | Screened symmetric | Screened vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prospective 1,438 | .762887 | .766406 | .767587 | .766862 | .766620 | .765267 | .765920 |
| Historical 845 .85/.15 | .573834 | .569946 | .574050 | .572860 | .573106 | .576649 | .574478 |
| Enveda-180 700 | .8441 | .8517 | .8540 | .8511 | .8486 | .8513 | .8518 |
| Historical tims 496 | .4183 | .4156 | .4197 | .4179 | .4182 | .4223 | .4199 |
| Prospective near 181 | .7881 | .8091 | .8193 | .8148 | .7981 | .8019 | .7991 |
| Prospective far 1,257 | .7593 | .7603 | .7601 | .7600 | .7621 | .7600 | .7611 |

Conditional minus symmetric −.001182 simultaneous 95% [−.00444,+.00208] prospective and −.004105 [−.01056,+.00235] historical. On prospective, NLL .618 scalar, .605 symmetric, .601 conditional. The assignment contrast reduces loss but has no demonstrated ranking gain. The 181 near questions account for about 84% of the symmetric gain over scalar. 28 with exact bit contact account for 35%. A true family is already deliberately absent, an important confound. Near contact is defined over all entries. It does not indicate that the answer has a match. Screening does not remove every family-level correlation.

With ≥.60 interactions removed the screened symmetric fit gained .002380 [−.00278,+.00754] prospective and .002815 [−.00282,+.00845] historical. Screened vote gained .003033 [−.00173,+.00780] and .000644 [−.00553,+.00682]. The role pattern and simpler arithmetic favor a test of the screened vote for serving if measured search is cheap. Absolute ranking gain remains uncertain. No leaderboard inference, no shipment.
