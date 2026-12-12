---
date: 2026-12-12
line: discovery
arm: retrieval-early
status: completed
result: "41287–89 Duplex pass 6 vs 24 W1, H1, NP500 listed-hit RR@25 +.00945, +.03568, +.01168 but native −.01476, −.00348, −.01237. No reliable calibration gain."
topics: inverse, training-recipe, kaggle-serving
code: scripts/discovery/retrieval_early.py
scratch: data/tmp/discovery_retrieval_early_20261212/
---

## 2026-12-12: A matched production trajectory through v13

Records find early checkpoint and retrieval checkpoints returned no 40921 comparison. Training dynamics returned [carrier contrast](2026-12-12_discovery_carrier-contrast.md), [40921](2026-12-12_discovery_retrieval-production.md) final training sampled NLL .0251 vs .5495 after three passes. [41278–80](2026-12-12_discovery_retrieval-null.md) removing a global FIT background from native scores failed on W1/H1/NP500. A possible alternative explanation lies in late memorization of the specific catalogue negatives in the training slates. Replay precisely the first 12/24 balanced passes, collecting parameters on device after passes 1, 3, 6 and 12 then discarding them as soon as the independent v13 prices are frozen. Every loss component for each pass must equal the original trajectory. No change of owner schedule or full length learning rate path. 24-pass signed 41174 prices as control. Analyze the complete and listed-only native RR, ±.25 within source and formula swaps, and the late update (24−6) as a retrieval or nuisance term. Include the same W1 top-25 calibration on trajectory features with explicit rank and score controls. Predict nonmonotonic transfer, H1 or NP500 six-pass raw gain ≥.015, listed native gain ≥.01 and source-restricted +.25 mixed W1 within .004 of v13. Preserve the exposed interpretation.

One 5 CPU 5 GiB host 27 GiB device 102s gpuscope fit + issue. 40921 identical prefix ~35.8s replay + 14–17s schedule and 41174 ~7s scoring two models. Three GPU snapshots add ~2.26 GiB beyond 21.60 reserved, no intermediate device to host parameter copies. Forecast 62–78 GPU-s, .032 CPU-h, 3.1 GiB RSS vs 1.83 anonymous schedule and 2.36 GiB mapped RSS prior issue. Measured matched profile [40909](2026-12-12_discovery_retrieval-production.md). CPUjob separate grades with 2 CPUs 5 GiB 64s each ~.008 CPU-h 2.9 GiB RSS relative to 41278–80 9–17 CPU-s and 1.42–2.87 GiB mapped RSS. No calibration choice based on these labels.

### 2026-12-12: Conditional controls before reading

Use identical nomination rows and eight merged-family partitions as 41278, applying the same W1 coefficients without extra fitting to H1 and NP500. Compare score and rank alone to score, rank and all five trajectory snapshots. Require exact scores at pass 24 against the 41269 input control. The late-update comparison is pass 24 minus pass 6. Other cuts in [41278](2026-12-12_discovery_retrieval-null.md) retain the exposure caveat.

### 2026-12-12: 41284 trajectory and 41287–89 transfer

[Issue](../../data/tmp/discovery_retrieval_early_20261212/issue/receipt.json) cc58dce45a7e63a23f4b4c306f4d206a4f6eed1f65d8a09af6e17be0d693222b. All 60 recorded loss entries matched the 40921 prefix. 1,668 steps, 33.70s replay, 51.83s setup and training, 2.96/.48/1.41s for four views per historical panel. 83.30 CPU-s, 2.86 GiB mapped RSS, 2.05 anonymous and 22.76 reserved device.

| Pass | [W1](../../data/tmp/discovery_retrieval_early_20261212/w1.json) native mixed | [H1](../../data/tmp/discovery_retrieval_early_20261212/h1.json) | [NP500](../../data/tmp/discovery_retrieval_early_20261212/np500.json) | Listed-only hits W1 | H1 | NP500 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | .07734 | .02742 | .02259 | .30415 | .25523 | .28605 |
| 3 | .13124 | .03112 | .02773 | .38524 | .27861 | .31705 |
| 6 | .15138 | .04644 | .04120 | .39582 | .27983 | .31187 |
| 12 | .15642 | .04485 | .04603 | .38796 | .25219 | .30946 |
| 24 | .16614 | .04992 | .05358 | .38637 | .24415 | .30020 |
| 24 less 6 | .00582 | .00685 | .00049 | .05099 | .07215 | .03863 |

Pass 6 vs 24 standalone native −.01476 [−.03524,.00571], −.00348 [−.04084,.03388], −.01237 [−.03242,.00768] simultaneous family intervals. Within listed-only hits +.00945 [−.01008,.02947] nominal W1, +.03568 [−.04952,.12088] simultaneous H1 and +.01168 [−.02471,.04806] simultaneous NP500. Earlier learning may trade off source discrimination against ranking listed competitors. .25 swap at pass 6 against v13 −.00639/−.00236/−.00635. No positive slope among the five snapshots improved on any of the three fixed controls. Score and rank alone retained all v13 aggregate RR. Adding the five signals −.00092 [−.00380,.00196], −.00023 [−.00095,.00050], +.00065 [−.00135,.00265]. W1 calibration family-held, external transfer full W1, bands condition on fitted predictions. 8.17/8.09/13.49 CPU-s, 1.49/2.53/3.01 GiB mapped RSS and 1.00/1.01/1.43 anonymous.
