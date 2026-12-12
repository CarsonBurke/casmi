---
date: 2026-12-12
line: discovery
arm: rel-issue
status: completed
result: "38539/38548. Cross-fitted 70,902 owners on 360,990,403 positions. Top-128 hit .90724, RR .47199. Frozen 18,038 receivers hit .93414 and RR .57697 with exact top-25 parity. Mass and width mix explains .00139."
topics: inverse, eval-protocol, retrieval-recall, training-recipe
code: scripts/discovery/rel_issue.py, scripts/discovery/rel_issue_grade.py, scripts/discovery/rel_issue_oof.py
scratch: data/tmp/discovery_rel_issue_20261212/
---

## 2026-12-12 · Model-selected competition before the reader

Search for adaptive-grade, rotation-support and read-depth found [38364](2026-12-12_discovery_adaptive-grade.md), [38214](2026-12-11_discovery_rotation-support.md) and [38485](2026-12-12_discovery_read-depth.md). A perfect second read of the first 128 Structure hypotheses reaches .93414 on 18,038 supplied inventories. The previous 32 alternatives per passage were sampled. The new reader must face the highest-scoring rivals in its own index, including the chance that none is correct.

Receiver first. Select the best 128 physical representatives per query by descending raw [38360](2026-12-12_discovery_adaptive-issue.md) Structure score, then ascending physical representative ID within exact ties. Preserve every owner, all 88,171,434 positions examined, no answer-dependent changes. Forecast exactly 2,249,921 nonpadding slots, .9341 hit rate at 128, parity of first 25 identities and .576972 RR@25 with [38420](2026-12-12_discovery_join-grade.md). Retain a signed menu of physical IDs, scores and owners with source and checkpoint binding. Attach a target index or explicit miss only after opening this release in a different process. Confirm old measured scores with the original tie tolerance. Do not open protected, private, reserve or submission answers.

FIT uses the same physical ordering on all 70,902 owner inventories, held out by family in [rel-oof](2026-12-12_discovery_rel-oof.md), with the [rel-bank](2026-12-12_discovery_rel-bank.md) catalogue. Expect 360,990,403 comparisons, 8,848,807 nonpadding slots, .92 hit rate at 128 and .55 RR@25, potentially lower with less positive training data. No injected target. Truth outside the top 128 gets the same target as no catalogue match. Keep FIT and receiver independent and bind each score to the actual parent. These are supplied-formula development measurements.

CPU fixtures, receiver issue, separate verification and FIT postprocessing each via cpujob 2 CPUs, 4 GiB cap. Forecast 3–8 CPU-s (.0023 CPU-h) per small job versus 1.6s to import, .9–1.5 GiB peak RSS vs .5 GiB minimum. Checking the five-row receiver tape requires one hash pass over 1.76 GB. FIT selection scans 1.44 GB scores once, forecast 7–15 CPU-s (.0042 CPU-h) and up to 2.8 GiB peak RSS, versus 3s to import, authenticate and select. GPU budget to follow after binding the exact bank and fold layout.

### 2026-12-12 · Receiver handoff and FIT budget

38494 passed ten ordering, tie, physical-slot and integrity fixtures in 1.96s at .44 GB sampled anonymous. 38495 issued [receiver](../../data/tmp/discovery_rel_issue_20261212/receiver/menu.json) `5d586a96fde657cbea08a0fb613434995d2c82ae497c3e7f7f623236e127e19d`, 18,544,759 bytes, 2.269 process CPU-s and 1.126 GiB peak RSS. 38502 authenticated 2,249,921 positions, exact parity of every top-25 identity and per-owner tie-aware credit against 38420. Hit 16,850/18,038 (.934139), 446 absent and 742 additional pruned. Structure first .456204, paid .868001, RR .576972, 10,668 families. 2.024 CPU-s, .866 GiB RSS and .426 GiB sampled anonymous. [Judge](../../scripts/discovery/rel_issue_grade.py) hash of bound release and labels `49c2ceba07c742a1b123072f81f87662371c3e5a638d493b156891b972ba9ee4`.

FIT profile and complete sweep use mlq priority 2 and gpuscope, 2 CPUs, 5 GiB host, 14 GiB device. Use the exact FP32 evaluation arithmetic of [38360](2026-12-12_discovery_adaptive-issue.md) for the pinned search policy. No training or mixed model. For each measured owner, encode only with the checkpoint that excluded its family. Group the routed queries by physical formula. For each tile stream only one copy of the fixed features. Learnable projections used by both routes must run twice. Single-route compositions require one projection. Selectively crop the per-route matrix and count redundant projections. Measure three disjoint 262,144-row windows plus authentication and complete query encoding, checking optimized vs native parity on both routes. Forecast 6–15 GPU-s, .0045 CPU-h, 2.4 GiB peak host RSS, 1.45 GiB sampled anonymous and 8–10 GiB device reserved. Profile limit 34s. Floor 4 GPU-s and 1.2 GiB host RSS for interpreter, authenticity checks and loads. Full sweep forecast 30–58 GPU-s, .016 CPU-h, 2.9 GiB RSS and 1.7 GiB sampled anonymous. Lower bound from one 36.68 GB physical read, .8 GB weights, 2.90 GB encoded queries, 1.44 GB device scores, ~867 TFLOP for one candidate projection over the bank before repeats on both routes. Preserve a signed tape in query order and authenticate again under cpujob before top-128 publication. Revisit forecasts after profile.

### 2026-12-12 · Remove route duplication before issuing

38526 passed 21 fixtures. First profile 38529 passed parity on all six routed checks. Timings .502/.508/.457s, including .223/.287/.278s of reads. Peak host RSS 2.035 GiB, anonymous 1.413 GiB, 4.884 process CPU-s and 8.223 GiB reserved. Projected row count 1,470,272 for 786,432 candidates. The full bank needs 52,155,788 projections, ~1.64 per row. The initial optimization cropped route-specific leading and trailing gaps but retained unrelated compositions inside. Reorder the packed rows inside each tile by which routes need them. Route zero reads the first and common portion, route one the common and last, with normalized bits shared exactly once. Require exactly 52,155,788 projections overall and exact native-vs-shared parity. Use the faster direct descriptor transfer from [38531](2026-12-12_discovery_rel-bank.md). Profile again with the original profile lease and same disjoint windows, forecast .32–.47s per window, 5–9 GPU-s total, .0025 CPU-h and 2.1 GiB RSS vs .8s transfer and direct model arithmetic plus 4s setup. No profile outputs used as grades.

### 2026-12-12 · Full OOF lease

38535 passed 21 fixtures. 38537 parity passed again on all six probes. Combined profile sweep 1.091s vs 1.467s, reads .165s vs .788s, projections 1,349,979 vs 1,470,272. This combines two changes and does not isolate their effects on elapsed time. Process 5.364 CPU-s and 1.960 GiB peak RSS, 1.309 GiB sampled anonymous and 8.223 GiB reserved. Full sweep predicted 42–46 GPU-s plus 8s setup and signing, .015 CPU-h, 2.32 GiB peak RSS and 1.75 GiB anonymous. Retain 5 GiB host, 14 GiB device, 2 CPUs, 73s under mlq and gpuscope including observed window variation.

### 2026-12-12 · Issued FIT and post-issue diagnostic plan

38539 produced [OOF scores](../../data/tmp/discovery_rel_issue_20261212/oof/scores.json) `865f2167eeb99408771794a72cd053d4da920dbf572282e3bded97c15642fb72` over [38515](2026-12-12_discovery_rel-oof.md) `b79804b49111dd485c4960a86c0fdc8a4e547fa35b2930ac7b3ccc2097e1f94f`. All 360,990,403 prices finite in query-major native order. Consumed 31,835,794 representatives in 4,029 tiles, exactly 52,155,788 route projections, 729,934,729 dense rectangle scores. Sweep 38.308s with 7.135s reads. Peak allocated/reserved 7.178/8.225 GiB. Process 41.807 CPU-s, 1.962 GiB peak RSS, 1.202 GiB sampled anonymous. 38546 verified the tape and issued [FIT menus](../../data/tmp/discovery_rel_issue_20261212/fit/menu.json) `4f791b4d0736f41aef76c3568963e30b9599ddeebdb3bf48a8e6790b5941a1d9`. 2.952 CPU-s, 2.237 GiB peak RSS including mapped scores and .452 GiB sampled anonymous. Stored 1,443,964,793 bytes OOF full scores and receipt, 72,888,943 bytes FIT and 18,544,759 bytes receiver, 1,535,398,495 bytes combined.

38548 independently attached [69,112 FIT witnesses](2026-12-12_discovery_rel-bank.md) with labels `5c0280ab06749caea07d14a98b52cc71d09e6eea6e88cbe2f4b8b278f84c9873`. All 70,902 owners in 42,677 families retained. Of 8,848,807 candidates, 64,325 answer hits (.907238), 1,790 genuinely absent and 4,787 outside the 128. First .347134, paid .806367, RR .471986 (forecast .55). Process 1.697 CPU-s, 1.036 GiB peak RSS and .552 GiB sampled anonymous. The cross-population gap to the larger fit exceeds prediction. The comparison changes training data *and* evaluation owners.

Search for alias catalogue and large menu found no prior validation on these winners. [The store entry](../data.md#datae2s-e2s-stores-casmie2s-package) documents four exception pairs. Audit stored identity invariants on every selected position, exact raw score agreement, cutoff containment independent of the selection routine, and measure the gap by formula mass, heavy atoms, width and observed score margin. Check whether different owner mixture alone accounts for much of the RR gap using joint mass/width standardization on common cells. Fit one conditional inverse-temperature scalar diagnostically inside each role for likelihood given a hit. This cannot reorder any pair, cannot account for missing targets and must not enter training or scoring. Expect fewer than 20% of the RR gap explained by mix, lower mass and dense inventories contributing more to absolute pruning, larger margins on receiver. Expect no physical ID mismatch or two retained members of an exception pair. Use 2 CPUs, 5 GiB cap, 37s. Forecast 7–17 CPU-s (.0048 CPU-h), 3.0 GiB RSS versus 3s/1.1 GiB for projection signing, imports and menu reads. CPU only. No new artifacts.

### 2026-12-12 · Audit output correction

38563 passed 25 fixtures. 38564 reached report serialization after all menu/price checks but the standard JSON encoder rejected the NumPy float32 leader and top-two gap means. Compute the two means in float64 and rerun with identical data and budget. First invocation used 8s and .76 GB peak anonymous.

### 2026-12-12 · What changes between search for FIT and search for the receiver?

[38566](../../scripts/discovery/rel_issue_audit.py) independently counted the rank at each retained boundary, compared all 11,098,728 selected FP32 prices against their signed full tapes and confirmed each selected `ident` equals the physical ID. None of the four exceptional pairs shared a selected menu. [38562](2026-12-12_discovery_rel-bank.md) also checked all 23,167 same-skeleton placements by certificate and key. No duplicate keys. Audit took 7.506 CPU-s, 2.883 GiB peak RSS and .805 GiB sampled anonymous.

| Supplied-formula slice | FIT owners | FIT RR@25 | Receiver owners | Receiver RR@25 | Receiver missing / pruned |
|---|---:|---:|---:|---:|---:|
| Below 350 Da | 50,524 | .46595 | 12,607 | .57332 | 297 / 506 |
| 350 to below 550 Da | 19,950 | .48900 | 5,340 | .58893 | 147 / 235 |
| At least 550 Da | 428 | .39086 | 91 | .38049 | 2 / 1 |
| More than 48 heavy atoms | 85 | .51745 | 13 | .49487 | 0 / 0 |
| Below 128 candidates | 3,239 | .57086 | 848 | .64124 | 23 / 0 |
| 128–2,047 candidates | 24,989 | .50378 | 6,583 | .59514 | 151 / 201 |
| 2,048–9,999 candidates | 30,700 | .45819 | 7,726 | .56729 | 200 / 373 |
| At least 10,000 candidates | 11,974 | .41426 | 2,881 | .54251 | 72 / 168 |

The 550 Da subset is small and weakly ranked even though 88 of 91 answers survive. It does not explain the overall cross-role difference. Weighting the 3 × 4 mass and inventory-size cells of FIT by receiver frequencies gives .47337, explaining .00139 of the .10499 gap. The populations have different owners, and the larger model has twice the positive training support, so no single cause follows from this observation. The gap between first and second scores averages 1.225 and 1.536 among queries with at least two choices. Even within the same gap interval correct-first probabilities shift. From 1 to below 2 the figures are .401 vs .481, from 2 to below 4 they are .674 vs .756. Selection may make similar score differences mean different things in the two populations.

Conditional on reaching the answer, the best scalar inverse temperature is .92465 for FIT and .97544 for receiver. Optimizing it on each population reduces its own log loss from 2.51352 to 2.50571 and 1.99344 to 1.99272 respectively. Neither scalar enters a model. This calibration difference alone cannot account for the change in ordering. A matched study could issue the same FIT queries from teacher complements holding out one of four inner folds, keep the entire retrieval family fixed, and test whether the reader learns to trust a stronger leader before extrapolating to the full fit.

Reproduction under the leases above. Invoke `python -m scripts.discovery.rel_issue` for the receiver, then `python -m scripts.discovery.rel_issue_oof profile --fit <OOF>` and replace `profile` with `issue` for full inference. Use the resulting score pin in `python -m scripts.discovery.rel_issue_oof select --fit <OOF> --tape <TAPE>` under cpujob. [The release pins](../../scripts/discovery/rel_issue_release.py) bind both roles. Only then run `python -m scripts.discovery.rel_issue_grade fit`, `python -m scripts.discovery.rel_issue_grade receiver` and `python -m scripts.discovery.rel_issue_audit` under cpujob. Existing release directories are immutable.
