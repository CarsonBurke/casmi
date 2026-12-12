---
date: 2026-12-12
line: discovery
arm: observed-scan-mean
status: completed
result: "40127–28 fixed 39963 raw complete minus scan mean +.00435 [−.00126,.00997] prospective and −.00178 [−.00978,.00621] historical. Historical foreground attribution +.02474 of +.02890 vs erasure."
topics: inverse, architecture, training-recipe, formula-adduct, dev-panels
code: scripts/discovery/scan_mean_issue.py, scripts/discovery/observed_scan_mean_grade.py, scripts/discovery/observed_scan_mean_weights.py
scratch: data/tmp/discovery_observed_event_20261212/scan_mean_issue/, data/tmp/discovery_scan_mean_20261212/
---

## 2026-12-12 · Where do the additional scan measurements matter?

Scan-marks, measurement and erasure searches found [40002 raw](2026-12-12_discovery_observed-scan-marks.md), [39983 supplied](2026-12-12_discovery_scan-marks-grade.md), [39976/79 orientation](2026-12-12_discovery_observed-cross-scale.md) and [acquisition statistics](2026-12-12_discovery_path-scan-context.md). Under the same weights, erasing the complete 39963 model's extra context costs raw .0201 prospective and .0289 historical on products. Reversing the peak correspondence within scan costs .00694 and −.00058. Most movement on supplied erasure is a change of scale. Does a common offset account for this? Do specific assignments or the foreground reliability of individual measurements matter?

Freeze 39963 8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882. Transform the learned projection after its final linear layer. This keeps all original measurements, the graph and peak geometry and observed exposure features. Obtain full factorial controls over reliability preactivation and assignment preactivations, each aligned, mean over retained anchors of the corresponding scan, or absent. Also replace both projections by their mean over retained anchors of this owner, or reverse the alignment within scan. Empty and padded slots cannot contribute to any mean. Keep the 39862 cross and 39322 repeat controls. Share rates across all reliability variants for a fixed assignment. This measures sensitivity under the same trained projections. It does not establish retraining equivalence.

Issue on full and products raw history 845 and prospective 1,438. Verify all five earlier raw control arrays bitwise before opening, including complete, erased and reverse vs 40002. Grade every raw query including all misses, primary complete minus mean_scan, both raw policies simultaneously with the other registered RR@25 contrasts and 8,192 paired family draws. Report conditional structure and formula NLL, symmetric rival changes and two-order average attribution of the improvement to each projection. Keep supplied 18,038 and historical 845 on original signed positions for independent grading. Repeat all controls. 39983 used nondeterministic kernels, measure supplied numerical drift. Force deterministic algorithms on both new issuances. Only exposed panels.

Predict products mean_scan .724 prospective, .506 historical vs .72677/.50605 complete. Replacing both with their owner mean costs at most .003 additional per panel. Removing all assignment shifts costs below .006. Removing reliability costs .012–.025. Expect retained historical NLL within .05 of complete under mean_scan and at least .30 worse under assignment-only. Probe signed learned weights separately on the original nominal anchors. Predict over half the reliability embedding's squared norm lies in the owner mean and its principal effect is reducing foreground reliability on dense scans. Use secant slopes for an additive, fixed-gate attribution to input columns. Feature correlation prevents causal conclusions.

CPU fixtures 2 CPUs 3 GiB 35s .002 CPU-h .65 GiB anonymous vs import .48 and 40021 6.86s. GPU priority 2 4 CPUs under gpuscope. Raw cap 34s 4 GiB host 3 GiB device. Expect 14–21 GPU-s .006 CPU-h, 3.3 GiB RSS 2.3 anonymous 2.1 reserved vs 40002 11s worker, 3.26 RSS 2.20 anonymous and 1.76 reserved. Seven rate evaluations instead of nine plus six additional marginalizations. Supplied cap 31s 4 GiB host 7 GiB device. Expect 10–18 GPU-s .005 CPU-h, 2.8 GiB RSS 2.1 anonymous 6.5 reserved vs 39983 7.39s after imports, 2.60 RSS 1.89 anonymous and 6.27 reserved. Extra outputs 26 vs 16 columns, deterministic scatter. Separate raw grades 2 CPUs 5 GiB 50s .006 CPU-h each, 3.2 RSS and 1.6 anonymous vs 40023/24 13.6–14.9 CPU-s 2.94 RSS 1.37 anonymous. Weight audit CPU 2 CPUs 4 GiB 49s .005 CPU-h 2.5 RSS 1.35 anonymous vs .48 imports plus .6 arrays and transient blocks. Use existing signed evidence and analytical secants instead of repeated fits, gradients or new receiver-wide reads.

### 2026-12-12 · Issued conditional read

40102 three fixtures checked discontiguous groups, padding, exact repeated interventions and branch identity. 6s .55 GiB anonymous. 40108 raw receipt 62e876611be65cece970445cae659f7e1d17d3645922d290acf236f3102fa6d6, 17.13 CPU-s 3.25 GiB RSS 2.32 anonymous 1.80 reserved GPU. Across differently packed common structures, largest difference 9.54e−6. Register all 17 non-joint [pairs](../../scripts/discovery/scan_mean_issue.py) on each raw policy, two across-policy contrasts, plus separate simultaneous intervals over 51 retained NLL differences per policy and role. Compute two-order attribution among erased to mean_scan, mean_scan to complete, and erased to complete transitions. For each order take half of each marginal contribution to rank and decomposed NLL. Include separate family intervals on the resulting 6 components. Compare physical evidence against all and strongest symmetric rivals on products, stratified by acquisition count.

40111 supplied historical 7b1494814c426451d721bf690ffc647579884455f3f3559a5d3af28a60fda867 and receiver f15576c841aea9ba680e6e6e552ae4d9785f3937bd46437096fc110ac5ef2418. 23.96 CPU-s 3.03 GiB RSS 2.18 anonymous 6.60 reserved. Deterministic receiver kernels took 14.34s vs 3.55s in 39983 under different contention and output width. Avoid this cost for training, keep reproducible evaluation for controls. Receiver and historical roles retain 245,694,466 bytes.

### 2026-12-12 · Foreground and alignment

40121 six additional fixtures verified the two-order attribution and fail-closed exposure on any one of the five changed controls, 8s .55 GiB anonymous. [40127 history](../../data/tmp/discovery_observed_event_20261212/scan_mean_issue/history_grade.json) ef7881fc and [40128 prospective](../../data/tmp/discovery_observed_event_20261212/scan_mean_issue/prospective_grade.json) 529ad91b checked all five repeated raw controls on four supports bitwise. 17.64 and 15.86 CPU-s, 2.98 and 2.96 GiB RSS, 1.30 and 1.38 anonymous. Raw decisions and grades 32,717,228 bytes.

|RR@25|Complete|Scan mean|Owner mean|Quality only|Assignment only|Erased|
|---|---:|---:|---:|---:|---:|---:|
|Prospective full|.721114|.716650|.716529|.720295|.712137|.703221|
|Prospective products|.726766|.722411|.721899|.724913|.716169|.706630|
|Historical full|.504858|.507801|.507894|.510934|.488556|.475940|
|Historical products|.506048|.507830|.507662|.508542|.487964|.477147|

Products complete minus scan mean +.004354 [−.001263,.009972] prospective and −.001782 [−.009778,.006213] historical. Strongest symmetric isomer rival chemical evidence changes in 27 favorable and 24 unfavorable directions among 1,227 prospective and 8/7 among 511 historical. Retained structure NLL −.01974/+.00796, formula +.00068/+.00088. Owner mean alone vs erasure +.01527 [.00391,.02663] and +.03051 [.00713,.05390], historical formula NLL −.35568, structure −.76165. The effects mostly survive hiding the correspondence with individual products. In historical, aligning projections within scan as trained yields a small adverse point estimate on both rank and retained likelihood. In prospective, alignment of quality carries a positive effect even after accounting for assignments.

|Products rank attribution averaged over both orders|Prospective, simultaneous 95%|Historical, simultaneous 95%|
|---|---:|---:|
|Erased to scan mean, quality|+.01055 [.00310,.01799]|+.02541 [.00888,.04195]|
|Erased to scan mean, assignments|+.00523 [−.00016,.01063]|+.00527 [−.00229,.01283]|
|Scan mean to complete, quality|+.00515 [.00111,.00919]|−.00203 [−.00879,.00474]|
|Scan mean to complete, assignments|−.00079 [−.00326,.00167]|+.00024 [−.00382,.00431]|
|Erased to complete, quality|+.01444 [.00674,.02213]|+.02474 [.00955,.03993]|
|Erased to complete, assignments|+.00570 [.00033,.01106]|+.00416 [−.00378,.01210]|

Historical total NLL attribution quality −1.0433 [−1.4528,−.6338], assignment −.0545 [−.1667,.0576]. Prospective −.2483 [−.3502,−.1463] and −.0491 [−.0947,−.0034]. Per-stage attributions sum to the joint contrast in that stage. The split between branches can depend on the order in which the intermediate scan mean is visited. Erasure may move inputs off the training distribution. These effects do not imply a retrained model without quality would lose this much.

### 2026-12-12 · Signed projection inspection protocol

Use the original nominal precursor-channel rows to inspect the checkpoint without opening labels, reconstructing physical events or learning coefficients. Check all 48 input terms sum to the reliability change versus erasure per active anchor. Report per-column and per-block signed mean and RMS and changes for a scan containing more than 96 mass peaks vs a shorter scan. Signed hidden projection energies split into owner means, deviations between scans and residual differences among peaks of each scan. For a projected vector z = sum_j z_j, attribute each field's share as dot(z, z_j)/sum(dot(z,z)), pooled over anchors, allowing negative shares when field effects oppose. Recompute with within-scan differences. The effect on foreground weight uses exact secants through both subsequent nonlinearities conditional on the trained initial gate. CPU FP32 diagnostic with FP64 secants. Only the two neighboring-peak adduct comparisons can change with a virtual carrier and the hidden 80-vectors are invariant. Do not read nominal reliability as an issued price. No added outcomes. CPU budget as above plus weight fixtures at 2 CPUs 3 GiB .002 CPU-h 35s vs 40121 8s .55 anonymous.

### 2026-12-12 · The strength and sign of the acquired signal

40165 secant and orthogonality fixtures passed in 7s .54 GiB anonymous. [40167 weight analysis without labels](../../data/tmp/discovery_observed_event_20261212/scan_mean_issue/weights.json) SHA 41e8b8ac15fb7d7cb56fba15d066824544d606ada0a0a979eaafcb8ffc5c9c14, 5.28 CPU-s 1.11 GiB RSS .575 anonymous. The compact reference saved memory by using 32-owner blocks. Raw archive total 32,820,694 bytes.

|Share of squared projection, owner / between scans / within scan|Historical|Prospective|
|---|---:|---:|
|Quality|.9328 / .0371 / .0301|.8556 / .0742 / .0702|
|Primary assignment|.8974 / .0536 / .0490|.7858 / .1052 / .1090|
|Secondary assignment|.9271 / .0330 / .0399|.8329 / .0698 / .0972|

Averaged across 68,673 historical and 121,718 prospective anchors, erased→complete nominal foreground weights 1.211→.594 and 1.081→.712. For anchors with precursor ≥550 Da, 1.352→.552 and 1.300→.687. Reliability shifts attributed to scan peak count −.624/−.502, total peak count −.296/−.264, omitted-pair count +.157/+.242, omitted peaks +.137/+.137. The eight density fields jointly contribute −.730/−.559, the ten direct support fields +.034/+.071. Signed effects cancel and the sum reproduces the reliability shift with maximum absolute discrepancy 3.74e−7. Magnitudes reflect the common activation gate and correlated input features. Even a field held constant across a scan can modulate the response to its peaks via this gate. The prediction about greater reduction on denser scans was mixed. At >96 vs ≤96 peaks the shifts were −.603 vs −.644 historical, −.378 vs −.355 prospective, based on rounded BF16 log counts.

[40119/20 and 40148/49](2026-12-12_discovery_scan-mean-grade.md) on supplied menus found zero changed first choices, top-25 membership or answer ranks in repeated controls vs 39983 despite numerical drift. Receiver alignment improved .00428 [+.00247,+.00609] and included assignment-specific evidence. The historical pattern transfers more weakly. Both projection layers lack an explicit bias. The owner mean's large contribution can include a shared intercept. [Follow-up](2026-12-12_discovery_observed-scan-constant.md) will separate a population constant from actual acquisition information.
