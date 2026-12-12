---
date: 2026-12-11
line: kaggle
arm: v13-no-fwd5
status: completed
result: "Kaggle 59734098 COMPLETE, public .526 vs .529 for v13, revised forecast .5295. Historical and archived gains did not transfer."
topics: kaggle-serving, release, forward-model
code: scripts/kaggle/v13_no_fwd5.py
scratch: data/tmp/kaggle_v13_no_fwd5_20261211/
---

## 2026-12-11 · Submit the two-Forward v13 reader

The user requested an actual new competition entry. The [historical audit](2026-12-05_audit_stack-knockout-s2-dissection.md) selected ko_fwd5 over the [submitted v13](2026-12-04_v13_v8contract-cleanlib.md). It kept the same reader ensemble, original between-channel decision and all generation. Dropping v5 and refitting the within-formula coefficients yielded +.00165 on the old aggregate, +.00014 on W1, +.00014 H1 and +.00257 on NP500. Those are exposed estimates. [The newer direct reader](2026-12-11_discovery_canonical-grade.md) has no complete serving evidence. Use the tested v13 comparison for the requested entry while continuing that research independently.

Forecast before action. Public .530 against .529 for submission 59392985, 40% strictly higher, 28% identical after rounding. The small effects and [transfer uncertainty](2026-12-11_board_forecast-challenge.md) make a drop plausible. Use only a private code kernel, current competition, original seven datasets and image. Refit and validate the archived Arm1 recipe. Keep both Forward-v6b and v4.5 required and round-trip the generated launcher, production source, bundle and flags. One new official submission on a successful commit and verified version. No change to final selection.

Cost. Check the public service through the official CLI and compare local manifests. Synthetic launch checks and real staged replay on saved engine outputs via cpujob, 2 CPUs 3G 52s, 0 local GPU-s, predicted 2–16 CPU-s, .8 GiB peak resident, minimum .6 CPU-s/.18 GiB library startup plus digest reads. The training refit has its own record. The remote commit preflight should take ~10–45 T4-s per device, floor ~9.45s from v13. Actual competition scoring depends on the private roster. Archived estimates imply Stage B removes 2.5 T4-pair minutes per 400 queries, retaining Stage A. Do not use a cached public prediction as a scoring output or reuse the prior entry.

## 2026-12-11 · Accepted by Kaggle

[Private code version 1](https://www.kaggle.com/code/marvintmb/casmi-v13-dual-forward/versions/1) → [submission history](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions) **59734098**, 2026-12-12 05:12:31 UTC, PENDING on the initial query. The competition will run the full model. Only the normal non-scoring preflight ran at commit. It wrote 400 placeholder rows for the platform, which were never uploaded as predictions. Submitted by kernel and version. No final selection changes.

The pulled .529 [parent](../../data/tmp/kaggle_v13_no_fwd5_20261211/original/casmi-arm-v13-v8contract.py) matched the local launcher af5a0c74. Seven mounts and the image match in metadata. [37902](2026-12-11_kaggle_v13-ko-refit.md) reproduced all nine historical metrics at five decimals with Arm1 c3a46ab5 and retained Arm2. The [builder](../../scripts/kaggle/v13_no_fwd5.py) generates the new script with that pinned fit. Local and [remote](../../data/tmp/kaggle_v13_no_fwd5_20261211/remote/casmi-v13-dual-forward.py) SHA-256 e0d149201f368f5b73c70a0c76b0da7ee1ed955626e3ea723f51a253fa5db61c. [Receipt](../../data/tmp/kaggle_v13_no_fwd5_20261211/output/commit_stub_receipt.json) 2194dad3, 3.471 seconds, two Tesla T4 devices, 20 flags, changed reader d89610cc, refit c3a46ab5. The unused v5 checkpoint still exists on the original mount. No v5 command, telemetry or merger input is permitted. Overlay metadata lacks a catalogue pin, so catalogue identity was not independently certified.

37910 passed three launcher fixtures. 37939 ran the real CPU merger in 8.255 CPU-s with 1.391 GiB anon, above the .8 prediction due to two independent reader imports. All 863 supplied keys had both Forward signals. All 4,166 H1 rows matched an independent implementation exactly. The historical eight-query outputs used width 96. The verified production arguments use 64. This is a merger test on prior outputs. It does not estimate the scored kernel runtime.

### 2026-12-11 · Forecast revision after 37975 and before public result

The [TreeCross audit](2026-12-11_discovery_v13-ko-rank.md) identified misnamed archived TTA columns in both historical comparisons. W1 fit and the production reader use the correct names. With both models re-evaluated on the corrected mapping NP500 changed from .833682 vs .836248 to .835131 vs .836334, reducing the contrast from +.002566 to +.001203. H1 stayed +.000144. The centered physics fix is in both releases. Eleven fixes to a separate generation path do not affect either. I shrink the original forecast increment by half to .5295, a subjective 35% higher, 33% equal and 32% lower than .529 after rounding. This documents the direction of the revision. Transfer uncertainty is substantially larger than the final decimal.

### 2026-12-11 · 38013 additional sensitivity

[38013](2026-12-11_discovery_v13-ko-rank.md) also made the archive normalization depend on the individual owner's engine coverage. NP500 parent/KO .834846/.835312, Δ+.000466. H1 gain +.000144. The fully covered eight-query live replay did not show this missing-engine artifact. I keep the provisional .5295 estimate. The sensitivity tests move in the same direction and share all cases.

### 2026-12-12 · Public result

The authenticated [Kaggle competition submissions](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions) CSV at 11:02 UTC returned 59734098 COMPLETE **.526 public** against .529 for 59392985. Forecast error −.0035 vs the pre-result revision. This single comparison does not identify the separate effects of the removed checkpoint and the new refit. Retain .529 as reference. No final selection changes.
