---
date: 2026-12-11
line: kaggle
arm: v13-ko-refit
status: completed
result: "Job 37902 matched 9/9 D1 checks to five places, W1 0.74090, H1 0.55781, NP500 0.83625. Arm1 bundle c3a46ab5. Historical replay only."
topics: eval-protocol, release, kaggle-serving
code: scripts/kaggle/refit_v13_ko.py, tests/test_refit_v13_ko.py
scratch: data/tmp/v13_ko_refit_20261211/
---

## 2026-12-11 Reconstruct archived ko_fwd5

The [D1 audit](2026-12-05_audit_stack-knockout-s2-dissection.md) has aggregate scores without
the fitted weights. Reproduce its one frozen arm from the historical W1, H1 and NP500 tables
using the [v13 contract](2026-12-04_v13_v8contract-cleanlib.md). Remove Forward-v5 columns
before fitting and scoring. Keep family folds, physics, tuning constants, slot fill and Arm2
fixed. Fit Arm1 on W1 training families only. Average five fits for H1, NP500 and export.
The existing grader judges issued lists. This reconstruction tests numerical fidelity
of the recorded choice and supplies no new transfer evidence. No individual predictions leave
the job. No other panels, leaderboard access or GPU work.

I predict exact agreement at the published five places on W1 .74090 (and C1, C2, C3, C3_np,
envnp, envnp_db), H1 .55781 and NP500 .83625. Refuse publication on any discrepancy or
failed bundle round trip. D1 source SHA-256 3b38bcf47b16eb54654e218b8417c12f1e5c1d59e6ca3f3c525d4248c08da5cf,
score archive SHA-256 24b8549318180367a573712c0b232f168c84c4dd7cdfd9bf40e5209b6fb9c5dd.
The stage must independently omit Forward-v5, as the existing physics family automatically
includes all available engines.

One 4-CPU cpujob, 10 GiB cap and 230s limit, expected 65–195 CPU-s (up to .054 CPU-h),
peak 5–7.5 GiB RSS. Job 33060 used 2142 CPU-s and 5.84 GiB anonymous for 18 arms,
including 56s wall for this arm. Approximate floor 42 CPU-s and 2.2 GiB for five required
training folds, one held replay per query and a working copy of one panel. Stream panels
and avoid all other arms, diagnostics and bootstrap work. Reserve a retry for a technical
failure. Synthetic guard tests via cpujob with 1 CPU, 2 GiB, 34s, expected 1–5 CPU-s and
0.65 GiB, floor 0.4 CPU-s and 0.16 GiB for imports and tiny fixtures.

## 2026-12-11 Result

Job 37902 reproduced the 9 specified D1 numbers. W1 training families excluded all owners
in each held fold, of sizes 510, 503, 524, 634 and 565. Only Arm1 numerical parameters and
the selected arm identifier differ from the deployed v13 JSON. Arm1 w_phys changed from
0.5176234408 to 0.5074171456. The frozen physics model and Arm2 agree exactly with v13.
H1 and NP500 used the mean of the fold models after serialization and reloading.

| Historical panel | Owners | Slots | Issued MRR@25 | D1 published |
| --- | ---: | ---: | ---: | ---: |
| W1 OOF | 2736 | 1431125 | 0.7409035200022752 | 0.74090 |
| H1 | 154 | 76681 | 0.5578124431117832 | 0.55781 |
| NP500 | 500 | 253845 | 0.836247741728964 | 0.83625 |

W1 slices were envnp .88332, envnp_db .95752, C1 .83610, C2 .85536, C3 .58386 and
C3_np .76630. The D1 archive lacks individual predictions or fitted coefficients to prove
a bitwise match. W1 is OOF for this Arm1 refit only. The historical arms and comparisons
were already observed. No independent generalization claim follows from this replay.

The output under `data/tmp/v13_ko_refit_20261211/` is `model_bundle.json` (3,215 bytes,
SHA-256 c3a46ab50b684e1742336808e97c921bb89f20865c167fb17556fe773d99a142)
and `receipt.json` (1,787 bytes, SHA-256 9f476ff703c26bf2a4f9a2511854826ca62528e5b3e0a3aeab8c7f68ed75ca9a).
The live stage must suppress Forward-v5 inputs before the Forward family is computed.
Where both remaining engines are present, their weights are 0.325/0.675 for Forward-v6b
and 0.35/0.675 for Forward-v4.5. A lone observed engine receives the full weight.

Job 37902 ran 55s, with 115.67 process CPU-s (.0321 CPU-h), 111.60 scope CPU-s
inside the replay, 5.01 GiB RSS peak and 4.50 GiB job anonymous peak. Filtered train and
held frames plus working arrays coexist with 1.43M W1 slots. Job 37913 passed four CPU
fixtures in 5.70s, 0.54 GiB resident. The knockout arithmetic with partial coverage,
grouped fold crosswalk, serialization policy and mutated archive comparisons all passed.
Ruff passed on the two new Python files.

```sh
scripts/host/cpujob --mem 10G --threads 4 --name v13-ko-refit --time-limit 230s -- env CUDA_VISIBLE_DEVICES= POLARS_MAX_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.kaggle.refit_v13_ko
scripts/host/cpujob --mem 2G --threads 1 --name v13-ko-tests --time-limit 34s -- env CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests/test_refit_v13_ko.py
```
