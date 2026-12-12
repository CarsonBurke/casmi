---
date: 2026-12-11
line: discovery
arm: isorefine-cohort
status: completed
result: "Fixed logits give identical acquisition-v1 draws and scores under permutation, padding and changed neighbors. 84 CPU tests passed for masked replay including legacy control parity and rejection of mismatched decoder inputs. GPU score unmeasured."
topics: eval-protocol, generation, kaggle-serving, dev-panels
code: src/casmi/c3gen/isorefine_serve.py, src/casmi/denovo/fast_decode.py, tests/test_isorefine_cohort.py
---

## 2026-12-11: isorefine-cohort (discovery)

Search `cohort IsoRefine`, `IsoRefine seed batch`, `acquisition-v1` and
[upstream negative control](2026-12-11_discovery_upstream-loss.md).
No existing acquisition-keyed IsoRefine replay found. Predict that fixed
conditional probabilities produce identical draws under permutation, changes
in neighboring observations, acquisition IDs, query chunking and padding
once both sampling and termination belong to each physical acquisition.
Default remains the shipped shared RNG. This is a decoder-policy fixture
study without GPU inference. CPU Tensors only, 0 GPU-s, under 0.01 CPU-h,
one import and small fixture suite, expect 0.6–1.5 GiB anonymous and a 3 GiB cap.

### 2026-12-11 · Read

The upstream [negative control](../../data/tmp/discovery_upstream_loss_20261211/repeats.json)
shows identical pre-IsoRefine stored key sets on 58 duplicate NP records.
IsoRefine differs on 57. The historical decoder sorts by molecular size
and draws from one stream per temperature, with shared exit decisions.

`IsoRefineServeRunner.decode_bags(..., sampling_policy="acquisition-v1")`
keys random tables by the observed packed scans and temperature index.
The table supplies one inverse-CDF draw per round, sequence, and token.
The graph reads the fixed buffer at the current device cursor. The
unfinished trajectories of a stopped query are marked invalid at its
own completion quota or length budget. The other queries continue.
Policy changes replace the captured workspace. Legacy callers still
consume the same multinomial stream.

36463 passed 43 CPU fixtures. 36465 passed 59 including a size-sort and
partial-chunk interface check and staged-package tests. Peak anonymous
0.63 and 1.20 GiB. The final run's stage tests account for 25.25 measured
test CPU-s and four memory notices (439–871 MiB). The seven cohort tests
used 0.18 test CPU-s and peaked at 6 MiB. Ruff clean on touched files.
Only the low-level decoder exposes the opt-in. A deployment change would
need a signed selection propagated through training, panel and sharded
serving. GPU graph execution, numerical differences in learned logits
and changes to rank or runtime remain unmeasured.

### 2026-12-11 · Matched replay adapter, prediction

Register paired masked development only. Explicit `batch-v1` should
reproduce the unflagged caller's exact model inputs while adding the
pre-decoder proof. Changing the acquisition policy should preserve the
pre-IsoRefine candidates and decoder inputs for the same weights and data.
Reject altered context even if the reported query count stays constant.
Predict 0.01 CPU-h or less for tiny argument, pipeline and judge fixtures,
0 GPU-s. One small runtime and model fixture, expect 0.6–1.5 GiB anonymous
with a 3 GiB cap. This does not authorize reading any confirmation panel.

### 2026-12-11 · Matched replay adapter, read

Adapter `3c514829a` preserves unflagged invocation and receipt shape.
Use `scripts.v33.masked_replay issue` with the same weights and settings,
explicit `--isorefine-sampling batch-v1` for control and
`--isorefine-sampling acquisition-v1` for trial. Grade both releases
with `compare --isorefine-treatment`. The report binds the observed
decoder count and ordered pre-IsoRefine drawings, routes, keys, query
chunks, formulas and seed structures. Receipts pin raw inputs and
hashes of the decoder offers. The pair requires positive decoder counts
and identical pre-decoder input digests. The adapter rejects exports,
ordinary unmasked serving and concurrent interventions.

36504 passed 76 fixtures, including serializing and grading real tiny
releases. The stubbed decoder verified identical control, default and
treatment CSV and input hashes when its outputs agree. 36513 passed
eight additional isolated package, release and Rule 4 tests. Peak
anonymous memory was 0.62 and 1.09 GiB. New fixture cost was 1.55 test
CPU-s and 74 MiB peak. The existing isolated-package fixture reported
1,031 MiB against its 300 MiB notice threshold. No GPU, operational
masked run, confirmation set or leaderboard read.
