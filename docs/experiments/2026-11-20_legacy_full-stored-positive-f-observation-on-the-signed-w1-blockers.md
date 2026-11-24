---
date: 2026-11-20
line: legacy
arm: full-stored-positive-f-observation-on-the-signed-w1-blockers
status: legacy
result: f0 over all stored positive peaks vs top-128 cap on 24,591 blocker views: on 6,246 long views matched observation delta p01/p50/p99 -2.229/-.579/+.036 nat; direct wide vs native cap p99 .006833; 1,506 views at 512-peak boundary; no RR
topics: forward-model, spectrum-density
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20035 at b2b89c7b
---
### Full stored-positive F observation on the signed W1 blockers

Read the signed 24,591 (issued SID, corpus array row) requests for
10,749 same-formula edges. Reuse 6,450 capped step-4737 values and
read all 18,141 missing capped values plus up to 256 controls across
atom bucket and scan length. All 11,461 graph records are already in
MolStore. The 6,246 views over 128 peaks get paired evaluations of
top-128 versus all positive stored peaks in the same 512-peak wire.
The paired width keeps graph and item axes fixed and prices the
observation change without assuming bit parity across eager and
compiled entry points. Preserve both the serving capped estimate and
the matched wide capped score. Use the frozen feature generator,
matching tolerances, fragment caps and square-root weights, with
normalization and peak features formed on the respective admitted
set. Label >128 outside the serving peak envelope and a stored count
of 512 at the corpus censoring boundary. Scores describe stored peaks.

CPU preparation prediction .002–.006 CPU-h vs .001 minimum, 0 GPU-s
and 1.1 GiB scoped anon vs .25 minimum. Use the existing fragment store
and project only 1,901 native scans and their exact sealed spellings.
The GPU reservation prediction will use the four-bucket count from
that projection. Output stays in an experiment-specific ledger.

GPU prediction before submission. The 18,141 missing native scores and 187 stratified
archive controls need at least 36/32/21/1 batches by 24/40/64/96-atom bucket. Each
paired 6,246-view arm needs at least 17/12/4/1. Applying measured native batch
times of 10.62/16.3/20.5/17.6 ms yields 2.30 GPU-s before edge constraints,
wider observation work and graph capture. Predict 4–9 s of device work, 18–50 s
of wall, .010–.025 CPU-h, 3 GiB scoped anon and 2.5 GiB device relative to
about .25 GiB host and 1.1 GiB device for the loaded model, scan operands and
one active batch. The 75 s limit allows cold archive and loader startup variance.

Job 22216 took 13.63 s scoped wall (6.93 s native, 2.73/1.91 s for
the paired capped/positive passes), 26.85 CPU-s, 2.72 GiB scoped
anon and 2.97 GiB peak device allocation. The raw cap failed the
archive gate on 2/187 views, p50 .000470, p99 .006173, max .018681 nat.
The two paired passes reused the same wide shapes and batch counts.
Reread only the native arm with the registered fixed lookup and original
acquisition cache. Its 90-batch lower bound is 1.35 GPU-s from the
native shape census. Predict 1.5–2.5 GPU-s, 6–13 s wall, .006 CPU-h,
2.7 GiB scoped anon and 2.3 GiB device against minima of .25 GiB
host and 1.1 GiB device. Keep a 35 s lease for startup variance.

Job 22218 reused the published condition and noise vectors for all
1,832 acquisitions in the native subset and restored all four fixed
lookup archives. Capped parity passed on 187 historical controls
(p50 .000250, p99 .004952, max .005388 nat). The read took 9.23 s
scoped wall, including 7.00 s in the reader and 1.32 s of measured
steady device intervals. Scope CPU was 15.91 s, with 2.72 GiB anon
and 1.32 GiB allocated on device. Measured steady intervals for each
wide arm were 1.06 s over sampled batches, excluding warmup and graph
capture. In bucket 24/40/64, the positive arm took 28.68/49.80/61.13 ms
per steady batch. The 96-atom bucket had one batch.

Published 24,591 finite pairs. The 6,450 signed capped scores were
copied exactly. For each view, the serving baseline is
`native_capped128_ll` and the paired intervention on that baseline is
`native_plus_delta_ll`. The delta uses the common wide wire for views
over 128 and is exactly zero otherwise. The direct wide capped value
differs from the native cap by p50 .001010, p99 .006833 and max .016652
nat across the 6,246 long views. Their matched observation delta has
p01/p50/p99 of −2.229/−.579/+.036 nat. There are 1,506 views at the
512-peak storage boundary. Interpret this as a change in the admitted
stored observations for frozen F. Physics owns the blocker and
censoring aggregation. CPU preparation took 1.91 s wall and 2.20 CPU-s,
with .487 GiB scoped anon.

[Signed request](data/tmp/physics_20261119/no_caps_scope/blocker_views.parquet) ·
[Driver](data/tmp/f0_nocap_20261120/read.py) ·
[Preparation](data/tmp/f0_nocap_20261120/prepare.json) ·
[Raw pilot and paired timing](data/tmp/f0_nocap_20261120/read.json) ·
[Fixed lookup receipt](data/tmp/f0_nocap_20261120/lookup.json) ·
[Published ledger](data/tmp/f0_nocap_20261120/scores.parquet) ·
[Publish and bridge receipt](data/tmp/f0_nocap_20261120/publish.json)

