---
date: 2026-11-28
line: specworld
arm: analog-delta-fit
status: planned
result: "Fold-0 engineering: 8,192 captured updates at 2.242 ms/update and 31.13% warm GPU activity. Eight additional AdamW/EMA updates changed all 18 parameter and EMA tensors and stayed finite. Zero full V4 epochs; ranking unmeasured."
topics: analogs, library-matching, shortcut-leakage, metric-key, training-recipe, eval-protocol, speed
code: scripts/specworld/profile_analog_delta.py, src/casmi/specworld/analog_delta_training.py
scratch: data/tmp/specreader_analog_20261128
---

## 2026-11-28 · Compiled analog-delta fit

The [preflight](2026-11-28_specworld_analog-delta.md) found local
witnesses for 625 of 1,181 W1 truth bags. Its fixed signed shift
matched better than its mirror for both the truth and strong rivals.
Test whether learning when peaks survive, vanish and appear captures
the discriminatory part of that transfer. Predict a positive paired
difference to Forward-v4.0 on the exact 1,181 W1 bags and require
+.10 MRR@25 to change project direction. Report NP500 and H1 on
their identical comparison bags, followed by the official SwapGuard
(.090 permutation and .12 median Spearman caps). H2 stays sealed.

Mine hard catalog, Writer V5 and graph-edit negatives with the
current score, one row per exact key. Penalize concentrated ranks
on signed wrong-peak training views while retaining the same
candidate edits and independent matched null scans. Pack observed
minus mean independent null response once per fixed mass hypothesis.
Right and wrong spectra share the transport computation. The full
fit needs the signed shared three-source fold roster from ranker-union.
Stop at the independent-family NLL plateau and measure fit throughput
over a complete 240,400-owner pass with the full refresh path.

### 2026-11-28 · Fold-0 engineering profile

Use two independent 32-owner tiles from the first signed K40 part
with competitive exact-formula V7 and legacy candidates and reciprocal
signed wrong-peak slots. Use one physical condition per owner and
exclude the entire query fold from donors and nulls. Stage up to
16 exact keys, four acquired donors, 24 measured donor anchors and
12 candidate-only mass hypotheses. Zero learning rate and zero fit
epochs. The resulting profile measures the captured update path
only, with no rank-quality read or checkpoint.

CPU preparation should take 25–90 CPU-s. The floor is one shared
receipt pass, one packed fingerprint gather per distinct candidate,
a candidate-side K4 search per owner condition and one local edit
projection plus at most six mass reads per live mass hypothesis.
Predict 1.4–3 GiB anon. Use four granted slots, 5 GiB memory and a
240 s admitted cap. The warm 32-owner tile contains at most 49,152
donor anchors and 147,456 peak shift hypotheses. For 2,048 captured
updates, expect 6–22 warm device seconds at about 3–11 ms per update.
The forward MLP floor is about 1.6 GFLOP per full tile plus backward
and a roughly 3 MB host transfer. Use 4 GiB scope host, 5 GiB mlq host,
4 GiB device, four CPUs and a 180 s cap including compilation.

The first preparation rejected exact V4 embargo overlaps in the older
K40 archive. Filter against that signed veto before choosing profile
owners. The second preparation found 296 of 707 candidate fingerprints
absent in the shared SMILES CSR store. Read V7 rows directly from the
signed isomer fingerprints and resolve noncatalogue misses once in the
shared cache. Admit candidate fragments through the existing MolStore
and reopen the graph view after any append. Keep the same CPU cap. The
floor adds one cached graph/fragment record per missing exact drawing.

Job 29286 prepared two signed 32-owner tiles, 2.53 MB each, in
15.38 scoped CPU-s and 1.68 GB queue-measured peak anon. It logged
a warning when it added two nonfinite collision-energy endpoints.
Job 29287 completed the zero-LR forward, backward, AdamW and
current-model mining replay at .388 ms warm wall and CUDA span per
update. It reserved .264 GiB in Torch and used 1.88 GB host anon.
The two warm NVML samples averaged 27%, which is too little sampling
to characterize activity. No fit epoch or ranking read was performed.

Review identified two input checks to move into the packer. Verify the
official raw store and the library's identity prefix before sharing
collision-energy ordinals. Exclude the signed wrong scan's exact key
from the uniform wrong-view term, where that key actually belongs.
Exclude the copy groups of all donor and candidate owners from null
references and compute energy midpoints only from finite endpoints.

For replay with those fixes, stage two 128-owner tiles from the same
fold-0 part. The signed one-scan conditions and actual candidates remain
unchanged in definition. Forecast 20–60 CPU-s and 1.7–3 GiB anon under a
5 GiB cap with four slots. Profile 8,192 zero-LR updates. Each tile
moves about 10.13 MB, with a ~.4 ms PCIe floor at 25 GB/s. Expect
7–24 warm GPU-s with capture startup separated, 2–3 GiB host anon
and under 2 GiB device. Use 4 GiB scope host, 5 GiB mlq host,
2.5 GiB device, four slots and 180 s admitted wall.

Job 29301 rejected the acquisition receipt before projection. The
registered vocabulary retained its inode, size, and content mtime
with a changed ctime. The other mismatches were logical versus raw
device identities. Accept either audited device identity and require
the vocabulary digest plus its signed acquisition-metadata check.
The larger replay budget is unchanged.

Job 29310 built the two wider tiles in 30.83 scoped CPU-s with
1.77 GB scoped peak anon. The 256 signed fold-0 owners contributed
2,753 candidates, 3,752 acquired donor lanes, 55,592 measured donor
anchors and 43,816 candidate-only mass hypotheses. There were 237 owners
with usable analog geometry in this debug input.

Job 29313 replayed 8,192 zero-LR updates at 2.242 ms per update
(wall and CUDA event span). Warm process activity averaged 31.13%
over 63 samples, and job-wide activity averaged 19.77%. Torch
reserve was .381 GiB and scoped host anon was 1.89 GB. This warm
shape misses the 70% activity target. The fit timing gate concerns
the full three-source shelf with live ingress and mining. Both
replay windows had zero full V4 epochs.

On the same two tiles, eight positive-LR AdamW and EMA updates with
weight decay disabled changed all 18 parameter and EMA tensors.
All remained finite. The development route emitted no score,
checkpoint, calibration or model quality result. The full-fit
geometry adapter uses the shared signed roster validator and
requires all four folds with all three source receipts. That
release is pending. No H2 data was opened.

[Small-tile geometry](../../data/tmp/specreader_analog_20261128/fold0-debug/manifest.json) ·
[Small-tile replay](../../data/tmp/specreader_analog_20261128/fold0-debug-profile.json) ·
[Wide-tile geometry](../../data/tmp/specreader_analog_20261128/fold0-debug-wide/manifest.json) ·
[Wide-tile replay and finite-update check](../../data/tmp/specreader_analog_20261128/fold0-debug-wide-profile.json).

### Shared fold-0 edits adapter

Consume the producer's sealed `stages/edits/fold-0` partition as
development only. Keep the owner's first signed scan and matching
wrong view when present. Test offsets, exact-key identity, per-source
flags and native geometry on the first 64 owners in two allocated
32-owner tiles. No model update or ranking read. Forecast 12–45 CPU-s
with a single signed fold validation and cached geometry per admitted
pair, 1.4–2.4 GiB anon and no GPU. Request 4 GiB, two CPU slots and
120 s admitted wall.

Job 29342 validated and consumed the published edit partition. The
two tiles contain 64 exact truth rows and 192 edit negatives, with
exactly one truth per owner and no other source flags. Packing took
9.34 scoped CPU-s and 1.49 GiB scoped peak anon. The partial manifest
was rejected in training mode. The two 633,600-byte debug tiles
were never scored or used for model updates.

[Shared edits adapter receipt](../../data/tmp/specreader_analog_20261128/fold0-shared-edits-debug/manifest.json).

### Shared fold-0 catalogue adapter and width profile

Use ranker-union's uniform `stages/catalogue/fold-0` publication
from job 29316. Verify exact catalogue coordinates against its bound
isomer-store metadata. Stage the first 256 signed owners in two
128-owner tiles, keeping each owner's complete admitted catalogue
list. The input is development only. Account for full current-model
catalogue mining and captured optimizer replay at zero learning rate.
Use 4,096 updates to sample warm device activity. Read no rankings or
trained checkpoint.

The preparation floor is one ordered 2.40M-row fold admission, one
fingerprint read per distinct candidate and up to 41 × 256 candidate
retrievals with native projection for their live donors. Forecast
40–155 CPU-s and 2–4 GiB anon. Use 6 GiB, four granted CPU slots and
240 s admitted wall. At 41 allocated candidates the tile is roughly
26 MB. Its PCIe ingress floor at 25 GB/s is 1 ms per update.
Forecast 3–8 ms per captured update and 12–33 warm GPU-s, plus
compile and capture. Declare 5 GiB scope host, 6 GiB mlq host,
3.5 GiB device, four slots and a 180 s admitted cap. Record all results
as engineering measurements with zero full V4 epochs.

Index the chosen controls once per cached acquisition condition by
precursor and scan ordinal. Binary-search the recipient mass and
walk the two sides in distance order until four controls survive
the existing copy veto. The previous path sorted all admitted
controls for every owner. The analytic per-owner cost now starts
with one binary search and visits only the nearby controls.
Compare against the full lexicographic reference on equal masses,
equal distances and fully vetoed fixture groups.

### Combined fold-0 adapter check

Read the producer's `packed/fold-0` once all three source bits have
been sealed there. Prepare the first 64 owners in two 32-owner
development tiles. This checks the shared offsets, one exact truth per
owner, novel Writer drawing cache ingress, and coexistence of source
flags on deduplicated keys. Use this combined partition in place of
a separate Writer-only preparation. The CPU floor is one signed fold
validation plus one cached acquisition/edit projection per live donor
lane. Estimate 25–105 CPU-s and 2–4 GiB anon with a 6 GiB cap, four
granted CPUs and 180 s admitted wall. This is a packing check with no
scoring or model updates.

Replay the two combined tiles through the compiled catalogue, Writer
and edit mining quotas. Use 128 timed zero-LR calls followed by eight
weight-decay-free debug updates. Require finite model and EMA tensors,
and require both to change. The work floor is one compiled score and
one listwise backward per update over the packed slate. Expect 0.2–1.2
GPU-s warmed and 15–85 s for first-use compilation and capture. Use
4 GiB scope host, 5 GiB mlq host, 2.5 GiB device, four CPU slots and
150 s admitted wall. Record zero full V4 epochs and no quality read.

CPU job 29352 prepared 256 catalogue-only owners on the exact
same-formula shelf, in 75.62 scoped CPU-s and 1.91 GiB peak anon.
The tiles contain 10,228 candidates, 9,819 measured donor lanes
and 145,845 donor anchors. Their allocated width is 41 and neither
tile exceeded the native graph admission limits.

CPU job 29360 prepared the combined fold-0 development tiles in
26.34 scoped CPU-s and 1.89 GiB peak anon. The 64 owners each
have exactly one truth and share 3,001 distinct negative rows.
The catalogue, Writer and edit bits occur on 2,514, 313 and 192
rows respectively, including overlaps. Four donor pairs lack
native geometry and remain absent. The packed candidate width is
52 and each tile occupies 8.23 MB. The replay records per-pool
mining counts before exact-key deduplication to verify that each
quota was exercised. GPU jobs 29353 and 29364 await shared CPU
admission. Reduce the small debug job's grant to two CPUs using
the observed prior capture footprint. The resource ceiling and
model work are unchanged.

[Catalogue-width geometry](../../data/tmp/specreader_analog_20261128/fold0-shared-catalogue-debug/manifest.json) ·
[Three-source geometry](../../data/tmp/specreader_analog_20261128/fold0-three-source-debug/manifest.json).

GPU job 29364 completed 128 captured zero-LR calls at 1.796 ms warm
wall per update and then completed eight weight-decay-free
AdamW and EMA updates. All 18 tensors in both sets changed and
stayed finite. Across the eight updates the per-pool selections
before exact-key deduplication were 1,528 catalogue, 704 Writer
and 768 edits. Torch reserve was .363 GiB and host anon peaked at
1.81 GiB. There was one warm NVML sample (9%) and 6.42% job-wide
activity including compilation. Neither measures sustained full-fit
GPU activity. No checkpoint, quality read or full V4 epoch.

[Three-source optimizer and timing receipt](../../data/tmp/specreader_analog_20261128/fold0-three-source-profile.json).
