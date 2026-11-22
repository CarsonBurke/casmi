---
date: 2026-11-20
line: legacy
arm: approval-packet-for-the-tiled-kaggle-release
status: legacy
result: pre-registration only: tiled Kaggle release projects 85-121 GB expanded and 36-98 min for 400 queries on T4 (projection, not measured); level-1 DEFLATE compresses the compact FP sample to 48.8%
topics: kaggle-serving, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19520 at b2b89c7b
---
### Approval packet for the tiled Kaggle release

Price transport independently of expanded size. Compress the exact
compact FP and legacy graph streams from the already sampled sealed
groups at the planned level-1 ZIP setting. The floor is one gather
and one compression pass over a few tens of MB. Predict 3–12 CPU-s,
5–30 wall-s, <.4 GiB sampled anon, one core and zero GPU. This is
a sample compression ratio, with no remote action or production packaging.

The compact transport sample compressed 22.45 MB expanded to
10.96 MB with level-1 DEFLATE (48.8%). It took 18.99 wall-s,
6.60 scoped CPU-s and .092 GiB sampled anon. The first 51M sealed
rows contain 26.52 GB of raw FP and 14.45 GB of graphs; applying
the measured compact FP ratio projects 28.30 GB after conversion
for those rows. Applying that mix and lossless compression to the
prior full-catalogue envelope gives a planning range of **53–88 GB
expanded inverse data and 26–45 GB of archive transfer**. Include
32.46 GB for the companion inputs, bringing the attachment target
to about **85–121 GB expanded**. Final local file sizes replace
these estimates in the approval packet.

Layout for approval. Keep all catalogue ordinals, with field-exact
count FP and frozen graph bytes in row-aligned 32 MiB mass runs.
An ordinal-to-run directory selects only actual query windows,
joining adjacent reads while writing legacy append positions.
Bundle paired mass super-shards into up to 46 ZIP files, with
the manifest and run directory as two standalone files. Pin the
published and offline catalogue file digests and the verified
ordinal identity. The visible 400 base arm reads about
10 GB in the 32 MiB compact-and-graph layout, giving about 116 s
of reads and decode on the measured CPU mount. The target stage
budget is 220–825 s including outputs, off-catalogue generation
and I/O variation. Use 185–365 s for all rankers on four effective
cores. Substituting those two rows into the existing ledger gives
**2,145–5,905 wall-s (about 36–98 min)** for 400 frozen-v4 queries
with the T4 writer archive. This is a projection, conditional on
actual mount behavior and a parity-qualified tiled implementation.

Before any request to publish, seal the local tiled package,
verify the exact expanded and transfer totals, check the original
Kaggle base corpus bindings and reproduce the paired 40 issued
lists byte-for-byte. Keep the old raw package and publisher held.

For user's approval, the Kaggle operation is one private release
with the following steps. Publish tiled version 2 of
`marvintmb/casmi-inverse-catalogue-v1`, the receipt-pinned
`casmi-overlay-v10-guided-tiled`, the archive-capable
`casmi-writer-c2-insert-pipefast`, and a small
`casmi-writer-check-pipefast-40` containing the same archived 40
inputs and writer shortlist. Keep the original published base
binding and verify exact remote files and sizes. Run
`casmi-w1-writer-pipefast-t4-cache` privately on the frozen T4
image, using only the 40-query writer check, with a 420 s execution
cap. Attach the resulting compiler output through its pinned
notebook source. Then run one private 40-query whole-pipeline
qualification of `casmi-w1-writer-inverse-catalogue` with the
archive and sealed assets on the same image, with an 840 s cap.
Check exact issued lists, mounted bytes, phase timings and runtime
cache restoration. The approval scope is dataset publication and
the two bounded checks. The 400-query runtime remains a forecast.
[Transport sample](data/tmp/pipefast_20261120/mount-census/transport-sample.json)

