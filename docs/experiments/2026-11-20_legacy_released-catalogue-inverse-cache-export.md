---
date: 2026-11-20
line: legacy
arm: released-catalogue-inverse-cache-export
status: legacy
result: infrastructure: Kaggle catalogue (91,048,415 rows, 92 groups) inverse cache export; shared fingerprint cache covers 23.36% of sampled drawings; shard 0 of 1M rows 350.6 MB in 108.73 CPU-s; full export est. 75-125 GB, continuation queued
topics: kaggle-serving, compute-infra
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18217 at b2b89c7b
---
### Released-catalogue inverse cache export

Prediction for the read-only sizing pass. The frozen Kaggle catalogue has
91,048,415 physical rows and 92 row groups. Stratify 12 row groups across
the mass-ordered catalogue and read 4,096 evenly spaced SMILES per group.
Use the existing keyed stores to count cached fingerprint and drawn-graph
hits and get payload lengths from their offsets. The floor is one decode
of the selected parquet groups, two key searches per sampled drawing
and two offset reads per hit. Expect 8–40 CPU-s, 12–80 wall-s and
.4–1.6 GiB peak sampled anonymous memory on two pinned cores. Cap at
95 s with zero GPU. The census writes no shared cache or H1 data.

Catalogue census 22061 took 3.04 scoped CPU-s, 3.95 wall-s and .85 GiB
sampled peak anon. On 45,056 sampled drawings in the 11 full-sized
row groups, the shared count-fingerprint cache covered 23.36% and the
drawn-graph cache covered 45,052. The terminal mass group has a different
coverage regime (45 fingerprint and 111 drawn-graph hits among 4,096)
and represents only 48,415 rows. Fingerprint payload on hits varies from
209 to 1,234 bytes/row by mass group, and covered graph records average
341 bytes. A complete lossless export is provisionally 75–125 GB including
two int64 offset streams and one 24-byte-per-row key index. This is an
extrapolation from stratified hits, not a measured artifact size. Roughly
70M fingerprint misses remain. Price the full build after a released
catalogue slice, and reserve the registered shared cache for its values.
[Catalogue census](data/tmp/pipefast_20261120/catalogue-census.json)

Pilot export prediction. Build two 16,384-row prefixes in catalogue
groups 32–33. The floor includes the released catalogue SHA pass,
two shared-cache lookups per drawing, computing the unrecorded count
fingerprints and copying the exact payloads into the readonly layout.
Estimate 25–42 MB packed output, 8–45 CPU-s, 15–90 wall-s and 1–5 GiB
sampled anon including ≤6 workers and key-index construction. Use a
110 s time limit, eight affinity cores and zero GPU.

The first pilot exported 32,768 rows into 30.46 MB. It used 78.77
scoped CPU-s and 3.50 GiB sampled peak anon. The CPU cost exceeded
prediction, which bundled cold shared-cache filling and repeated
worker setup together. On the same two prefixes, rerun the finalized
durable exporter with shared hits. Starting with a new output path,
expect 10–30 CPU-s, 12–48 wall-s and up to 1.8 GiB anon, including DB
hash and Numba initialization. This isolates the export from cold
chemistry. On that artifact, compare fresh mounted and legacy
writable appends across both shards with 4,096 catalogue drawings and
128 additional drawing keys. Require all CSR bytes and returned row
IDs to match across two append rounds. These reads use one pinned
core, expect 2–12 CPU-s, 4–25 wall-s and <1 GiB anon, with no GPU.

The first warm rebuild used 8.59 scoped CPU-s and 1.57 GiB anon.
Its append check caught a portable NPY header defect. NumPy rendered
the memmap shape as an np.int64 constructor and refused it when
reopened. Cast the shape to a Python integer and reopen each shard
before sealing it. Rebuild the same 32,768 rows from shared hits
before the byte-parity gate. No consumer used the earlier pilot files.
The original T4 log lists 4,588,463 retrieval rows and 5,596,466
initial inverse rows. Catalogue caching covers exact catalogue
drawings. It still leaves query-selected off-catalogue edits and
library drawings to the existing fallback.

Production shard 0 prediction. Start the full 92-group build with one
durable shard and no final index. It covers 1M physical catalogue rows.
Its sampled fingerprint hit rate was 14.6%; covered sparse values cost
209 bytes/row and graphs about 137 bytes/row. Expect 0.28–0.58 GB
exported for the first group, 125–650 CPU-s, 30–220 wall-s and 3–7 GiB
sampled anon. Lower bounds are one DB hash/read pass, one RDKit
fingerprint per genuine shared miss, one copy of every output byte
and the two existing cache lookups; graph construction should read
registered drawn arrays. Use at most six workers on eight affinity
cores and cap at 245 s. Start only after the final pilot gate.

Final pilot 22074 exported 32,768 rows in 30,464,221 bytes. Its manifest
SHA-256 is `2775baa71f3700bf02f2a214f3ac2d102c564214779199bd85c39830f7f88014`.
The warm copy used 9.10 scoped CPU-s, about 12 scoped wall-s and 1.55 GiB
sampled anon. Across two fresh append rounds, 4,096 DB keys and 128
fallback keys reproduced both original cache indexes and every CSR byte.
That read took 17.94 wall-s, 17.71 CPU-s and 1.16 GiB peak sampled anon.
The catalogue has two shards in this check. It establishes the row and
payload invariant, while 92-shard mounted I/O and final issued-list
parity remain separate. The 41 datasets visible in the read-only account
listing total 24.39 GB of reported sizes, which is not an authoritative
quota read.
[Pilot manifest](data/tmp/pipefast_20261120/inverse-catalogue-final-pilot/casmi-inverse-catalogue.json) · [Append gate](data/tmp/pipefast_20261120/inverse-catalogue-final-parity/result.json)

Stage the pinned pilot overlay with the exact frozen rankers and source
entrypoint. This copies roughly 210 MiB of existing files with reflinks
and records content hashes. Expect ≤4 CPU-s, ≤12 wall-s, <.5 GiB anon,
one core and zero GPU.

Pilot overlay staging used 0.91 scoped CPU-s, 1.47 wall-s and .127 GiB
sampled anonymous memory and wrote 214,946,627 bytes. The staged
inverse scorer is byte-identical to the frozen overlay. The new overlay
receipt pins the pilot manifest.

Production shard 0 (22075) exported 1M catalogue rows in 350,604,726
payload bytes. It used 108.73 scoped CPU-s, about 37 scoped wall-s,
and 3.63 GiB sampled peak anon. The fingerprint mapping and copy
accounted for 73.02 and 3.41 CPU-s, and graph mapping and copy for
33.99 and 2.45 CPU-s. The scope capped total memory including page
cache at 14 GiB.

Production continuation prediction. Resume at group 1 and seal the
remaining 90 full groups and the 48,415-row terminal group. The floor
is one fingerprint per uncached drawing, common-key checks, copying
and hashing each packed column, and one final 91M-row key index.
Multiplying shard 0 gives 2.75 CPU-h and 56 wall-min before adjusting
for more complex drawings and growing key-index merges. Sampled
fingerprint payloads in later groups are up to 5.9 times the first
group's hit mean. Predict 4–14 CPU-h and 60–170 wall-min with six
workers on eight affinity cores, 4–9 GiB sampled peak anon, and no
GPU work. The in-memory floor is a decoded row group and live worker
chunks (about 1 GiB), plus approximately .9 GiB for a 17M-key final
index sort batch. Keep a 14 GiB cgroup cap including page cache and
a 175-min time limit. Sealed row groups remain reusable on interruption.

Continuation queued as 22076 and resumed from the sealed first shard.
A package version, a full-panel parity run, and a mounted T4 timing
remain outstanding.

