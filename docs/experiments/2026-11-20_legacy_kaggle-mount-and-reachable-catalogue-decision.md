---
date: 2026-11-20
line: legacy
arm: kaggle-mount-and-reachable-catalogue-decision
status: legacy
result: Kaggle gcsfuse cold read: 128 MiB sequential 223.6 MB/s, scattered 1 MiB 2.05 MB/s, 4 KiB .047 MB/s, 32 MiB runs 88.62 MB/s; chose mass-ordered tiled reads; published catalogue differs by SHA but 91,048,415 rows match
topics: kaggle-serving, compute-infra, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19003 at b2b89c7b
---
### Kaggle mount and reachable-catalogue decision

Before a payload upload, measure the existing Kaggle input mount from a
private CPU notebook with the released assets already attached. Read the
first 256 MiB of the real catalogue twice using 4 MiB sequential calls.
Read disjoint 1 MiB extents and 16,384 unique random 4 KiB pages with four
readers. Record first shape, filesystem type, bandwidth and call
latencies, with a working-disk capacity read and no payload copied.
Predict 10–150 wall-s, 2–25 CPU-s, ≤.2 GiB process RSS and zero GPU.
The floor is the requested 832 MiB plus provider-side page amplification
over the mounted object. Cap the remote run at 180 s. A CPU-notebook mount
read is evidence about this backend, with T4 host and attachment-size
scaling still unverified.

For the exact visible 400-query census, run frozen conversion into
scratch and read only the catalogue's sorted mass column. Count the
union of the 10 ppm base and guided windows with searchsorted.
For sealed catalogue shards compare the byte-span of the requested
base rows using the existing CSR offsets, with no graph or fingerprint
derivation. Floor is one mass-column decode per intersecting row
group and one lookup per merged interval. Predict 4–22 CPU-s,
5–32 wall-s and <1.2 GiB sampled anon on two cores, no GPU, 45 s cap.
Use the result only to price a possible runtime selection, since the
hidden rerun may land in different mass windows.

Visible reachability census 22127 kept all 400 queries and 1,213
scans. Counting only catalogue rows gave 4,586,771 base memberships,
4,015,816 distinct physical base rows, 14,333,104 base scan pairs,
and 353 disjoint physical intervals in 54 row groups. The previous
4,588,463 retrieval count also includes the library merge. Guided
matched the frozen log's 31,796,953 window memberships. The union
across both paths was 19,010,365 raw catalogue rows in 65 groups.
The count decoded 3.87 MB of compressed mass-column data and took
3.48 wall-s, 3.17 scoped CPU-s and .259 GiB sampled anon. Among
2,494,888 reachable rows in the sealed groups, exact inverse CSR reads
totalled 1.500 GB of fingerprints and .775 GB of graphs. At the same
mean width the full visible base needs about 2.41 GB of FP and 1.25 GB
of graph payload. The high-mass groups can have wider rows.
[Reachability census](data/tmp/pipefast_20261120/mount-census/receipt.json)

Compact inverse fingerprint fixture and read prediction. Sample 1,024
evenly spaced physical rows from each sealed catalogue shard. The
fingerprint indexes are sorted within each sparse row. Encode positive
index gaps as small varints with an inline unit-count flag, followed by
one byte for each explicit uint8 count. Preserve every uint16 index,
uint8 count and offset. Compare exact decode over the full sample.
Keep one streamed sample in memory and use the same CPU scope for
measurement, separate Numba first compilation from warmed codec.
Floor is one CSR gather plus one full payload encode and decode.
Predict 4–22 CPU-s, 5–36 wall-s and <.8 GiB sampled anon, one core
and zero GPU, with a 55 s cap. This previews a lossless layout and
does not create a second production store.

Published Kaggle limits are 200 GB per dataset, 200 GB total private
dataset storage and 50 top-level data files. The 20 GB notebook limit
applies to saved outputs. The public notebook specification gives
29 GB RAM and four CPU cores for the T4 configuration, and states that
inputs are mounted. It does not give an aggregate attached-input
byte limit. The actual account and final expanded attachments must
therefore be checked before bulk publication. The existing archive
layout uses 48 entries. The frozen base, guided+entropy overlay and
writer account for 32.46 GB of expanded inputs before the inverse
catalogue. At the previous 75–125 GB expanded catalogue estimate
the bundle would be 107–157 GB mounted. The earlier account listing
showed 24.39 GB of reported dataset sizes. The same expanded scenario
would put reported holdings plus the new overlay and writer near
125–175 GB, but that listing is not an authoritative account quota.
The proposed ~64 GB transport size is not an expanded-size proof.
[Kaggle datasets](https://www.kaggle.com/docs/datasets) · [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)

Compact FP trial 22131 decoded all 43,008 sampled records and all
6,839,689 index/count entries exactly. Raw CSR was 20.86 MB versus
10.90 MB compact, a 47.8% saving including the offsets. Warm decode
was .026 s on 42,000 rows after the initial Numba invocation.
The scoped trial took 8.99 wall-s, 3.31 CPU-s and .108 GiB sampled anon.
The sample covers 42 sealed mass groups. It does not price the ZIP
transfer ratio or the unsealed high-mass tail.
[Compact FP proof](data/tmp/pipefast_20261120/mount-census/compact-fp.json)

Graph break-even boundary. Initial v4 graph fill took 1,739 s
across 1,204 chunks, separate from the 1,239 s FP fill. As a
deliberately favorable on-demand estimate, the local parse plus graph
pack measured 1.870 CPU-s per 8,192 structures. On 4,015,816 visible
DB rows that is about 916 CPU-s, or 229 wall-s at four fully
utilized cores, before lookups, appends and T4-host differences.
The reference payload contains about 1.25 GB of graph bytes for those
rows. On-demand graph construction starts to win on online wall only
below about 5.5 MB/s effective selected graph reads under that optimistic
CPU model. If the alternative also compacts FP, the additional bytes
for the current raw full-record reader are about 2.40 GB, moving the
break-even to about 10.5 MB/s. With compact FP in both arms, the
threshold remains 5.5 MB/s. Count off-catalogue edits equally in both.

The first CPU mount probe reached Kaggle's 180-second cancellation
with no output beyond an empty log. That does not identify which
phase consumed the time. Retry with a progress receipt after input
discovery and after each phase, at most 30 read-seconds per phase,
128 MiB sequential first and repeat, 64 one-MiB extents, and 1,024
four-KiB pages. This issues 324 MiB logical bytes if completed,
bounded by four readers, <.2 GiB RSS, and no GPU. Predict 5–115
execution wall-s and 1–15 CPU-s. The 300 s remote cap leaves room
for the earlier provisioning variability.

The visible 19.01M-row union is a workload census. Guided windows
read the existing r2 bit store. The inverse count-FP and graph reads
are the 4.02M-row base union and subsequently selected products.
A release made from just the visible union would exercise exact
fallbacks at unseen masses, with unknown cold wall. For full
coverage the relevant physical ranges can be selected at runtime,
without changing the lexical append order or the candidate drawings.
In that plan the exposed dataset size governs validation and quotas;
requested physical extents and mount read amplification govern wall.

| Option | Visible base logical inverse payload | Additional host work |
|---|---:|---|
| Full coverage with prebuilt FP and graphs | about 3.66 GB | Original exact key lookup, range reads, local append |
| Only the visible base ranges | about 3.66 GB plus row index | Same reads on the visible test, unknown exact fallback volume on hidden queries |
| Compact FP with graphs built at runtime | about 1.26 GB | About 229 s of graph building even on the optimistic four-core model |
| Compact FP plus prebuilt graphs | about 2.51 GB | Extrapolate about 2.5 single-core CPU-s for lossless decode before mount overhead |

The thresholds use equal effective read rates and no producer overlap.
With different storage access patterns, compare measured elapsed read
time for each arm plus actual graph work and decode. The compact proof
does not establish the upload ZIP savings or the whole serving parity.
Package job 22087 and publisher 22091 are held. The offline exact
record computation continues so the selected layout can reuse it.

The phased Kaggle CPU mount probe completed on `fuse.gcsfuse` with
four affinity cores and a 33.45 MB peak process RSS. The first 128 MiB
sequential pass achieved 223.6 MB/s and its immediate repeat 2,943
MB/s. Four readers completed 52/64 scattered 1 MiB reads in 26.56 s
(2.05 MB/s, median 1.43 s). The disjoint 4 KiB arm completed 304/1,024
reads in 26.27 s (.047 MB/s, median .328 s). The phase deadlines
censored both scattered arms. Mounted input discovery took .96 s
after code start, and the probe did not measure provider provisioning
before code start. The working filesystem initially had 20.94 GB free.
Random mmap is unsuitable at these measured cold rates. These are CPU
host measurements of the current published asset, not T4 CSR gather
measurements.
[Private mount probe](https://www.kaggle.com/code/marvintmb/casmi-release-mount-probe) · [Receipt](data/tmp/pipefast_20261120/kaggle-mount-probe/output/mount-probe.json)

The same run detected a release identity gap. Published `casmi-assets`
v2 mounts `data/db/structures.parquet` at 2,585,918,377 bytes, versus
2,641,311,657 bytes in the local frozen release. The published asset
file listing does not expose the local `casmi-release.json`, and the
published v10 overlay holds the models. A byte/row-order assumption
cannot make these release pins interchangeable.

Cold run-size prediction. Repeat on the same existing Kaggle input with
8, 32 and 64 MiB contiguous runs from disjoint offsets, two handles,
4 MiB reads within a run. Then digest the whole mounted catalogue and
read its Parquet footer to bind the remote release. This reads about
3.02 GB. Predict 20–145 wall-s, 4–30 CPU-s, <.35 GiB peak RSS and zero
GPU. The byte floor is one full SHA stream plus 416 MiB of timed
ranges. Cap the CPU notebook at 300 s including provisioning variation.

Physical run-size census prediction. Reuse the converted visible
test and sealed offsets from 22127. For each base mass interval in
a sealed group, count the byte ranges in a hypothetical row-ordered
object with interleaved inverse records. Price all touched 8/32/64 MiB
tiles in raw FP plus graph, lossless compact FP plus graph, and compact
FP alone. Apply the observed .522 FP ratio only as a size model.
Construct no files or molecule records. Floor is the same small mass
column read plus exact offsets for the covered rows. Expect <6 CPU-s,
<15 wall-s, <.65 GiB sampled anon and zero GPU on two cores, 30 s cap.

The enlarged-run probe measured 30.93, 88.62 and 131.30 MB/s for
8, 32 and 64 MiB respectively. The partly warmed full SHA pass
took 15.30 s (169.05 MB/s). The published catalogue has 91,048,415
rows in 91 groups, and SHA-256
`59a277a85df904bbf6dc1e4565bcc7e3acc9918bb177561346fb977905c6e2b9`.
The offline snapshot uses the same row count in 92 groups and
binds SHA-256 `a5ae36bc9e97b1330c4ce2033bacbef40f5d1c9670847147defe83042a18f16d`.
Thus group-number offsets cannot be reused by matching source files
by name. Verify ordinal identity separately before relying on it.
[Coalesced mount receipt](data/tmp/pipefast_20261120/kaggle-mount-probe/runs-output/coalesced-probe.json)

The sealed-group tile model covered 2,494,888 reachable rows. At
32 MiB, it predicts 7.32 GB for raw FP+graphs, 6.23 GB for compact
FP+graphs and 4.54 GB for compact FP alone. Scale to 4.016M visible
base rows and apply the measured 88.62 MB/s to give about 133, 113
and 82 s of reads. Add about 2.5 single-core CPU-s for compact FP,
and at least the illustrative 229 wall-s for on-demand graphs.
At 64 MiB compact FP+graphs is similarly about 113 s, with more
byte amplification. Choose query-independent mass-ordered coverage
with prebuilt graph records and sequential coalesced staging. Use
32 MiB as the first tile candidate, with 64 MiB available for long
contiguous extents. The compact FP encoding is a candidate for
reducing bytes and must pass the issued-list gate if adopted.
This selects a layout, while leaving the current random-read
format held pending the actual mounted gather and expanded quota gate.
[Tile projection](data/tmp/pipefast_20261120/mount-census/tile-budget.json)

Ordered catalogue comparison prediction. Stream only `smiles` and
`mono` on both actual releases with matching SHA-256 codecs. Hash
SMILES lengths and UTF-8 streams independently of Parquet batch
and row-group breaks, and hash the Float64 masses in ordinal order.
The floor is one column decode and digest per release. Predict
16–95 wall-s on the Kaggle CPU mount, 12–65 CPU-s and <.5 GiB RSS,
no GPU and a 210 s remote cap. For the local read predict 5–24 CPU-s,
6–40 wall-s, <.75 GiB sampled anon on one core and a 60 s cap.
Equal hashes would establish physical row equality for just those
columns, without overriding the existing file-digest release pin.

The CASMI overview confirms a separate nine-hour maximum for entries,
with internet disabled. The competition host confirms the public
placeholder is replaced during the submission rerun, so the visible
mass footprint cannot be used as the exact hidden cache window.
[Code requirements](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview) · [Host clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741404)

The local ordinal digest arm 22148 finished in 10.45 wall-s and
10.25 scoped CPU-s. Scoped anon was 1.38 GiB and process peak RSS
1.53 GB. This exceeded the projected anon envelope, consistent with
the Parquet reader retaining per-column decode/allocator buffers
beyond the per-batch arithmetic estimate. The job used two
projected columns and one streaming reader, with the 3 GiB cap.
[Local ordered catalogue receipt](data/tmp/pipefast_20261120/kaggle-mount-probe/local-ordered-catalogue.json)

Under the tiled layout the compact+graph arm reads about 2.72 GB
more than compact-only on the visible base. At the optimistic
229 s graph build cost that is a coalesced break-even of about
11.9 MB/s, versus the measured 88.6 MB/s for 32 MiB runs. This is
a larger margin than the raw scatter comparison and points in
the opposite direction. A production tile reader should stream
the required payload extents and write the original append slots
locally. A remote hash index accessed by random binary search
would still pay the bad access pattern. Binding exact source
ordinals or scanning a compact index sequentially are candidate
ways to avoid that term.

The private ordered read completed in 45.79 wall-s, 40.39 CPU-s
and 421.85 MB process peak RSS. Every ordered SMILES length, UTF-8
drawing byte and Float64 mass matched across all 91,048,415 physical
rows. The file SHA and grouping still differ. Absolute catalogue
ordinals can identify the existing records across these two pinned
files. The published release needs an explicit file-to-ordinal
binding, rather than trusting equal row counts or shard numbers.
This check covers drawings and masses. It does not claim equality
of the full Parquet schema's other feature columns.
[Published ordered catalogue receipt](data/tmp/pipefast_20261120/kaggle-mount-probe/rows-output/ordered-catalogue.json)

