---
date: 2026-11-20
line: legacy
arm: w1-joint-gpu-work-in-the-frozen-release
status: legacy
result: token buckets cut gather slots 72.2% but failed the ranking gate (XE diff .004172, top-25 changed) and were slower (45.79 vs 29.63 s), not served; exact matcher reuse cuts warm matcher CPU 7.896 -> 3.503 s (56%)
topics: speed, kaggle-serving, compute-infra
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18546 at b2b89c7b
---
### W1 joint GPU work in the frozen release

The live inverse scorer and the frozen .510 Kaggle scorer use
different cross paths. The frozen model already projects every
molecule tower token's K/V once per cross layer. A trial to add
reuse in the live scorer was withdrawn before a GPU run. The served
path gathers all 129 token slots for every scan pair, including
padding. At width 256 with FP16 keys and two cross layers, those keys
and the fragment-pooling tower states total 330,240 bytes per pair
before masks and query evidence. This is a logical gather payload.
The T4 traffic depends on cache reuse, fusion and the attention
backend. First measure how many masked trailing slots can be avoided
with token buckets that preserve pair order.

Padding census prediction. Use the same frozen 604,024 base candidates
and 122 spectra. Read atom counts from registered inverse graph rows
and peak counts from the recorded spectra. Reconstruct the frozen
graph-order blocks and their 4,096-pair slices. Count useful graph
slots, the maximum token count when pair order stays intact, and the
payload if pairs use 16/32/64/129-token groups. Count shape fill
separately so the savings estimate includes tail padding. No
chemistry or model inference runs. The floor is one cache-key lookup
per distinct drawing and one pair count per recorded scan membership.
Expect 3–18 CPU-s, 4–28 wall-s and .5–1.4 GiB sampled anon on two
cores, no GPU, 45 s cap.

The read-only census measured 1,856,344 pairs in 75 frozen blocks from
604,024 distinct graph rows. Of these, 1,855,468 pairs fit in 32 slots
and 876 in 64. Keeping every original 4,096-pair slice in order while
selecting its smallest safe 32/64/129-token capacity reduces slots
from 261,021,696 to 72,482,816, 72.2% fewer. Independently grouping
pairs by width would incur more tail fill (74,645,504 slots). The
useful graph-slot floor is 44,208,689. The read took 9.39 wall-s,
6.79 scoped CPU-s and .715 GiB sampled anon. Main process peak RSS
was 4.07 GiB including mapped cache file pages.
[Padding census](data/tmp/pipefast_20261120/catalogue-joint-padding.json)

Frozen scorer bucket trial. Use the original graph tower and pair
slot order. Slice K/V, tower states, validity and fragment mask atom
membership to the same 32, 64 or 129 token bound at the pair gather.
The selected width always covers every valid graph slot in the slice.
Compare six score arrays within 8e-6 and all six top-25 identities
per query on the frozen 604,024-row roster. Run both arms with FP16
on the local 5090 to match the T4 precision policy. Tensor access and
SDPA backend can still differ by device. The logical gather volume
floor is 113.2 GB of useful K/V and pooling states; padded logical
volumes are 668.2 GB and 185.6 GB. The scope does not treat those
logical bytes as measured device DRAM reads. Predict 16–40 kernel-s
combined, 80–250 wall-s, 140–460 CPU-s, 3–7 GiB sampled anon and ≤12 GiB
allocated device peak. Use six collators and eight affinity cores
separate from the catalogue builder. Stop at 295 s. Before inference,
compare eager frozen FP16 cross outputs on a small fixture with
different graph lengths, padding, fragments and attribution.

Job 22082 passed the eager FP16 cross fixture and finished both arms.
The ranking gate failed. Frozen and bucketed scorer wall times were
29.63 and 45.79 s, with 12.63 and 11.74 s of summed GPU kernels.
The bucketed arm compiled two new pair shapes. Both arms ran alongside
the catalogue builder on separate affinity cores. Scoped CPU was
79.32 and 125.45 s, sampled anon peak 3.44 and 3.83 GiB, and
peak device allocation 10.04 and 9.76 GiB. The maximum XE difference
was .004172, and the joint maximum top-25 list changed on at least one
query. The prototype was kept out of the served code.
[FP16 pairs and parity report](data/tmp/pipefast_20261120/frozen-joint-buckets/parity.json)

#### Exact host-side fragment target reuse

Each pair loop recomputes the same peak tolerance, ion/shift target
mass and search bounds for a given spectrum. Precompute those arrays
once. For each peak, skip ranges outside the molecule's sorted mass
extent before the lower-bound search. Keep the original ion, shift
and ascending fragment visit order. That preserves error tie breaking,
mask unions, and the count over every matched penalty. Measure on
the previously registered 16 H1 plan blocks with byte-exact code,
mask and float32 statistics parity. Reuse each loaded block across
arms and surface first-call compilation separately. The original warm
matcher consumed 6.93 CPU-s for 1.65M pairs. Expect 4–7 warm CPU-s in
the target-reuse arm, 20–52 scoped CPU-s and 25–80 wall-s total, with a
95 s limit, one worker and zero GPU. Peak anon predicts 1.0–2.5 GiB
under one active paired block. The working-data floor is the
fragment and output buffers for that block plus roughly 32 bytes of
precomputed range data per scan/peak/ion/shift combination.

Catalogue-backed issued-list gate prediction. Use the 40-query
placeholder panel with the previously qualified frozen overlay source,
the reference entropy index and the frozen .510 writer. Give each arm
separate empty writable inverse caches. The control fills those caches
from the exact existing shared values, so the experiment does not
repeat per-structure chemistry. The mounted arm reads catalogue hits
from the sealed export, with the same shared values for off-catalogue
drawings. This isolates loader and append order through the full
served path. Require the serialized submission to match exactly and
record W1 and writer intermediate evidence. The two arms process the
same spectra, candidate graph fingerprints, shortlist and writer
placements. Estimate 20–65 kernel-s, 310–700 wall-s, 430–1000 CPU-s,
and 5–9 GiB sampled anon per arm. The online memory floor includes
one 2.5 GiB graph state block on GPU and bounded collator buffers on
host. Use eight affinity cores, six collators and separate 760 s
leases. The mounted run follows the full catalogue seal and the
control.

Exact matcher job 22084 passed. Codes, both mask words and float32
statistics matched byte-for-byte on every pair in the 16 warm blocks
and the first block. Warm matcher CPU fell from 7.896 to 3.503 s
(56%). Whole-run cost was 34.91 wall-s, 32.95 scoped CPU-s and
1.28 GiB sampled anon. This is a matcher microprofile within real
prepared blocks. It does not yet measure a scorer wall-time gain.
[Exact matcher receipt](data/tmp/pipefast_20261120/joint-target-reuse.json)

Catalogue issued-list control is 22085. Mounted arm 22086 starts
after the control and the full catalogue build have both succeeded.
[Paired gate driver](data/tmp/pipefast_20261120/catalogue-issued-gate/replay.py)

Kaggle archive packaging prediction. The service allows 50 top-level
data files and unpacks uploaded zip paths into the dataset mount.
Group two catalogue shards per archive, put the key index in its
own archive, and ship the unchanged manifest. This gives 48 data
files for the 92-shard release. The floor includes one sequential
read of each packed byte, compression and the compressed output
write. A two-shard fixture should consume <2 CPU-s, <4 wall-s and
<.45 GiB anon on one core with no GPU. Compare the unpacked fixture
against the pinned payload byte-for-byte before authorizing the
full pack step. For 75–125 GB, predict .5–1.8 CPU-h, 30–115 wall-min,
<.55 GiB anon and approximately 30–85 GB of packaged output. Price
the upload separately from the sealed compressed size.
[Kaggle dataset specifications](https://www.kaggle.com/docs/datasets)

Archive fixture passed. The two-shard 30,464,221-byte payload
compressed to 11,684,709 bytes. All 16 archived files matched their
original SHA-256 receipts after decompression. The manifest is
byte-identical. Packaging used .209 scoped CPU-s, .222 wall-s and
.057 GiB sampled anon. Scaling only the measured CPU rate gives
.14–.24 CPU-h for 75–125 GB. Allow for storage and compression
variance with .14–.45 CPU-h, 10–35 wall-min, and <.55 GiB anon on
one core. Queue the production package after the catalogue seal,
with a 38-min limit and zero GPU.
[Packaging measurements](data/tmp/pipefast_20261120/catalogue-package-check/scope.json)

The overlay staging and archive regression test reuse the measured
pilot staging cost (<4 CPU-s, <12 wall-s, <.5 GiB anon) and test CLI
mount-file limits on a 92-shard tiny fixture (<3 CPU-s, <7 wall-s,
<.6 GiB sampled anon). Both use one core and zero GPU.

Private Kaggle dataset transfer rehearsal. Publish the 11.68 MB
two-shard package as the first version of the requested private
dataset slug. Verify the service's expanded paths and download
the 2.3 KB manifest to compare its pin. The floor is one 11.68 MB
upload and one 2.3 KB download with the dataset API requests.
Expect ≤4 CPU-s, 3–45 wall-s before server ingest, and <.3 GiB
sampled anon on one core with no GPU. The 40-query mounted parity
job still depends on the full local catalogue.

The v1 transfer took 8.44 wall-s and .453 scoped CPU-s with .054 GiB
sampled anon. Kaggle exposed 16 payload files and the manifest, with
every archive expanded below a directory named after its ZIP stem.
The downloaded manifest SHA-256 matched the original pin. Support
both the direct offline and the actual archive-expanded layout.

The first full issued-list arm (22085) finished in 305 s launcher
wall time, 602.28 CPU-s in the dedicated replay scope and 6.99 GiB
sampled peak anon. It issued all 40 lists. The mounted arm will
compare against this exact fresh-cache-order control.

Bulk private transfer prediction. Publish the complete catalogue as
the second version under the same slug, then the overlay that pins
its manifest. Require the issued-list gate, sealed package and
overlay to succeed first. The floor is the compressed payload over
the actual uplink, one small manifest download and remote file
inventory. At 30–85 GB and 2–9 MB/s, the wire term is about 55–710
wall-min. Large files in the pilot reported 4.7 MB/s including
transfer setup. Predict .05–.5 CPU-h, <.6 GiB sampled anon, one
affinity core, no GPU, and a 750-min cap including pricing variance,
Kaggle ingest and pin verification. The CLI records the actual
package size before upload.

Kaggle download verification reopened the actual expanded pilot using
the runtime loader. All 16 payload file hashes matched the pin and the
key index covered 32,768 rows. The verification took 3.03 wall-s,
.289 scoped CPU-s and .108 GiB sampled anon. The full issued-list
arm now uses the same archive-prefix layout through read-only local
links, and records the number of catalogue and fallback lookups.
[Remote verification](data/tmp/pipefast_20261120/catalogue-package-check/remote-verify.log)

Post-transport regression prediction. Run the complete focused
catalogue, cache, Kaggle assets and writer seam tests on two affinity
cores with CUDA disabled. Expect <=80 CPU-s, <=95 wall-s and
<2.5 GiB sampled anon. This covers native and expanded archive
appends, NPY shard resumption, manifest pinning and bootstrap wiring.

The broad regression run passed 71 cases and found one fixture-only
path error in the new expanded-layout corruption check. Both append
parity arms had already passed. Correct the corruption check to
modify the actual expanded path, then the four catalogue tests passed
in 58.38 wall-s, 49.26 scoped CPU-s and .941 GiB sampled anon.
Packaging now hashes each member while streaming it to ZIP.
The publisher requires a byte-identical 40-query receipt bound to
the catalogue and replay source digests. It confirms Kaggle's current
version before sending a bulk transfer and verifies version 2's
manifest and full expanded inventory before publishing the overlay.
Local package and overlay jobs are 22087 and 22088. Publisher 22091
starts after those jobs and the bound issued-list gate succeed.

