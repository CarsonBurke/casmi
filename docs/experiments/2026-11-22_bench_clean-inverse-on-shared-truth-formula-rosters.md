---
date: 2026-11-22
line: bench
arm: clean-inverse-on-shared-truth-formula-rosters
status: unknown
result: unknown
parent: 2026-11-20 — Bench confirmation roles and fit/read admission
---
### Clean inverse on shared truth-formula rosters

Roster v2 supplies the canonical representatives and raw scan lists.
Enveda has 5,355,519 candidates and 21,981,017 candidate–scan cells.
NP has 2,248,402 candidates and 14,377,581 cells. This read conditions
on the truth formula. The measured mass-window results remain a
separate retrieval read. Retain all representative rows and report
unsupported scores. Freeze the top 64 by descending W1
`joint_mean`, then ascending physical isomer row. Publish global
roster `qid` and version-stable `(pop, local, isomer_row)`.

The archived full-query reader rate of 67–112k cells/s projects
5.4–9.0 warm GPU-min before startup and write costs. Its measured
matrix lower bound for the full read is about 58 GPU-s. The bulk
host pair payload is at least 69.4 GB without graph tower buffers.
Use bounded candidate-axis parts and retain every candidate's complete
scan reduction. At 64,000 cells per block, pair tensors need at most
about .12 GB per worker before tower buffers. Start with two 384k-cell
Enveda parts to cover at least six native blocks in each. The archive
projects about 303 CPU-s and 4.5 GB of staged files for those parts,
with 6 GiB as the initial cgroup host envelope for the streaming
two-worker packer. Stage only the canary parts before examining the
measured loader and kernel gaps. GPU execution requires the terminal
clean checkpoint and the sealed reader gate. Match a single-part
reference before accepting the grouped reader's top 64.

The compact signed plan has 40 candidate-axis parts and verifies all
4,000 bags against the released answer-to-input identifier bridge.
`local` is the answer-table query ID. `input_qid` is the native reader
query ID. Both are carried alongside roster v2's `qid`. The first
Enveda pack holds 383,997 cells and 90,400 candidate rows in seven
native blocks. It occupies 1.468 GB and used 92.72 CPU-s at
2.49 GiB peak anon. The scope's 6 GiB total includes file cache.
[Signed row plan](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/plan/manifest.json) ·
[First canary pack](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/packs/0000/manifest.json)

The first GPU lease uses both prepared packs. It traces the first
part, reads the second, repeats the first unprofiled in that process
and compares the first to a separately loaded one-part reference.
The gate requires identical physical rows, score arrays and top 64.
The 123-second lease cap covers about 23 seconds of archived minimum
observed throughput on the four reads, 46 seconds for two cold
starts, and 54 seconds for tracing, pack I/O and startup variation.

Lease 22452 reached its cap after the traced, second, and warm-repeat
paths wrote signed outputs. The traced path used 18.00 s to restore the
weights and 83.99 s in the profiled score call. Unprofiled warm reads
took 7.51 and 4.31 s for the two 384k-cell parts, with a 9.72 GB
reserved peak. Traced and repeated part 0 had identical top 64 and
support. All max scores were exact. The inverse, cross, and joint mean
features changed in 1,020, 1,029, and 705 cells, with a maximum
absolute drift of 7.63e-6. The score path reduced scans with unordered
floating-point atomics. The lead retained the native reduction and
set the release gate to exact maxima and top 64, plus absolute and
relative tolerances of 1e-5 on means. [Partial parity and trace](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/canary-partial-22452/partial-comparison.json)

The trace spans 191,996 pairs with 96.65% pack-wide pair-slot occupancy.
It spent 2.79 of 4.71 s on pageable H2D, with 719.3 MB transferred.
Benchmark bounded pinned prefetch on the same sealed packs against an
isolated pageable reference. The 237-second cap covers the observed
124-second stopped run, 18 seconds for the reference restore, 51 for
its first block, and 44 for remaining blocks and variation.

The all-formula raw-mass catalogue alone has 28,186,134 rows and
149,409,907 candidate–scan cells. The workload is 4.11 times the
truth-formula count, with 79,532,616 cells on Enveda and 69,877,291 on
NP. The observed warm rates project 28–49 GPU-min before startup and
about 9–10 CPU-h of packing. Edit routes and the full panel write
provenance are still pending. Keep this read on the truth formula, and
price the separable inverse tower or weighted other-formula sampling
for catalogue cascade recall.

For the later catalogue-only recall estimate, sample approximately
10% of each query's other-formula representatives without replacement.
The signed counts are 2,067,467 sampled rows and 11,351,841 candidate–scan
cells, adding 31.2% to the truth-formula read. Preserve the physical IDs,
population, sample size and log inclusion probability in each query's
record. The exact recall definition retains 72 NP truths whose formula
falls outside the measured window as retrieval misses. A cold all-row
inverse tower would encode 22.16M distinct structures into 22.7 GB of
FP16 embeddings before any cross-head survivors. The sample's measured
projection is about 2.1–3.7 warm GPU-min, .68 CPU-h and 43 GB streamed.
Freezing the metadata alone expects under 8 CPU-s and .6 GiB anon for
8.27 MB of physical row IDs plus the query sidecar. [Window and sample counts](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/served-window-price.json)

The frozen sample contains 2,067,467 physical rows, with the expected
11,351,841 candidate–scan cells and all 4,000 query sidecars. Building
the selection used 1.08 CPU-s and .106 GiB peak anon. It prepares
the catalogue-only estimate. The lead sequences sample scoring after
the truth-formula read and before the guarded forward fit.
[Frozen sample](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/off-formula-sample/manifest.json)

The pinned retry 22454 completed its reads. Pinned and pageable scores
differed by up to .05897, including max features. Their top-64 position
agreement was .99496. Pinned repeats matched each other under the
accepted tolerance. The isolated pageable reference from 22454 matched
both preserved pageable grouped paths from 22452, with exact maxima
and top-64 order and mean drift at most 7.63e-6. Those existing artifacts
bind the passing pageable canary. [Transfer comparison](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/transfer-comparison.json) ·
[Passing canary](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/canary/manifest.json)

Reuse the two scored parts and stage the remaining 35,590,603 cells
before one pageable GPU lease over both arms. At the slower observed
51.2k cells/s, about 696 seconds cover the score calls. The forecast
adds about 20 seconds of restore and setup and 40 for part bookkeeping,
with 12% measured-route margin plus 12 seconds to cap the lease.
Plan 2.2–2.4 CPU-h and about 139 GB including the two existing packs.
Keep stage scopes at four workers and 8 GiB including file cache.

The first 1M-cell production pack used 150.53 CPU-s, including
139.59 CPU-s in four workers, and reached 3.67 GiB anon. Its native
payload is 3.73 GB. The CPU scope's elapsed 395 seconds include
idle-priority scheduling and file-backed reads. At that observed
per-cell CPU cost the remaining truth-formula workload projects
about 1.49 CPU-h. [First full-size pack](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/packs/0002/manifest.json)

The sampled scoring plan keeps 12 parts and reuses the qualified
pageable runtime. Each sampled drawing carries its own formula for
the native annotation path. Two signed score releases support the
development-only catalogue recall read. For each head, the
truth-formula outranker count is exact. The off-formula count uses
inverse inclusion probability. Hypergeometric inversion with
simultaneous coverage yields rank bounds and recall bands at 25,
500 and 1,000. Keep the per-query file behind the evaluator boundary
and report catalogue and mass-window misses explicitly. The CPU
readout expects under .03 CPU-h and 2 GiB peak anon.

Pin catalogue-plus-library provenance manifest `4f0072cc…` for the
catalogue-only recall estimate. The read joins its physical
`cat_row` truth identity, verifies the per-query off-formula
population and preserves catalogue and library origin bits.
The producer now runs four independent one-worker packs, each
at idle CPU and I/O weight 1 with a 6 GiB scope cap including file
cache. Its prior 395-second measurement used four workers inside
one pack. Measure the new aggregate capacity before setting any
overlap between the tail of staging and the single GPU lease.

On the pack filesystem, Btrfs uses `compress=zstd:3`. Thread snapshots
showed one dominant worker TID and 32 of 34 threads asleep. Workers
were observed in folio and Btrfs wait states. The sampled processes
had read 11.6–57.6 GB physically and written .24–3.12 GB. The packer
hashes its outgoing bytes and has no block fsync. The earlier inverse
spool used COW and did sync its LZ4 writes. Apply NOCOW to each fresh
empty native pack directory on Btrfs, preserve existing payloads and
record the filesystem mode per part. Check the observed rate before
attributing the read amplification or elapsed cost to output COW.

An offset census of the 999,998-cell part 13 counts 229 MB of record
payload across its 16 blocks. The three sparse fingerprint and graph
arrays occupy 2.27 GB of 4 KiB pages, or 3.29/7.93 GB when coalesced
across 16/64 KiB gaps. Three similar in-flight scopes showed up to
64 GB of worker reads and 6.3–8.2M pages scanned in direct reclaim.
The first NOCOW worker had already incurred substantial input reads
before writing its first block. For fresh catalogue packs, apply
`casmi.cache.random_access` to the three record maps and measure
worker bytes. Preserve the same offsets, row order and native
payload. The analytic I/O floor is 229 MB of records or 2.27 GB
for page-aligned demand reads before filesystem compression and
cross-block reuse. Expect a material decrease from 36–64 GB per
million cells. Above roughly 6.8 GB, measure a storage-ordered gather
with output row order restored. Keep the four existing CPU workers
and 6 GiB per-scope cap. No additional GPU work or duplicate pack.

Part 20's worker crossed about 6.8 GB of physical reads during its
fifth of 16 blocks, with four complete blocks. The three live sparse
mappings had the random access flag. Apply the storage-ordered gather
on fresh parts. Compact each fingerprint and graph store by sorted row
for the current block, run the original collator on that local view
and restore the original candidate and block identifiers. Fragment
matching and tower collation reuse the block's graph records. Check
byte-exact native tensors, including aliases, mixed formulas, empty
fingerprints and alternatives. Expect the same 229 MB per million
cells of required records. The compact scratch adds at most one
block's records, indices and gather intermediates to resident memory.
Continue under the same scope limits and compare worker reads plus
per-block collation and write time.

The random-access-only part 20 used 78.65 scoped CPU-s, peaked at
1.75 GiB anon and took 997 s. Its worker read 11.60 GB and wrote
3.76 GB, close to the planned native output size. The first three
compact packs (23–25) had 213,054–384,000 cells, 6.60–13.08 GB
of worker reads per million cells, 25.27–37.62 scoped CPU-s and
1.65–1.73 GiB anon. These parts differ in size and chemistry from
part 20. Measure the full-size compact packs before assigning a
rate improvement. [Random-access-only pack](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/packs/0020/manifest.json) ·
[Compact pack](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/packs/0024/manifest.json)

Host-wide pressure led to a tighter budget. The live pack scopes and
new pack launches use a 4 GiB cap and zero swap. The native block's
wire tensors take about .24 GB plus the current selected records and
offsets. Earlier peaks up to 6 GiB included mapped pages; the new
compact pack anon peak remains below 1.74 GiB. Guarded GPU reads and
the forward fit launch with the same 4 GiB host ceiling. The forward
CPU optimizer/resume proof peaked at .824 GiB anon. The GPU fit still
has to measure its host working set with the production loader and
optimizer state.

Full-size compact parts 22 and 26–28 read 4.42–8.80 GB per
million cells and used 41.17–67.91 scoped CPU-s with 1.74–1.78 GiB
anon. Part 22 wrote 3.88 GB and spent 597.67 s in collation and
8.35 s in serialization, out of 706 scoped seconds. Host load and
roster composition vary across parts. [First full-size compact pack](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/packs/0022/manifest.json)

Job 22470 reproduced the earlier cross-process drift on the first
two blocks with either pageable or pinned inputs. In that process,
the staged tensors and tower outputs were byte-exact across transfer
modes. Add a full part-zero pageable check to the front of each bulk
lease, using that lease's native reader and comparing with the signed
standalone reference. Price another 384k cells, about 8 warm GPU-s
plus its Parquet write. The check uses exact maxima and top64, and
1e-5 absolute and relative tolerances for means. Always complete
scoring if the comparison fails, retain packs and row scores, and
withhold release. Record batch composition and cumulative host I/O
in each part receipt. [Transfer isolation](data/tmp/gpufast_20261120/signed-closures/pin-isolation.json)

Bulk job 22483 reproduced .0589733 maximum drift on full part zero,
its first scoring call in a fresh pageable process. All physical rows
and score support match. The 17,758 changed cells alter four top64
positions across two queries. Both are adjacent swaps, with reference
gaps .017765 and .003475. Top64 membership is identical. The signed
pack, weights, scorer and runtime match the archive. Both cache path
spellings resolve to the same files, Inductor normalizes its path and
Triton excludes the path variables from its invalidating environment.
The cause remains open. Compilation/autotune or accumulation choices
are possible. An independent FP32 composition test found exact graph
and spectrum agreement and pair-tile drift under 6e-6.

The reviewed cross-run BF16 gate preserves exact input support and
top64 membership. It permits adjacent swaps inside the BF16 score
tolerance and checks each finite score using 2% of component scale
plus .0078125. For joint means the scale is the sum of the two absolute
reference component means. For joint maxima it is the sum of the two
component mean/max magnitude envelopes. Every admission cell passes,
including scores near cancellation. Keep the strict admission failure
and the reviewed acceptance in the release evidence.
[Production admission](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/leases/0002-0039.admission/manifest.json)

Job 22483 completed all 35,590,603 new score cells and the admission
in 644.51 leased GPU-s. Scoring occupied 610.81 s across parts. It
used 347.10 scoped CPU-s, peaked at 1.95 GiB anon and reserved
9.41 GiB on device. The native wire payload was 128.39 GB. By the last
part receipt, the NVMe logged 90.74 GB of physical reads and .336 GB
of physical writes. The read includes mmap page reuse and compressed
extents. The CPU publisher consumes the existing score parts after
the signed review, with no new GPU scoring. [Qualified lease review](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/leases/0002-0039.json)

All 40 truth-formula packs used 3,060.37 scoped CPU-s, including both
canaries, and 129.86 GB of native payload. Peak anon was 3.68 GiB in
an early four-worker single-pack scope. The 18 storage-ordered packs
covered 15.59M cells and their workers read 94.75 GB physically and
wrote 51.44 GB.

The 10% other-formula draw published 2,067,467 rows across the two
arms and 11,351,841 score cells. Its preparation used 900.96 CPU-s,
2.22 GiB peak anon, and 39.02 GB native wire. Pack workers read
100.45 GB and wrote 39.02 GB. Job 22490 scored the draw and its admission
in 189.48 leased GPU-s, with 130.52 host CPU-s, 1.97 GiB peak anon and
9.33 GiB device reserve. The 40.48 GB logical GPU-read payload used
53.51 GB of physical NVMe reads and .10 GB of writes through the final
part receipt. Its strict admission drift was .08554, with exact top64
membership and three adjacent swaps. The reviewed component-scale
gate passed every supported score. [Sample lease](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/off-formula-score/leases/0000-0011.json)

The development-only catalogue estimate covered 1,550 Enveda queries
and 1,488 NP queries. Joint-mean recall at 500 was .9961 [.9961, .9968]
and .9483 [.9409, .9543]. The NP denominator includes 49 truths
outside the raw mass window, with 1,411 estimated top-500 hits among
1,439 reachable truths. At 1,000, the estimates were .9974 [.9974,
.9974] and .9583 [.9550, .9597]. The simultaneous intervals at 25 are
too wide for a conclusion. The recall read used 5.39 CPU-s and .65 GiB
peak anon. [Development recall](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/catalogue-recall-dev/manifest.json)

The first guarded F lease hit the 4 GiB host cap before its first
update, with a durable step-zero checkpoint. The OOM report recorded
.97 GiB trainer anon and 2.07 GiB shared batch storage at kill. The
native loader had eight workers and a four-batch prefetch factor.
Profile four real native fit batches and two native selection batches
in a one-process streaming CPU scope. The minimum is one collation
and one live output per selected batch. Expect 10–90 CPU-s including
initialization, 0 GPU-s and under 2.5 GiB anon. Use the measured batch
bytes and CPU demand with the prior 60.6–61.2 ms resident update price
to size the workers and host ceiling. Preserve the sampler and step-zero
state. [Native F timing](data/tmp/gpufast_20261120/forward-baseline-trace.txt)

The native CPU profile used 25.14 CPU-s and .93 GiB anon. All six
selected buffers were 81,386,624 bytes. The three steady full fit
batches cost 2.40–2.56 CPU-s each. At 61 ms per resident update, the
current collation would need around 40 dedicated CPU cores to saturate
one GPU, with 5.4–5.8 CPU-h across 8,100 planned batches. Job 22494
used 48.86 leased GPU-s and kept the step-zero checkpoint.
[Native batch profile](data/tmp/bench_20261120/refit/whole-source-v2/forward-loader-byte-profile.json)

Build the resident representation once from the signed forward rows.
The offset census counts 247,433 owners, 1,665,885 acquisitions,
6.919 GB of raw molecule values, .162 GB of atom pair codes and
1.377 GB of selected peak values. Upload just these records, offsets
and acquisition conditions. The whole store should occupy about
8.6 GB on device, against 659 GB of native padded input traffic across
the nominal fit schedule. The native 13.9 GiB device working-set
estimate leaves roughly 10 GiB for expansion workspace and compile.
Verify this headroom on a production-shape timed fit batch before
starting the optimizer. Preserve native placement, formula order,
fragment-pair order, mass-ordered edges and split progress. CPU compact
preparation expects .06–.25 CPU-h and under 1.5 GiB anon. It reads the
selected records and writes about 8.6 GB once. Its 3 GiB scope cap
includes file cache. [Compact byte census](data/tmp/bench_20261120/refit/whole-source-v2/forward-compact-byte-census.json)

For resident admission, preserve two native fit batches and two native
selection batches with their real order, including final partial and
repeated-owner cases. Expect 25–65 CPU-s and under 1.5 GiB anon in CPU
preparation, against one native collation per captured batch. Verify
each production-shape device field with exact integer equality and
an absolute float tolerance of 1e-7. Check hit and edge overflow and
measure reserved memory with the normal optimizer and EMA active.
Time 15 steady paired resident collation and optimizer updates after
warmup. At .061 s per update, the 20 timed updates require at least
1.2 GPU-s plus collation and about .5 s for initial PCIe input traffic.
Expect 100–370 leased seconds including cold compilation and restore.
Use a 450 s cap and 4 GiB host scope. The fit resumes only after
an exact scope-bound admission.

Compact preparation wrote 8,624,501,272 bytes in 57.83 CPU-s with
.99 GiB peak anon. The independent content check used 10.72 CPU-s
and .44 GiB anon and sealed all 32 files. Native reference preparation
formed the four full-shape batches in 27.47 CPU-s and 1.07 GiB anon.
The compiled CPU fixture preserved native placement and edge order
with an unsorted formula table and repeated owner slots. AOT tracing
required explicit dense strides for the native matching gather and
flat-buffer writes outside the compiled expansion.
[Native reference](data/tmp/bench_20261120/refit/whole-source-v2/forward-resident-reference/manifest.json)

Admission 22499 used 75.18 leased GPU-s. Device upload took 20.03 s
and all four native batches matched, with zero edge or hit overflows.
The timed optimizer setup then passed an iterator where EMA requires
a parameter list. Correct that setup and rerun the same proof with the
warmed expansion cache. The previous occupied time plus the native
trainer's measured cold compilation and capture allowance supports a
225 s cap. The qualified data and original step-zero checkpoint are
unchanged. [First admission evidence](data/tmp/bench_20261120/refit/whole-source-v2/forward-resident-admission-22499.json)

The existing-score present-truth control reports clean standalone
truth-formula RR@25 .83776 and top1 1,155/1,550 on Enveda dev, and
.50795 with 546/1,488 on NP dev. The step-4805 checkpoint's selection
MRR is .77795 on per-spectrum sampled same-formula decoys, giving
descriptive ratios 1.077 and .653. The signed report includes the
pre-guard measured-neighbor bins and the exposed .510 control.
[Present-truth control](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/present-truth-dev.json)

As the independent key fill closes, project the signed cache into
the 12,108,031 physical historical C2 rows. The output needs
217,944,558 data bytes across the UInt32 ordinals and 14-byte keys.
Use the existing DuckDB 768 MB spill budget and two threads under a
3 GiB idle CPU scope. Predict 90–450 CPU-s and under 1.5 GiB anon.
The projection reads the literal cache and sparse witnesses once and
requires zero new chemistry calculations.

The existing projector first stopped at a source receipt and then
exhausted its internal DuckDB memory on the global literal aggregation
under the correctly restored source. Keep the 768 MB DuckDB budget
and the 3 GiB scope. Stream literal and physical input into 32 hash
partitions once, resolve oldest exact literals and sparse witnesses
inside each partition, and scatter to the signed ordering of physical
rows. This reads about 718 MB of compressed literal records plus
the signed worklist and uses scratch for the bucketed Parquets.

The two resumed fill scopes spent 15.42 CPU-h, completed all 125
worklist groups and added 7,929,378 literal cache entries. The first
bounded projection took 73.87 CPU-s and .84 GiB anon. A second
projection verified all 125 journals, bound the 301 cache part
digests, and reproduced both output arrays byte for byte. It took
95.69 CPU-s and .87 GiB anon, with 7.17 GB physical reads and 3.32 GB
writes. The immutable projection addresses 12,108,031 historical
rows and records 24 resolved nulls. [Projection receipt](data/bench/full_c2_keys/v1/binding.json)

Prepare analogue hits for the whole-source W1 donor freeze while
forward admission waits for the device. The earlier guarded search
took 547.53 CPU-s over 3,288 scans. Expect 450–650 CPU-s for the
new 3,081 scans, with .7 GiB anon from the shared mmap and two
workers. The minimum is one indexed comparison per retained donor
scan against the whole-source-masked reference. Use a 3 GiB idle
CPU scope with no swap.
The refreshed masked reference returned 34,075 hits over 1,370 bags
in 648.12 CPU-s with .66 GiB peak anon. [Donor analogues](data/tmp/bench_20261120/refit/whole-source-v2/rank/donor-analogs/manifest.json)

Count the whole-source donor base in physical score parts before
packing cross-head inputs. Its prior census predicts 39.27M
candidate–scan pairs in ten parts at 4M pairs each. The minimum
is a sequential read of the roster qid and donor bag widths.
Expect 4–15 CPU-s and under .65 GiB anon. The plan binds the
physical pool and bag table and submits no GPU work.
The plan confirmed all 39,267,674 pairs in ten parts for 1.51 CPU-s
and .31 GiB peak anon. [Donor plan](data/tmp/bench_20261120/refit/whole-source-v2/batch-work/base/plan/manifest.json)

Resident admission 22506 passed all four native batch comparisons
with zero edge and hit overflows. Its 15 warm timed updates gave
10.24 ms collation, 60.55 ms update and 74.97 ms wall. Peak
CUDA reservation was 23.18/31.38 GiB with 8.20 GiB headroom.
The new proof used 163.29 leased GPU-s and 2.65 GiB peak host anon.
The initial migration preserved the original model, EMA, optimizer,
RNG and step-zero counters. Keep the admitted serial resident path
for this fit. A separate stream can hide at most 83 GPU-s of
collation across 8,100 nominal updates, while a new exact admission
would cost another production-shaped train-and-selection proof.
[Admission](data/bench/guarded-forward-compact-v1/admission.json) ·
[Initial migration](runs/forward/guarded-wfsr-tuebingen-v2-resident/initial-migration.json)

Prioritize the NP-series development role for the clean W1 stack.
The signed native ID bridge selects all 1,488 NP development bags
across the full arm and 128 bags with 606 acquisitions in the first
native tranche. Those first 128 are all development because earlier
pilot families were assigned there. Use the first tranche for native
pack and ranker admission. Use the full development role for the
transfer estimate. The initial CPU retrieval reads the same query
masses once against the catalogue and the new masked reference,
then merges the existing formula-window edits. The exposed retrieval
for the same 128 inputs took 119.68 CPU-s and 1.45 GiB peak anon.
Expect 90–180 CPU-s and under 1.7 GiB anon, scoped at 4 GiB idle
with two workers. Record rows and candidate–acquisition pairs before
pricing scores.
The NP tranche retained 1,416,941 physical rows and 6,812,564
candidate–acquisition pairs. CPU retrieval used 69.43 CPU-s and
1.68 GiB peak anon. The same raw acquisition bags are signed for
both replay stages. [NP development preparation](data/tmp/bench_20261120/refit/whole-source-v2/np-series/dev-00000-00128/prepare/complete.json)

Build the first 4M-pair clean base-donor input part on CPU while the
qualified F fit runs. Use the sealed inverse source, cache-ordered
compact native inputs and the already signed analogue hits. The
earlier first donor part took 216.96 CPU-s for packing and 9.53
CPU-s for masked features. The measured catalogue route used
3,060 CPU-s for 36.36M pairs and 7.60M physical candidates. The
donor pool has fewer acquisitions per row. Expect 210–550 CPU-s,
under 3.2 GiB peak anon for two native pack workers and roughly
18–24 GB of wire scratch. The minimum is one compact decode per
selected block record and one layout for each pair. The work submits
no GPU jobs.
The masked features published. The two-worker pack hit the 4 GiB
scope cap with 1.57 GiB anon in the killed worker and 13 GiB of
unsealed scratch already laid out. Reuse the signed masked features
and pack with one worker at the same limit. Expect one live native
block per worker plus the immutable parent selection and mmap index,
about 2.6 GiB anon at peak. The needed physical records and outputs
are unchanged.

The one-worker donor pack published 1,783,065 candidates in 109
native blocks, with exactly 4,000,000 pairs. It used 297.70 CPU-s,
3.23 GiB peak anon and 21.58 GB of writes. The worker's 2.19 GiB RSS
plus the parent roster and index arrays explains why the 2.6 GiB
estimate was low. Keep one worker at this part size. The signed
plan, reference features and native wire payload are ready.
[First clean donor pack](data/tmp/bench_20261120/refit/whole-source-v2/batch-work/base/packs/0000/manifest.json)

Prepare the next two whole-source base-donor parts while the
forward matcher waits for re-admission. Reuse the same signed
plan and the completed first part. Use one native pack worker
in each sequential 4 GiB scope. Expect 470–760 CPU-s and
about 42–45 GB of additional scratch, with 3.3 GiB peak anon.
The minimum is one compact-cache decode and one native pair
layout per request. These scopes produce CPU inputs only.

Production forward job 22511 reached the second guarded validation
and checkpointed at step 271 on requested pause. The trainer's
log reports 1.92 updates/s at step 200 using a fixed numerator of
100. Its timer reset after validation at step 135, so the 52.17 s
span covers 65 updates at 803 ms per update. Six fallbacks occurred
between steps 101 and 200, and 13 in the first 200 updates.
A 75-s utilization sample spanning warm updates and one validation
averaged 7.72%, with median 1% and 68 samples below 10%.
The lease used 295.72 GPU-s, 163.20 host CPU-s, 2.80 GiB peak host
anon and 73.23 GB of physical reads. The 75-ms four-batch admission
missed the windows wider than four raw rows. The active checkpoint
preserves optimiser, EMA, RNG, and both validation outcomes.
[Pause receipt](runs/forward/guarded-wfsr-tuebingen-v2-resident/leases/001.json) ·
[Utilization sample](data/tmp/bench_20261120/refit/whole-source-v2/forward-resident-leases/fit-001-gpu-warm.csv)

Census the exact raw windows for three native fit epochs and all
selection batches, without training. Measure total raw candidates,
widest individual windows, and the overflow tail. The minimum is
one device reconstruction and two ordered boundary searches per
real peak and ion item. The admitted 10.24-ms full collator puts
the compute for roughly 817 batches below nine GPU-s before host
startup. Expect 45–150 leased seconds including one compile, input
upload, and sampler CPU work. Use a 185-s limit with 4 GiB host
and no swap. Select the re-admission native references from actual
wide windows.

The width census does not require device collation. Cancel 22514
before admission. Sort each compact neutral-mass slice once, then
walk the lower and upper widened boundaries over the existing
m/z-ordered peaks for each ion column and selected acquisition.
Preserve the original spectrum-stride arithmetic and raw window
inclusivity. The CPU minimum is one monotone pass over each relevant
mass and peak range. Expect 60–300 CPU-s and under 1.5 GiB anon
on one worker, with only compact formula and acquisition fields
faulted in. Use a 3 GiB idle scope.

The CPU census counted 817 logical batches in 147.57 CPU-s,
1.48 GiB peak anon and 6.57 GB physical reads. It reproduces
the first two fallback counters exactly at 7 and 13. Samples
for epochs 0, 1 and 29 each contain 270 batches, with 20, 22
and 19 wide batches. None of the seven selection batches exceeds
four rows per window. The maximum is 1,214,878 raw rows in fit
epoch 0 batch 55, with widest window six and 82 rows past the old
four-row truncation. Bind a packed capacity of 1,572,864 rows,
including the 25% margin rounded to 65,536. Prepare native references
for that batch and a distinct overflow case, together with the
ordinary fit and selection controls.
[CPU census](data/tmp/bench_20261120/refit/whole-source-v2/forward-window-census.json)

Meter the first 271 steps' old CPU fallbacks in schedule order using
the native collator and the same source stores. Read separate
cgroup deltas for every native batch to isolate the possible origin
of the 73.23 GB old-lease read volume. The repeated-process cache
state differs, so treat physical bytes as measured evidence by phase.
Expect 55–115 CPU-s from 2.40–2.56 CPU-s per native batch and under
1.7 GiB peak anon. Use a 3 GiB idle CPU scope with no swap.
The 21 original native fallback calls alone read 76.59 GB in the
replay, with median 3.27 GB and maximum 9.36 GB per batch. Input
and sampler setup read .85 GB before the first fallback. The
selection and matcher census found no selection fallback. This
reproduces the old lease's overall I/O scale from the original
CPU collator over scattered corpus records. The old process's
aggregate 73.23 GB cannot be divided exactly using a new cache state.
Six signed references and all metering took 98.01 CPU-s and
1.04 GiB peak anon. [Native fallback I/O](data/tmp/bench_20261120/refit/whole-source-v2/forward-resident-overflow-reference/native-io-replay.json)

Qualify the packed matcher against six native fit or selection
shapes, including two measured wide batches. Independently count
the widest batch's old overflow on device and compare the exact
discrete and 1e-7-tolerant floating fields. Time 15 steady updates
from a clone of the step-271 checkpoint with the real optimizer
and EMA, and run the selection graph. The old admission took
163.29 leased GPU-s with 8.62 GB resident inputs. The new matcher
compacts 50.80M padded candidate slots to 1.57M raw slots plus
the 12.70M-window prefix. Expect 95–210 GPU-s including a fresh
matcher compile, with about 1.6 GPU-s for the timed updates
and the same compact upload. Use a 240-s lease and a 4 GiB host
scope with no swap. Meter the upload separately.

On the NP development arm, report all 1,488 bags and the 1,439
inside the signed nominal 10 ppm precursor window. The standalone
truth-formula inverse reaches .50795/.51116 RR@25 and
546/1,488 versus 532/1,439 top-one. The same rows and scores
supply both denominators. The new read includes the chemistry
bands and selection ratios for both scopes.
[NP window comparison](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/present-truth-dev-window.json)

Use the corrected Enveda-like composition estimate .14 [.08, .23].
With .83776 Enveda RR@25, the clean truth-formula weighted
proxies are .55412 (all NP dev) and .55688 (in-window NP dev).
Varying only that weight yields .53433–.58381 and .53728–.58628.
These are summaries of the two controlled arms. Their scale
differs from the selected .77795 per-spectrum sampled-decoy MRR.
[Proxy mixture](data/tmp/bench_20261120/refit/whole-source-v2/held-catalogue-inverse/present-truth-dev-proxy-mixture.json)

Packed CUDA admission 22522 passed all six native comparisons.
Both width-six cases matched the native discrete fields and floating
fields within 1e-7, with zero raw or edge overflow. The device
independently counted 1,214,878 raw rows and 76 former overflow windows
in the worst case. The timed clone measured 5.21 ms collation,
61.44 ms model update and 70.74 ms wall. Peak reservation was
21.78 GiB on the 31.38 GiB device. The proof used 81.96 leased GPU-s
and 2.53 GiB peak host anon. The compact 8.61 GB logical upload
read 3.02 GB from disk, out of 5.05 GB physical reads across admission.
Resume from step 271 with the selected step-270 checkpoint intact.
[Packed admission](data/bench/guarded-forward-compact-v1/admission.json) ·
[Resume migration](runs/forward/guarded-wfsr-tuebingen-v2-packed/resume-migration.json)

Audit formula overlap after the active key, scaffold and scan
veto using the writer pack's physical ROLE_TRAIN rows. The minimum
is one pass over the projected scan and owner columns followed by
one count per retained owner. Expect 3–25 CPU-s, zero GPU-s and
under .65 GiB anon. This uses the existing signed guard and panel
membership, with no structure parsing or new model reads.
The active guard removes 173,278 of 1,863,357 ROLE_TRAIN scans
(9.30%), leaving 1,690,079. Expanding that exact mask to every
panel formula would remove another 281,279 scans. Shared formulas
cover 1,427/1,550 Enveda dev and 754/1,488 NP dev (733/1,439
in-window). Shared formula rosters are much wider on both arms.
The recorded clean inverse and prior RR are lower on shared
formulas in these descriptive strata.
[Cost and stratum manifest](data/bench/series-guard/formula-overlap-v1/manifest.json) ·
[Existing paired roster scores](data/bench/series-guard/formula-overlap-v1/existing-scores.json)

