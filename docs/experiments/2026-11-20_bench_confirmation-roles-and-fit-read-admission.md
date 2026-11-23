---
date: 2026-11-20
line: bench
arm: confirmation-roles-and-fit-read-admission
status: unknown
result: unknown
---
## 2026-11-20 — Bench confirmation roles and fit/read admission

The random holdback assigns whole chemistry and acquisition families.
It reserves 900 families (450 Enveda bags and 512 NP bags), and assigns
2,909 development families to five folds. None of the 256 pilot-linked
families entered the reserve. The signed role manifest records the
pre-reservation dc2 reads. Membership and randomness are private
evaluator inputs. The reserve will supply aggregate comparisons after
the design is frozen. [Confirmation registry](docs/data.md#candidate-scorer-bench)

A blind census counts drawing–scan work by the width of each signed
known-formula window and its native acquisitions. The minimum to
count is one pass over both arm memberships and acquisition metadata.
In .681 CPU-s and .082 GiB peak anon it counted 7.632M disjoint
drawings across 23,873 scans, 36.520M drawing–scan cells and 30.986M
conservative exact forward-condition cells. At cap 500 the paired
counts are 7.082M and 5.517M. No exact condition repeats on Enveda at
that cap, while 47% of NP conditions can reuse emitters. Every observed
scan still needs its candidate match. The predictor's formula hypotheses
and written roster are outside these denominators. [Blind work receipt](data/tmp/bench_20261120/series-work-v1.json)

Archive replay and native matrix counts price every planned fit and
read in the one-fit benchmark. Measured prices still exceed the
roughly one-hour target. Native read shapes
and model-preserving optimizations still need verification. No new
bench leases ran. The inverse and NP guided commands are held before
their first attempts. Both also need removal of their reduced GPU
scope CPU weight. New launchers use GPU host nice 10 with default CPU weight
and CPU-only priority nice 19. [Admission table](docs/bench-crossfit.md#gpu-admission-and-the-one-hour-target)

The next clean fits add the external whole-source guard. Its rules are
exact source metric keys, measured direct Morgan r2/2048 similarity
of at least .70, and explicit physical copy rows. The earlier roughly
130,000-scan overlap counted all same-formula owners. Measure the new
veto after the original series and Zenodo filters before signing it.
The 1,161 formula strings support alias and composition lookup for
exact keys. Only the separate Zenodo policy excludes by formula.
[External source and lineage audits](docs/bench.md#independent-cross-domain-arm)

Inverse preparation will check one signed owner and acquisition
projection, then inspect the reachable slices of the three negative
tables (2.36M, 4.32M and 8.55M total physical rows). The previous
scaffold classifications can be reused because neither training nor
selection reach expands. The remaining work is formula/owner scanning,
exact candidate-key lookup and durable mask writes. Predict 50–160
CPU-s on two workers up to 2.5 GiB anon. A CPU proof on the new inputs
covers a real native update, selection and checkpoint resume. Predict
20–55 CPU-s up to 2.5 GiB anon. No GPU is needed for either action.

The signed overlay adds 622 non-source measured analogue keys to
1,289 direct keys and 8,989 explicit copy rows. It excludes 80,731
additional corpus scans relative to the previous series guard. The
additional writer role-1 veto is 58,417, for a combined 231,695 of
1,863,357. Building and pricing the exact mask used 6.60 CPU-s and
.357 GiB peak anon. [Signed overlay](data/bench/series-guard/wfsr-tuebingen-v2/manifest.json)

Forward preparation retains 1,652,403 fit and 13,482 selection
scans, down by 61,490 and 1,332. These populations intersect neither
the overlay's held keys and physical copies nor the Zenodo key or
formula embargo. They retain 77,322 fit and 1,002 selection scans
whose formulas alone match WFSR or Tübingen. Native CPU preparation
used 5.46 CPU-s and .664 GiB anon. The reduced-width CPU fixture
updated, selected, wrote its checkpoint and resumed on real guarded
inputs in 5.80 CPU-s and .824 GiB anon. No production lease was
submitted. [Staged F](data/tmp/bench_20261120/guarded-forward-wfsr-tuebingen-v2/manifest.json) ·
[Population audit](data/tmp/bench_20261120/guarded-forward-wfsr-tuebingen-v2-populations.json) ·
[Resume proof](data/tmp/bench_20261120/guarded-forward-wfsr-tuebingen-v2-cpu-proof/proof.json)

Inverse preparation reused the earlier typed scaffold exclusions,
verified that every reachable split remained a subset, and wrote
the extended key and copy masks. It resolved 1,195,040 candidate
literals through the shared key cache and computed 1,015 misses.
Preparation used 59.22 CPU-s and .685 GiB peak anon. A shared
metric-key lock accounted for most of the elapsed wait. The native
fit now has 1,645,248 scans across 246,228 owners and 6,727 planned
updates. Running the same final-query shortcut only in training
preserves the original full-query validation and serving shape.
The real CPU fixture trained, wrote the selected and resumable
weights, and restored the exact next batch in 38.39 CPU-s and
2.098 GiB peak anon. [Sealed inverse inputs](data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared-training-only/manifest.json) ·
[Native CPU proof](data/tmp/bench_20261120/refit/whole-source-v2/inverse-cpu-proof/manifest.json)

The lead admitted the expanded-guard inverse fit. Its 6,727 planned
updates imply 19.11 resident GPU-min at the earlier 170.46 ms matched
control. The earlier useful-matrix rate implies about 4.11 GPU-min,
before mandatory transfers, reductions, validation and writes. The new
guard changes packing, so measure actual update time and startup/validation
on the first slice. Allow up to 30 cumulative leased GPU-min including
cold setup and EMA validation, with each slice capped at 15. The recipe
checkpoints every four minutes and uses persistent Inductor, Triton and
Numba directories. The fit uses one concurrent lease because the earlier
native allocation peak was 14.05 GB. Priority is 3. Held scoring remains
gated on GpuFast's replay closures. [Admission evidence](docs/bench-crossfit.md#gpu-admission-and-the-one-hour-target)

Job 22426 replaced the obsolete held command. It started at priority 3
with default cgroup CPU weight 100 and all monitored trainer threads at
nice 10. The native selector has 13,444 eligible scans. The first
durable checkpoint reached step 74 during cold setup and warmup. Live
allocation reached at least 15,566 MiB, supporting the one-lease limit.
[Lease receipt](data/tmp/bench_20261120/refit/whole-source-v2/inverse-leases/01.json)

The clean W1 donor build retained 17,489,089 physical draws across
1,369 populated bags and 39,267,674 candidate–acquisition pairs. It
removed 509 protected rows and one unresolved row, and kept every
positive. The packed topology and skeleton guard screened 5,483,755
drawings and the shared key cache needed 683 new typed entries. The
build used 158.03 CPU-s. A transient 5.93 GiB anon peak exceeded its
2.6 GiB forecast. The bounded follow-up verification used 38.87 CPU-s
and 2.03 GiB, and verified every surviving physical row and its order
after reference masking. The updated builder writes bounded batches
and narrows the audit join. The first signed base is usable for future
admitted reads. [Donor base](data/tmp/bench_20261120/refit/whole-source-v2/rank/base/manifest.json) ·
[Order and feature verification](data/tmp/bench_20261120/refit/whole-source-v2/rank/base-verification.json)

Inverse job 22426 was stopped after **531.825 leased GPU-s** with a
durable checkpoint at **step 239**. The second 100 updates took 138.2 s
(.723/s), against the earlier .17046 s resident-step control. The
trainer often waited on its single collation worker with the GPU idle
between updates. Preparation had coupled CPU-audit workers to native
GPU data-loader workers. Correct that coupling while preserving the
per-batch random streams, tensor values, guard and optimizer cursor.
Restore the signed data and checkpoint binding before admitting a
replacement. [Checkpoint recovery](data/tmp/bench_20261120/refit/whole-source-v2/inverse-leases/01-recovery.json)

The CPU qualification uses the same production-shaped `DataLoader`
and samples beginning at checkpoint step 239. Compare several hundred
actual deliveries and full buffer hashes across worker counts before
another lease. The buffer is 81.62 MB per batch. Eight direct native
batches averaged .709 CPU-s including planning. Repeated fragment
enumeration, dense atom-mask expansion and fragment scatter account
for most pack work. Width one also showed high kernel time and file
refaults under concurrent host load. Benchmark random-access advice
on the same signed maps. Write sparse matched bits directly into the
zeroed output and broadcast identical formulas. Both changes preserve
the CPU buffer format, checkpoint shape and original model inputs.

The online feeder profiles delivered .368 and .967 batches/s with one
and two native workers. Random-only mapping advice reduced file reads
and delivered .200/s. The sparse pack plus selected-span prefetch
delivered .673/s with two workers, with exact byte parity on all six
sampled full buffers. Host conditions varied during the comparisons.
The optimized collation and changed loader width passed a CPU update,
selection write and restore in 44.99 CPU-s and 1.972 GiB anon. The
resident target is 5.87 batches/s. [Native baseline](data/tmp/bench_20261120/refit/whole-source-v2/inverse-loader-profile-v1/manifest.json) ·
[Random advice](data/tmp/bench_20261120/refit/whole-source-v2/inverse-loader-madv-random-v1/manifest.json) ·
[Combined feeder](data/tmp/bench_20261120/refit/whole-source-v2/inverse-loader-combined-v1/manifest.json) ·
[CPU restore](data/tmp/bench_20261120/refit/whole-source-v2/inverse-loader-cpu-proof/manifest.json)

Two lossless LZ4 rounds shrank 81.62 MB buffers to about 5.75 MB.
The qualification stage published 192 separate native updates beginning
at the durable cursor. It matches all 16 full-byte controls and covers
1.112 GB. Production used 145.04 CPU-s and 2.142 GiB anon. The warm
producer price for all 6,488 remaining updates is about 65 CPU-min
plus setup and final checks, and about 37.6 GB staged. Replay at .17046 s
per update reads 34 MB/s compressed and moves 479 MB/s decoded.
Two multiprocessing decoder workers delivered 4.99 batches/s with
22 target-window overruns and 1.76 GB of cgroup swap writes. Test two
bounded decoding threads in the trainer process to avoid the shared
memory copy. The bulk stage appends signed parts in fit order while
CPU replay qualifies the reader. [First staged part](data/tmp/bench_20261120/refit/whole-source-v2/inverse-staged-239-431-v1/manifest.json) ·
[Process loader delivery](data/tmp/bench_20261120/refit/whole-source-v2/inverse-staged-paced-v1/manifest.json)

Two decoder threads delivered **5.886 batches/s** with zero missed
resident update windows at .17046 s, a .057 ms median next-buffer wait,
and .507 ms at p95. All 16 full-buffer controls matched. The CPU replay
read 1.017 GB and wrote .711 GB to swap during the measured interval.
The GPU lease still has to measure device and resident host throughput
together. It was submitted from the durable step 239 under P3, cap 1,
with 1,216 signed updates through step 1455 already available. The
remaining device-step projection is 18.43 GPU-min based on the resident
profile. The 28 leased min forecast adds validation, warmup, checkpoint
writes, and a pause if the producer falls behind. [Thread reader delivery](data/tmp/bench_20261120/refit/whole-source-v2/inverse-staged-threaded-paced-v1/workers-2.json) ·
[Published prefix](data/tmp/bench_20261120/refit/whole-source-v2/inverse-spool-v1/snapshots/00001455.json) ·
[Staged lease](data/tmp/bench_20261120/refit/whole-source-v2/inverse-staged-leases/01.json)

Lease 22441 resumed at 239 and paused durably at 1921 after 716.29
leased seconds. Six consecutive full steady windows delivered
5.62–6.09 updates/s with a 6.08 median. The first selection, around
230 wall seconds for raw and EMA, is now the bottleneck. EMA won the
first internal selection with `val_mrr` .7060 against .6890 raw.

The native isomer selection is fixed across epochs and weight choices.
Stage the exact full-shape batches once on CPU, sign the candidate and
packing plan, and verify decoded bytes at 16 positions. Selection
averages about 77 same-formula and 25 hard decoys per spectrum before
other-formula candidates. With up to 13,444 scans and 4,096 occupied
slots per batch, the number of buffers is of order several hundred.
At .48–.71 CPU-s each plus setup and persistence, budget 3–7 CPU-min
and 2–4 GiB peak anon with two workers. The lower bound is one
collation, lossless encode and write per native batch. Expect roughly
1–3 GB compressed and one read/decode per batch at each inference
pass. Candidate assignments and the metric remain those of the
native selection.

The full training spool contains all 6,488 remaining updates in 14
immutable parts. It occupies 37.53 GB and took 57.19 CPU-min at
3.09 GiB peak anon. The native selection actually uses 2,544 spectra
after its fixed per-structure cap and 301,031 candidate rows, with
83 full-shape batches. Its independent cache is .314 GB and used
101.18 CPU-s at 2.215 GiB peak anon, including setup and integrity
checks. The older native loader's second lease selected EMA again at
step 1922, .7463 versus .7102 raw. The continuation preregisters
EMA-only selection at epochs 5 and 7, retaining the best earlier EMA,
and uses the sealed selection cache. The historical clean v3 schedule
also selected EMA late, at step 5130 of 7182. This change reduces
checkpoint-selection opportunities and keeps the fit schedule and
raw/EMA optimizer state fixed. [Verified training spool](data/tmp/bench_20261120/refit/whole-source-v2/inverse-spool-v1/producer-complete.json) ·
[Native selection cache](data/tmp/bench_20261120/refit/whole-source-v2/inverse-spool-v1/selection/manifest.json) ·
[First loaded prefix receipt](data/tmp/bench_20261120/refit/whole-source-v2/inverse-staged-leases/01-inputs.json)

The second staged lease used 773.55 leased seconds and paused at
3843 with the best EMA at 2883, .76136, versus .7407 raw. The
matched sealed runtime rebuilt and decoded all 16 selection controls
with exact byte agreement in 49.81 CPU-s. Handoff validated the split,
checkpoint recipe, selected EMA and 2,884 remaining updates. Lead
approved one 15-minute lease for the continuation. Its forecast is
478–513 device seconds for training updates, 12–25 for two staged
selections, 140–220 for startup and capture, and 5–20 for writes.
[Selection proof](data/tmp/bench_20261120/refit/whole-source-v2/inverse-selection-proof/manifest.json) ·
[Checkpoint handoff](data/tmp/bench_20261120/refit/whole-source-v2/inverse-selection-handoff.json) ·
[Continuation lease](data/tmp/bench_20261120/refit/whole-source-v2/inverse-ema-leases/01.json)

The fit completed all 6,727 updates. Lease 22450 used 631.12 leased
seconds and selected the EMA at step 4805 with native `val_mrr` .77795.
The final EMA at step 6727 scored .76895. Logged evaluation events
followed the last train-rate samples by 7.13 and 9.38 seconds,
including five and 27 updates respectively. The full fit used
44.21 leased minutes including the recovered first online slice.
The guarded checkpoint, complete sliced receipts and logs remain
available. The authorized cleanup retired 37.85 GB of compressed
buffers. [Complete fit](data/tmp/bench_20261120/refit/whole-source-v2/inverse-fit-leases/complete.json) ·
[Retired payload receipt](data/tmp/bench_20261120/refit/whole-source-v2/inverse-spool-v1/payload-retired.json)

