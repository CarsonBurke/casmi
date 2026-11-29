---
date: 2026-11-28
line: makefast-eval
arm: c2-identity
status: completed
result: "On 739 fixed W1 C3 owners the warm bridge cut the first assay wall from 955 to 472 s. Issued tapes were byte-identical across three replays, and F0 drift had a 3.81e-6 nat maximum in both bridged and control comparisons. Kaggle v8 adopted the bridge with a 1e-5 nat F0 tolerance."
topics: speed, metric-key, kaggle-serving
---

## 2026-11-28 — C2 slot-fill identity replay

The NP500-right frozen slot-fill manifest measures 1,078.89 s in slot deduplication,
including a fresh metric-key pass over 84,004 distinct drawings. F0 takes 450.35 s
for 1,800,012 candidate–scan pairs. This profile isolates the identity work using
the original candidate tapes. See the [existing exact key gate](2026-11-21_maint_cpufast-key-gate-merged.md)
and the [NP500 release replay](2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md).

### Prediction and protocol

Use the lowest 12 query IDs from the signed NP500-right replay. Reconstruct an
identity workload from their prewriter top 500 and kept writer hypotheses.
This preserves real drawing/formula distributions but uses prewriter scores as
positions for the shortlist and cannot restore dropped writer hypotheses.
Compare kept-row order, exact contents and dropped identities across implementations
on these same inputs, preserving the frozen skeleton law.

Predict over 80% of baseline active worker samples in RDKit metric-key calls.
The minimum chemistry work at a warm metric-key cache is a cheap skeleton check
per distinct drawing and indexed retrieval of the keys that can affect a slot.
Predict 0.03 CPU-h and no GPU for baseline plus verification on this slice.
Input projection and both lookup tables are expected under 300 MiB anonymous
plus the parent and up to four RDKit processes, about 1.3 GiB anon in total.

### Expanded identity profile

The first 12 owners supply 1,444 shared-skeleton drawings. They time a
low-cost stratum relative to the archived full replay, so add a systematic
96-owner sample across sorted query IDs. Run the frozen implementation with
`py-spy` and compare to two passes that map the existing project cache in
separate processes. Predict 25–220 s baseline and 5–200 s first reuse depending
on the cache coverage and tail chemistry, with warm time under 15 s. The
archived 84,004-key demand gives an upper planning bound of about 0.24 CPU-h
per lane at 96/500 scale. The warm work floor is 0.003 CPU-h for the sanitised
skeleton checks and file-index lookups. Predict 1.8 GiB peak anon against a
1.0 GiB minimum for parent, workers, and joined input/output columns. No GPU.

The 96-owner frozen `py-spy` attempt 29450 reached its 250 s cap.
Add a matched 24-owner systematic sample on one admitted four-CPU process
group. Read frozen baseline, frozen with the cache adapter on first reuse,
then frozen with the adapter again. Require byte-identical kept and dropped
Parquet tapes. Both sides run the frozen skeleton and slot selection. The
adapter forks the current cache reader only for its metric-key phase.
Estimate 0.12 CPU-h and up to 155 s total if the shared store has new keys.
The warm floor is about 5 CPU-s for skeletons plus startup/IPCs. Predict
1.8 GiB peak anon against a 1.0 GiB minimum, and no GPU.

Profile 256 systematic draws from the 96-owner kept tape directly through
one frozen `serve._keys` worker to attribute native calls without
forkserver sampling overhead. The archived cost implies about 13 CPU-s,
with a 40 s limit for the tautomer tail. Use one core and 0 GPU-s.
Predict .55 GiB peak anon versus a .20 GiB minimum for the interpreter and
the current molecule.

### Result

| Fixed workload | Frozen | Shared keys, first pass | Shared keys, repeat |
|---|---:|---:|---:|
| 12 owners, 6,600 rows | 2.15 s | 4.08 s | |
| 96 owners, 52,562 rows | >250 s | 230.98 s | 7.63 s |
| 24 owners, 13,199 rows | 74.82 s | 2.02 s | 2.00 s |

The 12-owner output pair was byte-identical. The store did not yet
hold every needed value, so initialization and appending mattered on this
small sample. The 96-owner first and repeated cache outputs were
byte-identical, with 15,879 key requests and 1.3 GiB peak anon across both.
The frozen 96-owner run timed out before writing outputs.

The 24-owner tape is a subset of the warmed 96-owner tape. The two
adapter passes retained 12,374 rows and dropped the same 825 identities
as the frozen control. Both output pairs were byte-identical. The
complete A/B/B job peaked at 1.3 GiB anon. These are stage timings from
one paired lease with two warmed cache measurements. The full 500-query
release and its speed gate remain open.

The frozen worker computed 256 real SMILES in 6.70 s. The `py-spy`
trace put 249/259 samples inside `metric_key`, including 247 on the
line that invokes tautomer canonicalization and InChI. Reusing the
store eliminates that work where an earlier stage has keyed the literal.
The store uses original spelling because canonical respelling has not
been proven exact when RDKit enumeration reaches its limit. The frozen
adapter preserves the original skeleton and issuance policies and routes
only the stereo-stripping metric-key callback to the current cache.

[Benchmark](../../data/tmp/makefast_eval_20261128/profile_identity.py) ·
[Worker profile](../../data/tmp/makefast_eval_20261128/key-worker.raw) ·
[Paired kept tape](../../data/tmp/makefast_eval_20261128/paired-warm.kept.parquet) ·
[Paired dropped tape](../../data/tmp/makefast_eval_20261128/paired-warm.dropped.parquet) ·
mlq 29444, 29447, 29450, 29454, 29464, 29471.

### 2026-11-28 — Bridge receipt

The library context now yields the adapter SHA-256, shared store generation,
delegated call count, hit and miss counts, and elapsed time across delegated
calls. Counts come from the actual lookup of distinct original spellings,
including cached empty keys. They classify what was present when the lookup ran.
Elapsed time includes the child process and Arrow transfer. The same receipt
can be inserted under `metric_key_bridge` in the assay's `scores.json`.

The receipt test confirms three misses on the first visit and three hits on the
second, including one invalid drawing. The unrelated scorer-key callback stays
with the original implementation. The 739-owner W1 C3 adoption read is mlq
29478. It launched against the original adapter and records its writer wall
time in the assay receipt.

The W1 adoption check binds the baseline and bridge to the same signed plan,
writer overlay and issuer. Compare the signed base and append slots and
issued lists as frames. Matching values in the same row order are the gate.
The verification reads at most two 390k-row slot tables at once. The
expected cost is under 20 CPU-s, no GPU-s and 0.9 GiB peak anonymous memory
against a 0.3 GiB minimum for the tables.

### 2026-11-28 — Full frozen W1 C3 replay

mlq 29478 completed the 739-owner signed assay against 29417. Both
replays bind the same plan, writer overlay, frozen issuer and writer inputs.
Assay wall fell from 955 to 472 s by the recorded scope timestamps.
Writer wall fell from 921.62 to 458.31 s, and slot identity from 423.74 to
31.99 s for 82,616 distinct key requests in the bridge arm. CPU fell from
2,770 to 1,065 s. Peak anonymous memory was 9.97 and 9.75 GiB respectively.

Both issued lists are byte-identical. Both 390,143-row slot tables agree
exactly in row order and every field other than F0. The F0 inputs in those
tables and the finite masks agree. Of 390,142 finite F0 values, 9,829
differ, with maximum absolute delta 3.81e-6 nat and P99 4.77e-7 nat.
The strict frame-equality adoption gate failed. This full run used the
original adapter. The updated receipt was separately exercised through the
proposed frozen launcher on three cold and repeated drawings.

[W1 verification](../../data/tmp/makefast_eval_20261128/w1-bridge-verification.json) ·
[F0 deltas](../../data/tmp/makefast_eval_20261128/w1-bridge-f0-delta.json) ·
[Receipt probe](../../data/tmp/makefast_eval_20261128/bridge-receipt-proposal/probe-receipt.json).

### 2026-11-28 — F0 tolerance and all-depth order

Across all 390,142 finite scores in each arm, the absolute F0 delta had
median, P90 and P95 zero, P99 4.7684e-7 nat, P99.9 1.9073e-6 nat
and maximum 3.8147e-6 nat. Of these, 487 exceeded the proposed
1.4305e-6 nat threshold, the NP500 wire/plain maximum per scan. Every
one had at least two scans. All 106,692 single-scan rows were within
that bound. The NP500 comparison also measured 3.8147e-6 nat after
aggregation, equal to the observed W1 maximum at bag scale.

No two candidates reversed strict F0 order within any of the 739
queries. One new tie at query 1764 changed stable order at depths
435–436 and changed one minimum-rank feature on a listed member.
No hypothesis's minimum-rank feature changed. Both full scored answer
tables and both issued tables are byte-equal. Every non-F0 slot field
agrees. The proposed absolute-error and all-depth stable F0 order
gate fails.

The signed F0 source and weights, precision, 954,485 read instances and
batch counts match. The frozen F0 code constructs a plain stream with
`wire=False`. Comparing the two bridge-enabled runs 29478 and 29529
gives the same maximum and quantiles, 481 over-bound values, zero
strict inversions, and a tie merger at depth 437. The control and 29529
also agree in issued bytes and reach the same maximum. These differences
occur on repeated use of the same plain BF16 path. Its fragment and
peak likelihoods use FP32 scatter-add reductions. The persisted F0
column sums per-scan scores in float32 across each query's acquisitions.
The earlier step-4737 plain CUDA trace contains the corresponding
fragment and peak scatter kernels, whose generated Triton calls use
relaxed atomic addition. That trace used the NP500 input, so it
supports a mechanism for the W1 differences without locating which
W1 scan and reduction produced them.
The archives identify where the largest errors accumulate. They contain
only the summed score, so a fixed-input replay is needed to locate the
per-scan nondeterminism.

Trace W1 C3 query 8, an over-bound witness with six scans and 540
candidates, on the signed frozen reader. Use a cache-only structure
lookup and verify source, checkpoint and archived tape digests. Read the
same prepared scan pairs twice per mode with native settings and with
PyTorch deterministic algorithms. Capture a separate native CUDA-only
trace and compare per-scan likelihoods and their bag sums. The witness
needs 3,240 pairs per pass and about 4 GPU-s of useful work across five
reads. Predict .035 CPU-h versus .003 CPU-h for packing, 105 s overall
including compilation, 3.6 GiB anonymous memory versus a 1.2 GiB floor,
and 3.0 GiB device reserve versus a 1.1 GiB floor. Declare 4.8 GiB host,
4.3 GiB device, two CPUs and 130 s. Job 29593.

F0 took 122.97 s including preparation in the 472 s W1 assay, and the
read was 120.19 s for 954,485 pairs. The read reported 45.90 s of input
wait. At the lead's linear extrapolation of this replay, the 739-owner
budget is 443.4 s. Saving 28.6 s in F0 alone would close that gap if the
other stages took the same time. The second bridge-enabled replay's
read took 172.54 s, so timings from the two leases differ substantially.

[Signed all-depth audit](../../data/tmp/makefast_eval_20261128/w1-f0-order-gate.json) ·
[Audit driver](../../data/tmp/makefast_eval_20261128/w1_f0_order_gate.py) ·
[Frozen replay trace driver](../../data/tmp/makefast_eval_20261128/trace_w1_f0_repeat.py).

### 2026-11-28 — Reproduced F0 scan and bag variation

Job 29593 scored all 3,240 pairs of W1 C3 query 8. On the same inputs
and plain frozen BF16 path, 12 scan likelihoods changed across the first
two passes, at most 4.7684e-7 nat per scan. Their float32 bag sums
differed by up to 3.8147e-6 nat, the same maximum as the complete W1
replay. Summing the same scan scores in float64 kept the maximum
difference at 4.7684e-7 nat. The CUDA trace contains both likelihood
scatter-add kernels.

With deterministic algorithms enabled, both scan and bag arrays were
bit-identical across repeats. The native and deterministic algorithms
differ by up to 9.5367e-7 nat per scan and 7.6294e-6 nat after float32
aggregation. The repeated deterministic read took 5.85 s versus
2.46 s native. This trace establishes native variation within identical
batches and shows how summation rounds it to the observed bag-scale
maximum. The query-only batch schedule is a separate numerical witness.
Absolute differences against the archived full-panel scores reached
.02852 nat, so those scores cannot serve as the query-only baseline.

[Repeatability receipt](../../data/tmp/makefast_eval_20261128/w1-f0-repeat-q8/trace-result.json) ·
[Frozen CUDA trace](../../data/tmp/makefast_eval_20261128/w1-f0-repeat-q8/torch-profiler.json).

### 2026-11-28 — Release adoption

Kaggle v8 adopted the bridge for W1 comparator lanes 1–6 in
`b9f68d95`, with the bridge receipt in each lane manifest. Lane 0
is the unbridged control. The release gate requires byte-equal served
artifacts, equal F0 finite masks and a maximum absolute F0 delta of
1e-5 nat. The repeated bridge run 29529 used bridge source
`44ceb09a` and recorded 82,616 warm hits, zero misses and 4.28 s
of bridge keying. Both issued tape digests match control. F0
changed on 9,889 rows between the two bridged replays, versus
9,829 and 9,916 rows for the two control comparisons. Each
comparison had a 3.8147e-6 nat maximum. The repeat under the
same bridge and the fixed-batch witness establish the scale of
native F0 run-to-run variation.

The 4.28 s measurement covers bridge keying. Second-replay writer
wall was 707.12 s. Release adoption establishes the parity gate
with the stated F0 tolerance. The 500-owner wall and reader
throughput targets require their own measurements.

[Current-source assay receipt](../../data/tmp/kaggle_v8_composition_20261128/w1-oof-c3-bridge-r2/scores/scores.json) ·
[Repeated-run audit](../../data/tmp/makefast_eval_20261128/w1-f0-order-gate.json).

### 2026-11-28 — Deterministic slot ranking at exact ties

Use descending score and ascending exact metric key for tied
release and hypothesis placements. Resolve keys only for tied
rows through the shared store. Audit raw F0 ranking separately
with the same tie rule. Retain the minimum-rank evidence features
that the pinned weights were fitted on. The issuer and
frozen comparator code stay pinned. Adopt the release score gate
of max 1e-5 nat, equal finite masks and byte-equal issued artifacts.

Replay all three signed W1 base slot files and compare before and
after input to the issuer. If any top-100 input changes, issue
the affected queries through the frozen overlay and compare the
result. Predict under 45 CPU-s for the three signed slot passes,
cache lookups and changed-query projections. Estimate 1.9 GiB anon
against a 0.6 GiB minimum for two slot tables and the verified
answer projection. Use 2.8 GiB, two CPUs, zero GPU and 115 s.

[Metric-order replay driver](../../data/tmp/makefast_eval_20261128/verify_slot_metric_order.py).

Job 29690 measured the effect of ordinal evidence features as a
separate treatment. It changed 1,458 slot scores in 17 queries and
205 candidate positions in the issuer shortlist. Do not adopt it
with weights fitted on minimum ranks. Job 29692 held those
features fixed and changed placement tie-breaking only. It
verified the signed manifests and recovered all 390,143
archived slot scores in each of three releases. No slot score
or issuer input changed. The exact-key F0 order put
LPRYXTGWYFZGFA at 435 and ODTTULMJKJGJMN at 436 across
all three arms.

Reissue both unchanged answer tapes through the pinned overlay
in scratch and compare the signed issued hashes. The original
assay spent about 14 s outside its writer. Declare two CPUs,
2.8 GiB and 65 s for a cache-only warm replay, with 10–30 CPU-s
expected against a 3 CPU-s projection floor and .8–2.5 GiB
anonymous memory.

[Placement parity receipt](../../data/tmp/makefast_eval_20261128/slot-metric-order-compatible.json) ·
[Pinned issuer replay](../../data/tmp/makefast_eval_20261128/verify_tie_issued.sh).

Job 29694 finished the base issue, then hit memory reclaim near
its 2.8 GiB cap and timed out during the append issue. The measured
anon peak was 2.69 GiB and consumed 28.11 CPU-s. Use 3.6 GiB host,
two CPUs and 70 s for the retry. The earlier issuer runs measured
2.90–3.00 GiB anon while replaying both arms. Job 29695.

Job 29695 reproduced both signed issued files byte-for-byte.
The warm retry used 5.63 CPU-s in 4.03 s and peaked at 3.16 GiB
anonymous. The tracked placement uses deterministic exact-key
ties while the frozen issuer keeps its pinned input and law.

[Issued digests](../../data/tmp/makefast_eval_20261128/slot-metric-order-issuer/issued.sha256).
