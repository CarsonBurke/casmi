---
date: 2026-11-28
line: makefast-eval
arm: pool-key-preparation
status: running
result: "Full-rank priming retired after auditing release consumers. Exact issuer prefixes of at most 26 W1 and 25 NP500 rows per query reproduced all four signed issued artifacts byte-for-byte."
topics: speed, metric-key, kaggle-serving
---

## 2026-11-28 — Prepare exact keys at candidate materialization

The [C2 replay](2026-11-28_makefast-eval_c2-identity.md) found 230.98 s on
first use of a 96-owner identity workload and 7.63 s on repeat. The
[existing exact key gate](2026-11-21_maint_cpufast-key-gate-merged.md)
avoids enumerating keys whose skeleton cannot match. Full pool priming
changes this cost frontier, so first count coverage before pricing it.

### Prediction and protocol

Look up three systematic 8,192-row windows from the archived W1 C3,
NP500-right and H1 ranked tapes, plus all rows of the 204-owner z_np
blind-v4 drawing tape and 400-owner visible writer shortlist. Count
distinct non-null spellings per batch and match against `MetricKeys`
without computing misses. These windows describe coverage of the tapes,
not an unbiased cold-time projection for fresh hidden candidates. Expect
the already-evaluated drawing tapes to be warmer than the full ranks.
The lookup-only job should need 5–28 CPU-s, no GPU, and under 1.1 GiB
peak anon versus a 0.4 GiB minimum for the runtime and index probes.
Use two CPUs and a 60 s cap.

The precompute library reads a bounded batch of original SMILES,
uses the shared multiprocessing key store, and binds exact tape bytes,
keys in tape order, store generation and RDKit version. Verification
uses the same digests with chemistry disabled. The cold gate must charge
initial materialization, all precompute work, and subsequent reads.

### Coverage and full-tape preparation

The coverage audit found 16,462, 16,260 and 20,727 misses in 24,576
lookups from W1 C3, NP500 right and H1 respectively. Those archived
rank tapes contain 10,948,659, 6,308,054 and 2,690,340 rows. Each
three-window count has a different chemical mix, and rows may share
a drawing across windows, so multiplying these rates by tape size
does not give a reliable exact cold workload. The complete z_np
drawing tape had 38,863 misses in 41,795 lookups. The complete visible
writer shortlist had 85,838 misses in 199,420 lookups.

Use the complete z_np and visible tapes for producer preparation
and a paired cache-only verification. From the [registered RDKit
costs](../data.md), predict 740–2,330 CPU-s for the
38,863 z_np misses and 260–2,580 CPU-s for the 85,838 visible
misses. The useful chemistry is the dominant work at those costs. The
remaining floor is one file scan, indexed lookups, and receipt hashing.
Use four CPUs per job. Expected anon peak 1.2–1.9 GiB vs 0.7 GiB
minimum for the process, workers and bounded key batches. Declare
2.6 GiB per job, no GPU. Use 820 s per lane, allowing measured key
tail and shared-host variation.

Count the full distinct spelling union of the three signed W1 C3,
NP500-right, and H1 rank tapes, then look it up without enumeration.
Run a bounded external distinct over the projected SMILES column.
Predict 40–180 CPU-s and no GPU, with 2.1 GiB peak anon against a
0.5 GiB minimum for the lookup process, batch and spill buffers.
Use 3.2 GiB, two CPUs and a 240 s limit. This census estimates the
bulk job's demand without paying for chemistry or publishing a
second key store.

### Full archive census and visible preparation

The three full-rank tapes contain 18,319,743 distinct original spellings,
of which 11,560,537 were missing at lookup. The census used 42.37 CPU-s,
43.37 s wall and 1.58 GiB peak anon (29531). At 3–6 ms per catalogue key,
this observed demand implies 9.6–19.3 CPU-h of enumeration, before the
generated-drawing tail. Treat the catalogue as a separate offline product.

The 400-query visible writer shortlist completed cold preparation in 77.89 s
and cache-only verification in 3.30 s. It committed 85,163 cold values across
192,781 batch-distinct lookups over 200,000 rows. The verification found zero
misses and preserved the tape and key digests. This is the archived visible
shortlist on the local host. Fresh hidden decoding and physical T4 remain
outside this measurement.

After z_np preparation, replay proposal materialization and the cache-only
reader from the existing signed raw decode in separate scratch. Compare both
drawing orders and all historical rank metrics exactly. Expect under 100 CPU-s,
no GPU and 0.7 GiB anon versus a 0.4 GiB interpreter and tape minimum. The
expected chemistry cost of this verification is zero cold keys.

### Bulk archive backfill

Prepare the signed W1 C3, NP500-right and H1 full ranked tapes in that
order using one four-core worker pool per bounded batch. Each tape
publishes a receipt only after its keys are present. Verify the key
and tape digests in cache-only mode after each finished tape. Shared
values survive a job retry.

The visible shortlist used 77.89 s for 85,163 misses on four CPUs.
At that measured rate the 11.56M-miss archive union projects about
10,600 four-core wall seconds. The 3–6 ms catalogue prior gives
9.6–19.3 CPU-h, plus the higher-cost generated tail. Allow 24,000 s
for that tail, index refresh, host contention and a cache-only scan.
Expect about 0.6 GiB anon versus a 0.4 GiB minimum. Declare 1.5 GiB,
four CPUs and no GPU. This covers the three inventoried archival
rank tapes. It is separate from notebook qualification.

Jobs 29526 and 29527 prepare z_np and visible, 29531 is the full census,
29538 is the archive backfill, and 29540 verifies the z_np producer and
reader on the original raw decode. The existing stereo-preserving final
issuer requires a separately keyed store. This producer covers the
stereo-free metric law.

[Coverage audit](../../data/tmp/makefast_eval_20261128/pool-key-coverage.json) ·
[Full census](../../data/tmp/makefast_eval_20261128/full-pool-key-coverage.json) ·
[Visible cold receipt](../../data/tmp/makefast_eval_20261128/visible-metric-keys.json) ·
[Visible verification](../../data/tmp/makefast_eval_20261128/visible-metric-keys-verified.json).

### z_np producer and cold gate

29526 prepared the 41,797-row blind z_np drawing tape in 532.71 s on four
CPUs, including 38,846 misses. Verification took 0.83 s with zero misses
and the same key digest. The job peaked at 0.48 GiB anonymous memory,
below the original cap. Cold key preparation alone exceeded five minutes.

29540 regenerated both signed drawing orders from the raw decode in
separate scratch and checked every row. Both Parquet tables were
frame-equal, both preparation receipts recorded zero cold misses,
and the cache-only reader reproduced every archived rank metric. The
two warm receipt passes totalled 0.80 s. 57 focused tests passed with
one skip. The bulk archive job remains in progress.

[z_np cold receipt](../../data/tmp/makefast_eval_20261128/znp-metric-keys.json) ·
[z_np cache-only receipt](../../data/tmp/makefast_eval_20261128/znp-metric-keys-verified.json) ·
[z_np producer parity](../../data/tmp/makefast_eval_20261128/znp-key-producer-verified.json).

### 2026-11-28 — Profile live misses before increasing the CPU grant

The four-worker archive job remains active. Sample 10,000 currently
missing literal spellings from a fixed hash shard spanning the three
signed tapes. Time parsing, stereo removal, tautomer canonicalisation
and InChI separately. Measure the raw parent InChIKey14 under the
same chemistry and check whether it matches the final key or groups
drawings with different final keys. Pay the exact chemistry once and
commit those results after a fixed 256-row parity check. The sampled
identity and tape digests accompany the stage timings.

The registered catalogue and generated costs place the sample at
30–300 CPU-s of exact chemistry. Expect another 10–30 CPU-s for the
projected tape scan, sample validation and parent-key probes. Predict
.9 GiB peak anonymous memory against a .5 GiB minimum for the
projected hash sample, processes and key lookup. Declare 2.4 GiB,
four CPUs, no GPU and a 155 s time limit. The full job continues to
use the frozen stereo-free metric law until a cheaper route has exact
parity evidence.

Job 29613 was queued with four CPUs. Its declaration was reduced to two
CPUs to fit the available slots. The driver sizes its pool from the
grant. The new wall cap is 230 s for the same sample.

29613's first attempt consumed 293.52 CPU-s and 160.50 wall-s on two
CPUs, with .36 GiB peak anonymous memory. Its duplicate output column
name stopped the run before the profile receipt or cache commit. Fix
the schema and retry. The total includes input scans and diagnostic
keys, so it prices admission as an upper-cost observation and does
not attribute time to the canonicaliser.
The retry was admitted at one CPU after reducing its declaration
to fit the host. Its cap is 410 s, based on the measured 293.52
CPU-s plus admission-time replay variance.

Queue the replacement behind a successful 29613 receipt. Validate the
sample's input digests and the store generation. Keep 29538 productive
until the larger lease is granted. Then stop only that predecessor,
wait for termination, and resume the three tapes in order by reading
their already committed keys. A completed tape keeps its own receipt.
Verify each tape with chemistry disabled before moving on. Cancellation
can repeat at most the incumbent's uncommitted 131,072-row batch.

For admission, bound the work by the original 11,560,537 misses times
the first attempt's all-in 29.35 ms per sampled miss, before subtracting
already committed values. That is 94.3 CPU-h inclusive of sample overhead.
Allow 27,120 s at 16 workers for this ceiling plus indexing and shared-host
variation. Reprice after the successful sample using its current miss
estimate and measured exact-chemistry stages. The old four-worker job's
cgroup memory peak was 1.35 GiB. Predict 2.5–3.2 GiB with 16 single-thread
workers and a .9 GiB resident data and interpreter floor. Declare 4 GiB
host memory and zero GPU. Replacement 29651 depends on job 29613
succeeding and checks the profile receipt again when it starts.

[Profile driver](../../data/tmp/makefast_eval_20261128/profile_archive_key_misses.py) ·
[Replacement driver](../../data/tmp/makefast_eval_20261128/resume_archive_key_prime.sh).

### 2026-11-28 — Live-miss results and admission

The corrected 29613 attempt profiled and committed all 10,000 misses,
then a cache-only read reproduced all 10,000 values exactly. The
mean exact-key cost was 24.53 CPU-ms (approximate 95% interval
22.87–26.19), the median 1.40 ms, P90 37.90 ms and P99 459.39 ms.
The slowest 1% contributed 24.90% of exact-key time. Canonicalisation
accounted for 241.10 of 245.33 CPU-s, or 98.28%. The diagnostic
raw InChIKey14 disagreed with 984 exact keys. There were no repeated
parent groups in this sampled shard, so it supplies no direct evidence
for a parent-key reuse rule. The canonical SMILES had 16 already-cached
aliases, all matching in this sample. The bulk job uses the exact
literal-SMILES path.

The hashed union contained 71,786 spellings and 31,723 cache hits at
sample selection. This estimates 10.224M misses at that point
(approximate 95% interval 10.157–10.291M). Combined with the mean,
the estimate is 69.7 CPU-h of exact chemistry and 4.35 hours on 16
fully used cores, before cache lookups and contention. This is an
estimate for the remaining archived union, including its expensive
tail. It replaces the original 3–6 ms catalogue assumption.

File-cache reclaim slowed the profile's commit. The attempt used
511.29 wall-s, 384.40 scoped CPU-s and .242 GiB peak anonymous
memory. Its cap was extended to 610 s after that reclaim was observed.
The replacement's cap is now 22,000 s. Job 29651 has cleared the
profile dependency and waits for CPU admission. Job 29538 continues
its four-worker pass until that handoff.

[Live profile receipt](../../data/tmp/makefast_eval_20261128/archive-key-miss-profile.json) ·
[Per-drawing timings](../../data/tmp/makefast_eval_20261128/archive-key-miss-profile.parquet).

### 2026-11-28 — Resumable archive job moved behind GPU work

At the lead's direction, cancel 29538 to release its four CPUs and
running job slot. Its W1 stderr recorded 30 completed work groups
containing 29,688 tasks of up to 64 drawings, about 1.90M keys in
completed groups. A cache-only probe after cancellation read the
first 131,072 W1 drawings with zero misses under the original
generation. Full-tape receipts for W1, NP500 and H1 are still pending.

Replacement 29674 supersedes the unstarted job 29651. It requests
16 CPUs at priority 2 and leaves `maxParallelRuns` on `auto`.
It waits for the currently protected CleanRL GPU job 29673 to
finish, then the shared controller determines admission. The
resume driver checks the signed tapes and store generation before
skipping the cached keys. It verifies each completed tape with
chemistry disabled.

### 2026-11-28 — Bound the exact keys by release consumer

The release Stage-2 slate and booster score literal candidate rows
joined by query and drawing ID. Main's `rank.with_pool_keys` adds
exact keys for evaluation after scoring. The v8 refit's shortlist
label builder is an offline training consumer. Neither uses an
exact-key group as a serving score feature.

The writer's `distinct_rows` does use exact keys, for skeleton
collisions among the top-500 slot rows and inserted drawings, before
F0/A′ and slot-fill features. Proposal verification keys the live
offers. Full-pool K16 novelty reads the full literal pool but keys
candidates only after the query, heavy-composition and skeleton
gates. A low-ranked candidate that could duplicate an offer still
participates. These upstream checks cannot stop at the issued depth.
The frozen issuer sees at most 100 rows per query. Its rank can stop
at the 25th distinct valid key or the configured cap. W1 and NP500
MRR evaluate the issued lists, at most 25 spellings per query, and
use already signed truth keys.

The 16-worker archive replacement 29674 failed in wrapper preflight
before computing chemistry. The confirmed narrower demand makes the
full-rank prime obsolete. Keep the previously committed keys and
prepare only the stage-specific inputs. The earlier archive sample
attributed 24.90% of exact CPU to its slowest 1%, so even the original
estimate depends on the broader tail.

Audit the released W1 C3 and NP500-right answers with cache-only
lookups in each frozen issuer's own namespace. Measure the exact
prefix, rounding up in 16-row rounds, and configured 100-row head.
Compare the prefix results to both signed issued tapes. The minimum
work is a projected read of the answer order, key joins and
comparison. Expect 15–55 CPU-s, 2.0–3.2 GiB scoped anon against a
.65 GiB projection floor. Declare two CPUs, a 4.2 GiB host cap, no
GPU and 100 s.

[Issuer depth audit driver](../../data/tmp/makefast_eval_20261128/audit_release_key_depth.py).

The frozen upstream `anb_*` features are an exception to the
literal Stage-2 join. They use stereo-free exact identity to
withhold any candidate's own library analog at full-pool scope.
The frozen `analogs.own_keys` path preserves heavy composition,
ring count and heavy skeleton before enumerating exact survivors.
Its recorded 400-query example narrowed 6.0M unique candidates
to about 10k exact keys. Main's replacement already uses the
shared store behind `keys_sharing`. Optional IsoFormer also
groups nominated rows by exact identity, with existing keys or
skeleton-gated chemistry on its input shortlist. Neither needs
a blanket full-pool prime. H1 uses its roster's signed truth
keys and evaluates the issued first 25, the same final scope as
the W1/NP500 readers. H1's bounded-depth numbers were not measured
in this audit.

Jobs 29715 and 29717 reproduced both signed issued artifacts in
each panel. With the issuer's pinned stereo-retaining key law,
the exact W1 C3 depth was 25 at median and P99, 26 at maximum.
All NP500-right queries stopped at 25 in both arms. Every owner
had 25 valid distinct keys within the configured 100-row cap.

| Panel per arm | Configured 100-head distinct drawings | Earliest exact prefix | 16-row rounds |
| --- | ---: | ---: | ---: |
| W1 C3, 739 owners | 73,672 | 18,446 | 23,611 |
| NP500-right, 500 owners | 49,990 | 12,500 | 16,000 |

The prefix reconstruction was frame- and byte-equal to all four
signed outputs, using each frozen issuer's existing key parts.
The first audit took 2.94 s and 4.77 CPU-s, with 2.45 GiB anon.
A 16-row T4 issuer loop would stop inactive queries after a full
round and preserve the cap and tie order. The measured key
counts price only issuance. Upstream exact-key consumers and
new generation still pay their own gated demand. Retain the
frozen issuer for kaggle-v8 and measure hidden miss counts
and physical T4 wall before applying any cold-budget estimate.

[Signed issuer-depth receipt](../../data/tmp/makefast_eval_20261128/release-key-depth.json).

### 2026-11-28 — Complete-panel gated parity

Extend the configured issuer prefix audit to both H1 arms. For
each W1, NP500 and H1 arm, compare complete full-head distinct
issuance with exact depth-lazy issuance and the signed output
bytes, then evaluate both ordered lists with the same signed
truths and stereo-free key law. Require equal reciprocal-rank
bytes per owner. The issuer enumerates the live prefix because
a unique skeleton does not certify that InChI can return a key.
The writer uses skeletons as a duplicate filter, for which
unique skeletons are enough. Keep the frozen issuer and its
separate stereo-retaining key law.

Replay the entire signed z_np proposal producer without preparing
all exact keys. In an empty cache compare the target-gated truth
read to the complete-key reference, and verify both original
ordered proposal Parquets. Also compare exact and skeleton-gated
deduplication across all 41,797 rows in both orders. Since z_np's
historical released artifact is the drawing tape, separately
compare derived distinct top-25 bytes without changing how the
historical MRR counts drawing rank.

The archive audit projects the signed answers and retrieves exact
keys from the frozen caches. Expect under 45 CPU-s if the brief
stereo-free issued prefixes are warm, 2.5–3.6 GiB anon versus
a .65 GiB floor. Use four CPUs, 4.5 GiB and 100 s. The z_np
producer requires one decode-tape verification and at most 843
dedup key requests plus the truth-matching rows. Expect 30–100
CPU-s, 0.85 GiB anon versus a .45 GiB floor. Use four CPUs,
2.2 GiB and 150 s.

[Release-depth and MRR driver](../../data/tmp/makefast_eval_20261128/audit_release_key_depth_mrr.py) ·
[z_np cold gate driver](../../data/tmp/makefast_eval_20261128/verify_znp_gated.py).

The cross-panel metric audit found a cold NP500 issued-key
batch even though the frozen issuer had its own warm keys.
Price the stereo-free metric lookup separately. Extend 29719
to 240 s from the measured four-worker completion rate.

Job 29719 completed the W1 comparison and committed the cold
NP500 base issued-key batch. Its second arm exposed a variable
collision between the frozen key table and the evaluation lookup.
Retry with separate variables, keeping the committed keys and
the 240 s limit. The repair costs no repeated cold chemistry.

The first successful replay used NP500's source answer qids for
label association. That is the wrong key for the blind lane.
Job 29725 joined the signed physical owner roster to labels by
molecule ID, then compared the row-aligned metric vectors again.
Its 4.86 s replay used 7.17 CPU-s and 2.61 GiB peak anon after
the issued spellings were warm.

| Signed panel | Maximum issuer depth | Exact prefix drawings, base / append | MRR@25, base / append |
| --- | ---: | ---: | ---: |
| W1 C3, 739 owners | 26 | 18,446 / 18,446 | .544234474 / .544234474 |
| NP500-right, 500 owners | 25 | 12,500 / 12,500 | .821257526 / .823257526 |
| H1, 154 owners | 25 | 3,760 / 3,755 | .485231344 / .485231344 |

All six signed issued Parquets reproduced byte-for-byte. All
per-owner reciprocal-rank buffers were byte-equal between the
depth-lazy and full-head paths. The W1 and H1 buffers additionally
match their archived paired score files. H1's configured 100-row
head held 14,949/14,962 distinct base/append drawings. Scoring
these panels still uses the frozen issued order and a separate
stereo-free metric. No issuer data or code in the frozen release
was replaced.

[Three-panel issued and MRR receipt](../../data/tmp/makefast_eval_20261128/release-key-depth-mrr.json).

### 2026-11-28 — Resume the optional archive audit

Per the lead's updated instruction, continue the archive prime.
29538 was already cancelled and the scheduler cannot retry a
cancelled job. The earlier 16-worker replacement did no chemistry.
The cache generation still matches the signed census. Resume
with the original four CPUs at priority 2 and reuse committed
keys. The stage-specific reads remain the release gate.

The earlier sample put the remaining chemistry near 70 CPU-h
before subsequent cache fills. Its four-worker floor was about
17.5 h excluding lookups and file-cache reclaim. Allow 23 h for
that upper scenario. Declare 2 GiB host against the predecessor's
749 MiB anon peak and 0.75 GiB observed resident floor. No GPU is
needed. Verify every completed tape without chemistry.
[Resume driver](../../data/tmp/makefast_eval_20261128/continue_archive_key_prime.sh).

Submitted as job 29793 with automatic concurrency. It follows
the shared admission controller beside the queued F0 jobs.

### 2026-11-28 — Retire the bulk archive prime

Cancelled job 29793 before its first attempt at the lead's
direction. The depth audit reproduced the signed issued artifacts.
Retain the committed store and populate additional keys for
measured consumer demand.
