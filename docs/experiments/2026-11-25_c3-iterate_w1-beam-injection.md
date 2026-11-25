---
date: 2026-11-25
line: c3-iterate
arm: w1-beam-injection
status: completed
result: "Exact sidecar-free Stage 3 v2 lift +.031356 W1 MRR@25 [+.02508,+.037997] over 2,750 bags, 140 scored top-25 rescues of 143 recovered keys, zero dropped truths."
topics: c3-absent-truth, generation, shortlist, retrieval-recall, eval-protocol
code: scripts/editsearch/c3_w1_inject.py, scripts/editsearch/c3_w1_inject_score.py
scratch: data/tmp/c3_w1_inject_20261125/
---

## 2026-11-25 · Fixed K128 beam injection

The [four-reader union](2026-11-24_iso-unified_w1-pair.md) has 2,107/2,750 exact truth
keys and archived family-OOF +2q MRR@25 .62934. The [K8 beam](2026-11-25_c3-iterate_neighbor-beam.md)
contributes 143 raw top-25 hits on 470 historical W1 catalogue misses. The signed
round-one [Omni read](../../data/tmp/c3_neighbor_beam_20261125/first-scored-read/read.json)
verified the exact proposal slate. Its beam-only MRR does not measure mixed-slate gain.

Freeze W1 control membership, packed ordinals and acquisition order. Take the first 25 fixed raw K8 terminal
drawings per query before deduplicating against the incumbent by metric key. Only already-scored,
finite Omni-verified physical drawings qualify. Keep the incumbent drawing when the same key is present.
Fill spare capacity and then remove the minimum number of candidates from the end of the original reader
order. Put new candidates behind the retained incumbent prefix, without retroactively filling holes from
beyond the first 25. Use the same maximum of 128 and no donor or scalar provenance evidence in both
model passes. Retain the original 2,750 W1 bags and the signed 470 historical miss slice in the read.
Unchanged bags share a single model read.

Predict 100–143 previously missing truth keys and at most eight truth drops on 2,750 W1 queries, for
a support-oracle delta between .033 and .052. Report gained and dropped support, the oracle difference,
and mathematical bounds on paired score lift, retaining all unreadable bags and all changed bags.
Support and ranking are measured separately. The Stage 3 v2 checkpoint used by job 25753 failed the
permutation gate (.1517 against .11). Real model MRR requires a later approved checkpoint and is
inadmissible under those weights, including renamed copies.

The CPU metadata floor is one projected scan each of the W1 roster, issued beam and verifier scores,
signed joins, and two uncached label columns opened after the pack is sealed. Estimate 2–15 CPU-s,
0.30–1.0 GiB peak anon, floors 1 CPU-s and .22 GiB, two CPUs, 2.2 GiB cap and 70 s each for staging,
support, or focused CPU fixtures. Zero GPU. GPU readiness reuses the full W1 graph and edge count prefix,
verifies the exact acquisition arrays, and copies only selected beam CSR rows from existing preparation.
Only unsupported new graph/acquisition count keys need rendering; previous beam count arrays were
transient. Record the minimal count set before scheduling a model read.

## 2026-11-25 · Issuance seal and late-read retry

CPU job 25814 sealed 2,750 bags and 351,632 rows per arm. Of 10,261 verified raw beam issues,
9,689 replaced incumbent tail slots on 455 changed queries. Job 25816 stopped before writing
results because the existing late-label helper validates but drops its subset field. Bind the
stratum from the already signed cohort query table, then repeat the same read at the same budget.

## 2026-11-25 · Physical projection prediction

Append only beam graph rows absent from the counted W1 backing by byte equality. Retain all incumbent
row ordinals and prove beam/carrier acquisition array equality at each shared physical scan. Reuse every
native cached candidate–scan count whose key resolves after projection. Extract exactly the required
new count pairs and build their pinned resident count batches on CPU. Expect 8–10k appended graph rows,
17–30k count-pair misses and .27–.55 GiB exclusive graph bytes. The floor is one reflink of each
prefix column, one read and write per selected graph payload, and one read pass through shared count
keys and new count-pair inputs. Estimate 6–30 CPU-s (floor 4), 0.5–1.6 GiB peak anon (floor 0.4),
three CPUs, 3.0 GiB cap and 100 s attempt limit. No GPU is needed for this projection.

Job 25822 proved the shared physical spectra and stopped before copying graph bytes. The verifier
packed store records its physical row inventory in the stage receipt and has no native rows_id.
Derive the appended row generation from that stage digest, the W1 prefix identity and the exact
selected source ordinals. Retry under the same CPU compute forecast.

## 2026-11-25 · Exact results and scoring readiness

| Cohort | Control truth support | Injected truth support | Gains / drops | Possible paired MRR@25 lift |
|---|---:|---:|---:|---:|
| All W1 | 2,107/2,750 | 2,250/2,750 | 143 / 0 | [0, +.052000] |
| W1 catalogue misses | 0/470 | 143/470 | 143 / 0 | [0, +.304255] |

All 455 changed incumbent bags lack the truth. The unchanged bags share their exact same score read.
Each newly reached truth can contribute a reciprocal rank between zero and one. This makes the bounds
exact for this intervention, including zero if the new truths all land below rank 25. The upper limits
are reach-oracle values. Job 25814 used .57 CPU-s and .76 GiB anon inside staging. The successful late
reader, 25817, used .15 CPU-s and .61 GiB peak anon. [Issuance receipt](../../data/tmp/c3_w1_inject_20261125/stage/injection.json)
and [late support receipt](../../data/tmp/c3_w1_inject_20261125/support/read.json).

CPU 25827 produced a physical count plan across 889,947 distinct pairs. It reused 864,803, including
all 864,784 control pairs and 19 extra pairs backed by identical cached rows. The 25,144 genuinely
missing keys occupy 11 prepared batches containing 15,574,604 fragment–peak plan slots. The W1
graph prefix is shared. The append comprises 9,678 new graph rows and 277,578,777 graph bytes.
Eleven additional distinct beam graph rows reused byte-identical W1 graph rows. Exclusive footprint
is 397 MiB including resident count buffers. The geometry stage used 2.42 CPU-s and .86 GiB peak anon
in its scoped renderer. No trained model or GPU ran. [Geometry receipt](../../data/tmp/c3_w1_inject_20261125/geometry/geometry.json)

The score command binds the exact `isoformer-stage3-permutation-admission-v1` receipt and its signed
NP500 `k64-table-perm` report. The approval owner records the admitted checkpoint digest and report
digest together, with `panel=np500`, `policy=k64-table-perm` and `status=admitted`. Require finite
permutation MRR@25 at a cap of at most .11. Reject the failed Stage 3 v2 checkpoint by content
even if renamed. The model run uses all control bags and only the 455 changed injection bags in the
same unchunked no-library-evidence K128 context. The reader merges unchanged scores by identity,
checks exact score coverage, and uses expected cutoff ties with paired family resampling. A model
MRR result remains unmeasured pending an admitted checkpoint. Focused CPU job 25825 passed five tests.

## 2026-11-25 · Corrected Stage 3 v2 admission and exact delta read

The original comparison nominated with right-spectrum Kin2 and had an exact random null of .12782.
The [corrected Stage 3 gate and parity record](2026-11-25_iso-kaggle_stage3-v2-fp16-gated.md) binds
the unchanged Stage 3 v2 weights to K64 permuted nomination, expected random null .10099, and
exact MRR@25 .1098471123. The individual Stage 3 control passes .11. The combined job 25812
returned an error because the separate Stage 2 arm scored .1314. Reuse the independently sealed
checkpoint, backbone, corrected gate and its exact nominal score. The old report alone still
cannot qualify the weights. Reuse the physical tables and existing trained parity.

Score the complete label-blind set of 455 changed injected bags, 58,240 drawings, with the native
comparative head at unchunked K128, K32 context, no donor or scalar channels and at most two intact
queries per batch. All unchanged bag rankings cancel. The late reader independently verifies zero
changed control truth keys and assigns them zero baseline reciprocal rank. This computes the exact
paired MRR@25 lift on both registered denominators from one model arm. There is no absolute full
W1 MRR from this read. Use exact cutoff ties and paired family intervals. Predict +.010–.032 overall
and +.059–.187 on 470 masked catalogue misses.

GPU work includes 11 CPU-prepared count batches and the 455 intact bags. The W1 parity sample
measured 2.64 native s for eight intact bags with startup in-process. Estimate 55–165 active GPU-s
(floor 45), 100–330 lease s including compilation, resident count staging and prefetch.
Use four CPUs, 6 GiB host, 11.5 GiB device at 1.25 times the estimated 9.2 GiB peak, priority 2
and an eight-minute attempt limit. Keep overlapped graph collation and log actual duty cycle against
the 80% target. The CPU exact read floor is one projected join/cutoff over 58,240 scores and signed
queries, about 1 CPU-s and .25 GiB. Estimate 1.5–14 CPU-s, .35–.85 GiB, two CPUs and a 2 GiB cap.

The scoring lease is job 25869, frozen snapshot `cf7a866497c5`. The corrected gate verified the
exact real checkpoint against the signed report before submit, and six focused CPU tests passed.
The dependent `c3-w1-beam-read-after-25869.service` opens late labels only after the score receipt
is present and the GPU job exits successfully.

## 2026-11-25 · Measured paired MRR lift

Job 25869 completed the native changed-bag score on all 58,240 physical drawings in 455 bags. The
native scorer took 45.6 s inside the 62 s lease. The lease used 62 CPU-s, 3.0 GiB peak anon and
8.1 GiB peak whole-process VRAM. GPU busy was 21%, below the 80% efficiency target. The late
CPU read 25888 confirmed zero changed control hits, 140 scored top-25 rescues among 143 new
truth keys and zero lost truths.

| Cohort | Paired MRR@25 lift | 95% paired family interval | Families |
|---|---:|---:|---:|
| All 2,750 W1 | +.031356 | +.025085 to +.037997 | 2,150 |
| 470 catalogue misses | +.183467 | +.152926 to +.216509 | 453 |

This measures injection for the archived masked-miss intervention, using the sidecar-free Stage 3
v2 model. The live ABSENT gate is a separate decision over all query bags.
[Score receipt](../../data/tmp/c3_w1_inject_20261125/stage3-v2-score/scores.json) ·
[Paired read](../../data/tmp/c3_w1_inject_20261125/stage3-v2-read/read.json)
