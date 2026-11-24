---
date: 2026-11-20
line: legacy
arm: w1-inverse-host-cost-attribution
status: legacy
result: W1 inverse host cost: H1 819.8 CPU-s attributed (base mapping 2,084.60, guided 1,921.88); warm host blocks: pair matching 6.93 + fragment prep 4.70 of 15.91 CPU-s (73%); sparse fingerprint saves 12%; cold cache census 1.68M fingerprint misses
topics: speed, compute-infra, inverse
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18137 at b2b89c7b
---
### W1 inverse host cost attribution

H1's 819.8 CPU-s is cumulative at the early resource gate. Its
980,738-pair successful calibration lease charged 81.27 CPU-s (78.58
inside scorer publication). Full-roster preparation charged 601.08 CPU-s,
and stripe cache warm-up charged 128.48 CPU-s. The 4.879 s across eight
subsequent blocks includes consumption from an already-prefetched queue.
Full H1 base mapping and appends charged 2,084.60 CPU-s. The four whole-base
scoring partitions charged 636.47 CPU-s in 264.98 process wall-s for
31,354,432 pairs. The guided CPU job charged 1,921.88 CPU-s. Its receipts
count the whole scope, giving about 974 CPU-s for guided generation,
872 incremental CPU-s for mapping plus annotations, and 76 for the
remaining evidence and phase overhead. These are frozen-run receipts.
[Early H1 ledger](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/GATE.md) · [Production meters](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/meter/)

Prediction for an independent cold-producer profile. Take 8,192 distinct
drawings at evenly spaced positions of the sorted 40-query frozen W1
roster. Profile one RDKit parse, the legacy count fingerprint's three
dense generators and packing, the equivalent sparse API and packing, and
the legacy graph feature pack on the same parsed molecule. Compare
fingerprint bytes for every drawing. Compare the graph pack and the
standalone served fingerprint producer on every 64th drawing. The cost
floor is one parse per new drawing, the three trained fingerprint
generators for each fingerprint miss, and the bytes of sparse results
and graph features. A dense implementation additionally materialises
7,168 counts per drawing. Expect 4–18 CPU-s, 6–30 wall-s, under 1 GiB
sampled peak anon and zero GPU. Use one affinity core, stream one drawing
at a time and cap at 45 wall-s. No shared cache or H1 writes.

Prediction for an H1 host-only read. Bind 16 cache-order strata from the
saved 285-block H1 base production plan. Read its published virtual-to-
physical locations, acquisition metadata and annotations. Use the frozen
block producer with no GPU, result scoring, changes to the sealed plan, or
cache appends. Measure first-block compilation separately. Timed warm
parts are tower collation, nested fingerprint and graph-store reads,
fragment enumeration and mass ordering, and pair-matching. That yields
at most 129,200 candidate slots and about 1.6–1.9M actual spectrum pairs.
The floor includes one packed tower shape per greedy batch and 29 bytes
of fragment evidence per pair and cross token, plus the structure inputs.
Only one output block is held. Predict 12–34 warm CPU-s, 8–26 first-block
CPU-s, 22–72 wall-s total, and 0.9–2.5 GiB sampled anon. Use one worker
and one affinity core, zero GPU and an 85 s cap.

Cold-producer job 22053 used 4.64 scoped CPU-s, 4.71 wall-s and .53 GiB
sampled peak anon. All 8,192 dense/sparse fingerprint records matched.
All 128 checks against the served fingerprint and graph producers
passed. Parse cost .421 CPU-s. Dense Morgan, atom-pair and torsion cost
.282, .452 and .343 CPU-s, plus .127 for packing. Sparse generation
and packing took .717 and .288 CPU-s. The sparse change would save
12% including the same parser. Legacy graph feature assembly alone
took 1.449 CPU-s. The H1 cache census found 1,683,001 fingerprint and
1,573,933 graph misses before the full fill. The shared-cache row
changes also include concurrent appends. Native materialization logs
record 408 fingerprint and 382 graph chunks.
[Cold producer script](data/tmp/pipefast_20261120/profile_inverse_producer.py) · [Cold producer receipt](data/tmp/pipefast_20261120/inverse-producer-profile.json)

Read-only job 22056 profiled 16 warm H1 native blocks with 122,915
candidate slots, 108,196 per-block distinct structure visits,
1,654,893 pairs, 38.14M fragments and 4.570 GB of produced tensor
payload. One thread used 17.35 wall-s and 15.91 CPU-s. The first block
cost 8.86 CPU-s. The whole scoped job used 25.27 CPU-s and 1.12 GiB
sampled peak anon.

| Warm host part | CPU-s | Wall-s |
|---|---:|---:|
| Pair fragment matching | 6.93 | 7.07 |
| Fragment enumeration and legacy mass sort, including graph gather | 4.70 | 4.77 |
| Tower collation, including store reads | 3.11 | 4.31 |
| Other block preparation | 1.18 | 1.20 |

Pair matching and fragment preparation were 73% of sampled warm CPU.
The single-collator timings exclude process handoff and GPU overlap.
On the cold path, ship exact reusable cache inputs before changing the
fingerprint representation. On the warm path, measure whether moving
ion and hydrogen-shift target construction out of the pair loop and
searching sorted target windows together saves CPU at identical match
codes, mask unions and statistics. The H1 scorer and caches were
unchanged.
[Native host script](data/tmp/pipefast_20261120/profile_inverse_h1_host.py) · [Native host receipt](data/tmp/pipefast_20261120/inverse-h1-host-profile.json)

