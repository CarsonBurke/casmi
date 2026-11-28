---
date: 2026-11-28
line: np-denovo
arm: prefix-decode
status: completed
result: "Grouped clean draw and blind issuance completed in 21m00s on W1 far C3 (410) and z_np (204). Cached chemistry replay preserved all 20 outputs byte for byte in 96.34 s admitted and 11m55s from launch."
topics: writer, generation, speed, eval-protocol
scratch: data/tmp/np_denovo_20261128
---

## 2026-11-28 · Decode and issue successive budget prefixes

Job 29359 queued 1,495 s and spent 661 s in scope before timing out
with two z_np routes missing. The completed W1 budgets took 30.1, 57.4,
111.2 and 226.4 s at 64, 128, 256 and 512 draws. It peaked at 2.35 GiB
anonymous and 3.41 GiB process VRAM and reported 86.5% GPU busy over its
lease. The partial token tapes lack a signed decode manifest.

Draw and encode each formula route once at 512 total samples per bag.
Take successive per-route prefixes at 64/128/256/512 on the same draw
stream. Time each additional round block through host readback and charge
the common preparation, cross-KV projection, and query gathering once to
each prefix. The clean baseline and NP arm share this timing method,
formula routes and W1/z_np tapes. Chemistry keeps exact key results
across the successive frontiers and charges their cumulative wall time.
The smaller budgets can change individual samples compared with the
separately seeded old smaller runs. Their count, formulas, grammar and
proposal ranking policy stay fixed. Keep truth keys sealed during
decoding and issuance.

The decode floor is 613 active bags times 512 attempts or 313,856
attempts, 64-bit matched input and formula verification, one
spectrum/context encode per route, then autoregressive token updates and
host transfer. The old run did 588,480 scheduled attempts. Estimate
350–410 GPU-wall seconds plus 30–55 s for setup, capture, tape write and
proof, with peak anon 2.4–2.7 GiB and device 3.4–3.8 GiB. Reserve 3.5 GiB
host, 4.25 GiB VRAM, four CPUs (old peak 3.6), and a 540 s attempt cap.
Both runs use width eight with 32 queries per grouped KV workspace.

For CPU issuance, the lower bound is the adaptive top-48 unique-key
frontiers and required native prefixes, certifying each distinct spelling
once per panel. Only 313,856 raw attempts need to be read. Expect 400–1,800
CPU-s at measured generated-key costs of 13–30 ms on reached unique
spellings and 120–520 wall seconds on four CPUs. Expect 1.4–2.4 GiB
anonymous including four chemistry workers. Reserve four CPUs,
3.25 GiB host, zero VRAM and a 12-minute attempt cap. Report queue wait,
decode, issuance and launch-to-blind-output wall time separately.

## 2026-11-28 · Test grouped width under shared GPU load

Job 29438 waited 367.3 s. Warming the first width-eight graph took
3.1 s. The first 128 W1 queries for its 320-draw route took 138.9 s,
versus 41.7 s in the previous width-eight run. At inspection the card
reported 99% busy. A process sample attributed 14% SM activity to the
decode and 56% and 28% to two concurrent processes. Width-eight replay
could not meet the 30-minute read under that load. Cancelled before a
complete route. Preserved the stage log and physical prompt maps.

Measure warm width 8 and 32 in ABBA order on 128 evenly spaced native
W1 prompts, four query batches of 32, and 64 draws per prompt for each
of four legs. Per budget, bill an entire last draw block and use just
the requested prefix of its outputs. Formula hypotheses, grammar and
generation policy are common. Profile both widths in one scope and reuse
each capture across adjacent legs. Report each leg's preparation, capture
and warm sampling times. Floor: 32,768 requested draws plus the warm
capture reads. Under the observed contention, width eight projects ~28
s per leg and width 32 projects 12–22 s. Expect 100–200 s total plus
cold width-32 capture. A width-32 self-KV buffer adds about 1.90 GiB
over the observed width-eight 3.41 GiB process peak. The loop closes
the old-width workspace before opening another. Reserve 3.5 GiB host,
6.25 GiB VRAM, four CPUs and a 6-minute attempt cap.

Job 29459 waited 548.1 s and completed the scoped experiment in 60 s.
Per 8,192 warm draws, width eight ran in 7.75/7.81 s and width 32
in 3.38/3.37 s, a 2.31× mean speedup under this interleaved load.
Trial warmup separately cost 3.51/11.32/0.75/1.81 s. Peak anonymous
host memory was 2.5 GiB, and process VRAM peaked at 4.7 GiB.
The timed trials make no exact-key or recall claim.

## 2026-11-28 · Group query rows by formula size

The archived EOS positions imply a padding bottleneck. In a 0.089 s
host audit of the 29359 tapes, W1 route-1 EOS steps were 44/83/139
at p50/p90/p99. For a heavy-count sorted Q32 partition, width-32
lockstep chunks on the existing outputs fall from 760/308/152 to
442/176/86 across W1 routes and from 466 to 313 on the completed z_np
route. Width-eight declines of 42.2/43.3/42.6% and 33.4% follow the
same shape. These are replay-work estimates from immutable token
tapes. The larger-width draw grouping and future draw seeds produce
a different set of stochastic examples.

First interleave native-order and sorted width-32 groups on 128
native W1 prompts with 64 draws per leg, in ABBA order. Restore the
frozen qid order in each archive and bind the grouping policy in the
paired report. Continue to both full blind panels in the same GPU
lease. Expected profile wall 12–25 s plus capture, full decode
140–280 s under varying load. The floor is 313,856 production attempts
plus 32,768 profiling attempts, at the measured ungrouped 2,423
draws/s before sorting and heavier z_np profiles. Use 3.25 GiB host
and 5.25 GiB VRAM above the observed 2.5/4.7 GiB peaks, four CPUs,
and an eight-minute cap. CPU issuance uses the separately registered
successive-prefix exact frontier.

Job 29481 waited 0.032 s and completed the full grouped-width decode in
167.925 s. Prepare/max-decode wall was 12.72/69.87 s on W1 and
1.28/44.56 s on z_np. The grouped/native width-32 ABBA read took
3.77/4.16/4.13/5.75 s per 8,192 warm draws. The grouping comparisons
change sign by order, so the timing evidence for grouping alone remains
inconclusive. Peak anonymous host usage was 2.3 GiB and process VRAM
was 5.2 GiB. The signed decode artifact covers all 410 W1 C3 queries
and all 204 z_np queries (203 with active routes). Width-32 charging for
the 64/128/256/512 requested prefix sizes is 128/160/256/512 attempts.

CPU issuance 29494 waited 9.367 s. W1’s first three frontiers reached
disk at around 98, 186 and 305 s from CPU admission. The next frontier
and the unopened z_np frontiers can push the attempt into its original
720 s scope limit. Extend the same live attempt to 900 s, preserving
issued work and keeping the launch-to-result ceiling at 1,800 s.
At the decision read, anonymous memory peaked around 2.99 GiB and
cgroup memory-full pressure averaged 0.11% over 60 seconds.

W1 completed in 439.99 cumulative chemistry seconds, with incremental
frontiers at 97.82, 88.34, 118.87 and 134.97 s. At 572 s from CPU
admission, the first z_np frontier had spent at least 128 s and was
still active. A z_np phase of four frontiers at these measured costs
can exceed the 900 s total issuance cap. Raise the same attempt to
1,260 s. Decode plus issuance queue and the revised cap total less
than 1,438 s from this launch. Chemistry keeps the same signed input
and exact frontier policy.

## 2026-11-28 · Blind release and elapsed wall

CPU job 29494 succeeded. Scoped wall was 1,081.953 s, CPU work
3,649.72 s across the four granted CPUs, and peak anonymous host
usage 3.02 GiB under the 3.25 GiB cap. The total from submitting GPU
job 29481 to publishing the issue receipt and exiting CPU job 29494
was **1,259.938 s (21m00s)**. It includes 0.032 s initial GPU queue,
167.925 s GPU decode with the width-32 grouping profile, 0.661 s
handoff, 9.367 s CPU queue, and the full issuance and cache publish.
This was the grouped clean blind iteration. The earlier abandoned
width-eight attempt and separate width profile had their own
admission and timing results above.

| Panel | Raw prefix | Prepare s | Decode s | Cumulative chemistry s | Total ms/query | K16/K48 offer coverage |
|---|---:|---:|---:|---:|---:|---:|
| W1 C3 | 128 | 12.72 | 23.14 | 186.15 | 541.5 | 408/269 of 410 |
| W1 C3 | 512 | 12.72 | 69.87 | 439.99 | 1,274.6 | 409/408 of 410 |
| z_np | 128 | 1.28 | 14.63 | 263.92 | 1,371.7 | 200/159 of 204 |
| z_np | 512 | 1.28 | 44.56 | 634.64 | 3,335.7 | 203/202 of 204 |

The offer coverage columns count queries with enough distinct eligible
keys. Truth keys remained sealed, so there is no reach or treatment
result here. Exact certification and normalization dominate the current
clean wall. At the largest W1 prefix, 80,883 of 100,320 checked draws
matched their route formula, which bounds a possible savings from
moving formula rejection before expensive metric-key normalization.
Panel archive reads were 0.051 and 0.042 s. The released artifacts are
the [decode receipt](../../data/tmp/np_denovo_20261128/clean-decode-grouped/decode.json)
and [issue receipt](../../data/tmp/np_denovo_20261128/issue-clean-grouped/issue.json).

## 2026-11-28 · Streaming issuance prediction

The repository search for `metric-key` found the shared cache read in
[makefast-eval](2026-11-28_makefast-eval_c2-identity.md). The live
evaluator uses the same digest-verified cache. Exact formula and
canonical output still need one parse per distinct frontier spelling.
For the combined run, routes 1 and 2 decode first. A query batch becomes
eligible for exact chemistry as soon as route 0 produces its tape.
Each route keeps its own seed, draw positions, groups and prefix accounting.

On the frozen grouped clean decode, predict identical offer and count
tables at all four budgets. With the original issuance's keys in the
shared store, predict at least 95% key hits and less than 180 s
CPU-admitted wall with four CPUs. The lower bound is parsing and
canonicalizing the unique frontier spellings once, reading the cached
keys and writing the eight pairs of offer/count tables. Old-issued
totals bound the frontier work above at 136,019 draw certifications.
Forecast at most 0.2 CPU-hours, 3.1 GiB anonymous plus file pages on
the cached replay, with a 4.5 GiB cap.

On the first plateau-qualified treatment, predict less than 1,500 s
admitted wall for the combined stage with four CPUs. Four workers
share the grant with the decode process, then use it for the exact
chemistry tail. GPU time has to cover 313,856 requested draws with shared
encodings and KV, projected at up to 180 s. The clean cold chemistry
comparison took 3,649 CPU-s (1.01 CPU-hours). The treatment may incur
similar cold misses, with the z_np chemistry mix the largest uncertainty.
The working-set floor is the live decoder (2.32 GiB measured anonymous
in the clean run), resident chemistry workers (about 1.8 GiB above the
coordinator), and about 70 MiB of immutable token tapes. Forecast
5.0 GiB anonymous and up to 8.4 GiB VRAM for the posterior-conditioned
decode. The first combined reservation is 6.5 GiB host and 9 GiB VRAM.
Report scoped peaks, decode wall, chemistry work, and drain separately.
The paired per-query time continues to charge the sum of prepare,
decode and the successive exact frontiers. It gives no per-prefix credit
for concurrent work on different query batches.

Release the live MLQ VRAM declaration when the decoder returns and
PyTorch has no reserved pages. The daemon still charges any driver
context it measures. This leaves CPU admission in force for chemistry.
The archived serial control remains the reference for the first
matched-draw read. Match per-query time only when both issue receipts
use the same pipeline, and record the cache hit rates beside the costs.

## 2026-11-28 · Warm replay of the frozen clean tape

In CPU job 29551, all 20 signed outputs matched the first issuance
byte for byte, including every offer and count table at all four budgets.
Exact issuance took 88.36 s (W1 53.36 s, z_np 34.76 s), compared with
1,081.95 s admitted for the clean original job. The replay used
135.59 CPU-s and peaked at 2.90 GiB anonymous. Admission took 618.41 s,
the full attempt 96.34 s, and launch to receipt plus exit 714.75 s
(11m55s). The shared store served 96,423 of 116,366 distinct per-panel
lookup spellings (82.86%, below the predicted 95%). This compares a
warm replay and the original issuance of the same draws. Fresh NP
generation can still incur cold chemistry. Parallel GPU/CPU stage
walls remain to be measured on the first plateau-qualified read.

The 11 focused tests passed in 7.20 s (10 s admitted) in job 29550.
They cover exact rank invariance to batch order and size, cached versus
uncached key/formula/canonical output, cache generation checks, and
unmodified clean ranking.
[Replay receipt](../../data/tmp/np_denovo_20261128/issue-clean-cached/issue.json)
