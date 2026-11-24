---
date: 2026-11-19
line: legacy
arm: t-d-frozen-f-selected-prefix-steering-on-a-s-clean-z-misses
status: legacy
result: fixed F-prefix steering fails its gate: 4 raw / 3 retained hits vs fresh restart 4 / 1 and A-prefix 2 / 0 (needed +5); uniform MRR@25 .003419 vs restart .005000; arm closed
topics: generation, forward-model
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15448 at b2b89c7b
---
### T-D · Frozen F-selected prefix steering on A's clean-z misses (2026-11-19)

The frozen known-formula panel contains 100 NP-like and 100 other clean-z misses from A's
archived 512 draws. Each arm adds 512 draws. The arms are a fresh A restart, equal
allocations to stems selected by the archived A order, and the same allocations selected
by native F scores. Both stem rules use the same finite-F, spellable roster and a common
blind length per query. The new decoder uses the RNG-fixed aligned d20266e and retains
raw tokens and path log probabilities. Prefix state is evaluated once per stem and copied
to its 64 sampling lanes. Unavailable stems fall back to the identical restart.

Preflight: 199/200 have both stem menus and all 199 differ. D1's nine known truth paths
start with a selected stem on 24 A and 27 F queries. This is limited spelling support
against a fixed blind intervention.

| Source | Fresh A raw / retained | A prefix raw / retained | F prefix raw / retained |
|---|---:|---:|---:|
| NP-like, 100 | 1 / 1 | 1 / 0 | 0 / 0 |
| Other, 100 | 3 / 0 | 1 / 0 | 4 / 3 |
| All, 200 | 4 / 1 | 2 / 0 | 4 / 3 |

Retention caps each arm at its highest 32 incremental competition keys by A's summed
probability over distinct, actually sampled spellings. The F and restart raw hits
are disjoint. The F prefix yields two more retained hits than restart and three more
than the A-prefix control, below the prespecified +5 versus both. It uses .697 times
the restart's evaluated lane-steps. The NP-like cell supplies zero F-prefix hits.
The fixed lexical-prefix steering policy fails the advancement gate. This leaves
query-dependent continuation values and non-lexical masks open.

Job 21770 used 224 s of queue reservation, 168.58 scoped CPU-s, 2.135 GiB process RSS,
1.889 GiB scoped anonymous peak and 1.714 GiB allocated device peak. CPU and anonymous
memory exceeded prediction; host scheduling, compiled setup and gather have not been
separately measured. A-prefix arm wall includes the first width-eight kernel compile.
The A, F and restart arms executed 5.25M, 5.31M and 7.62M model lane-steps respectively.
Their balanced panel is a deliberate NP oversample relative to all 564 misses.

The 224.40 s wrapper time reconciles to 169.96 s across the three arm timers
(59.17 restart, 63.58 A-prefix, 47.21 F-prefix), 2.04 s first graph setup and
52.41 s outside those timers. The latter covers startup, weight/pack loading,
evidence and encoder work, cache updates and final tape publication. No trace
splits these components. The 16.36 s A-prefix minus F-prefix wall gap includes
first-use width-eight compilation and different per-query execution; it is
not an isolated compile measurement. The arm timers combine decoder / attention /
KV traffic, short prefill loops, CUDA graph launches, active-lane polling and
host transfer. Actual paid work was 18.116M suffix and .063M width-eight prefill
positions. Scaling the original 12 s dense-only floor to that schedule gives
about 15.36 s. F verification was a separate lease.

The arms already shared one process, spectrum encode, width-512 decode workspace
and width-eight one-token prefill kernel. The 8/16/24-token stem lengths vary
Python loop count while keeping the prefill kernel shape. A 32-query encoder
block and its 8-query tail can have different compiled shapes. For a future
different steering arm, bind a verified Inductor cache, use a single encoder
block shape including the tail, and separately time load, first encode/compile,
prefix prefill, steady graph replay, and tape copy/flush on the real job. Fixed
prefix steering failed its gate and is closed. The follow-up four-query RR
read was skipped. The archived four-hit contest below is descriptive and
does not reopen the arm.
[Lease accounting](data/tmp/td_20261119/cost_reconciliation.json).

Keying parsed 199,302 raw lexical forms once across all arms, more than predicted
but inside the CPU estimate. It used 134.09 scoped CPU-s and .840 GiB anonymous peak;
four normalization workers used 96.25 CPU-s. Graph SIDs for the four retained-hit
queries took 5.41 CPU-s via the current indexed cache. Exact F preparation matched
all four archived bags and needed 316 unique physical query/drawing pairs, or 1,587
graph/acquisition views, after cached reuse. This all-miss cohort measures standalone
reach and F credit while holding the original competitors fixed.
[Protocol](data/tmp/td_20261119/PREDICTIONS.md) ·
[Raw decode receipt](data/tmp/td_20261119/decode.json) ·
[Natural reach](data/tmp/td_20261119/reach.json) ·
[Retained candidates](data/tmp/td_20261119/proposals.parquet) ·
[F preparation](data/tmp/td_20261119/f0_prepare.json).

The raw-token audit found 24 correct draws covering 10 distinct target/trajectory pairs.
Six distinct paths overlap a traversal from D1. Those paths account for 20 draws, contrary
to the forecast that most found paths would be outside the nine cached traversals. The
largest absolute score difference between teacher-forced and incremental masking on
these six paths was .4445 nat. This is parity evidence on reached trajectories only.
The audit reused lexical and identity caches; it used 11.85 CPU-s, .664 GiB RSS and
.483 GiB anonymous peak. The whole lexical-table load and scalar cache lookup contributed
to memory above forecast. [Actual successful draws](data/tmp/td_20261119/hit_paths.parquet) ·
[Audit receipt](data/tmp/td_20261119/hit_paths.json).

The final independent-of-A F contest includes the full same-formula catalogue and
original A writes. F-selected additions placed at ranks 2, 8 and 17, all on non-NP
queries. The restart's sole retained answer took rank 1 on an NP-like query.
Uniform MRR@25 over all 200 misses was .003419 F-prefix, .005000 restart and .000000
A-prefix. F-prefix minus restart was −.001581. Every retained truth earned credit;
this exceeded the prediction that one would fall outside 25. F was also the parent
selector, and the archive-miss panel supplies no mixed-list displacement estimate.

Job 21795 scored all 1,587 graph/acquisition pairs in 71.40 s of reader wall, with
zero unread. The 90 s lease ended before its separate CPU publisher finished. The
two cold graph buckets took 41.5 s and 5.0 s to reach first batch; the six batches
themselves were small. The CPU publisher verified the complete saved shard and
recovered 316 finite bag scores in 2.61 CPU-s, without another GPU lease. The final
CPU evaluator fixed a historical roster helper that had scanned the entire write
archive for a subset request, and took 2.51 CPU-s, .409 GiB process RSS and .096 GiB
anonymous peak. [Exact RR rows](data/tmp/td_20261119/rr.parquet) ·
[Endpoint summary](data/tmp/td_20261119/evaluation.json) ·
[Complete F read](data/tmp/td_20261119/f0/read_0.json) ·
[CPU score publication receipt](data/tmp/td_20261119/f0/publication_usage.json).
