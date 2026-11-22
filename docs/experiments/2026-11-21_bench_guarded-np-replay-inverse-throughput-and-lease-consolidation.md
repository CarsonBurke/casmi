---
date: 2026-11-21
line: bench
arm: guarded-np-replay-inverse-throughput-and-lease-consolidation
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### 2026-11-21 — Guarded NP replay inverse throughput and lease consolidation

The signed input census covers 1,488 development bags, 10,672 unique
scans, 15,761,480 candidate drawing occurrences, 15,232,483 distinct
graph-cache drawings, 15,231,936 raw IK14s, and 116,664,831
candidate–scan pairs. The shared spectrum/formula stage has 856,768
annotations. The spectrum and graph towers and the 512-d retrieval dot
product factor by input. The full ranker consumes XE and joint scores.
Candidate-conditioned fragment matches and pooling, two cross-attention
layers, and the downstream peak attention and mean/max reductions
therefore still use the pairs. A full-panel molecule cache could remove at
most 3.36% of graph-row occurrences before the existing block reuse.

The 39 native parts can reuse one model and one set of compiled callables
per process. Two parts already have standard score receipts. The remaining
37 fit in eight proposed groups of at most five under the 900 s cap
at the original staging assumptions. The largest group has 18.82M pairs.
The successful early NP parts cost 4.82–5.49 s for restoration, 0.16–0.34 s
for Parquet writes, and approximately 4.7–5.2 s of other lease overhead.
Compilation and CUDA graph capture are inside the score timers. A
same-pack cold-to-warm comparison on held catalogue evidence saves
17.75 s including first-use and residency effects. The grouped catalogue
job 22483 had already exercised the multi-part checkpoint-reuse path.
The proposed packing groups would save about 5.4 GPU-min in modeled
fixed startup alone relative to separate pending leases. The new slow
part rate requires recomputing individual group limits before admission.

The current 4,096-pair and 4,096-molecule chunks use BF16 autocast with
FP32 retrieval and reductions. Earlier NP reads filled 97–98% of pair
slots and 97–99% of molecule slots. The new 2.70M-pair true NP pack
fills 97.9% of pair slots and 71.0% of molecule slots. It carries 9.77 GB
of staged inputs. The old steady held catalogue GPU trace spent 2.79 s
on pageable H2D and 1.36 s on kernels over a 4.70 s GPU span.
Job 22653 found that lossless sparse fragment staging cut held catalogue
pack bytes by 37–39%, passed exact-max and top-64 parity at 4,096, and
raised same-pack warm throughput by 20%. First-touch reads failed to show
a reliable saving. The 8,192 variant took longer and changed XE and joint
head ranks. Dense 4,096 remains the priced path. The 22653 lease cost
130.39 GPU-s.

Job 22657 scored one complete native NP part at 16.1k pairs/s over
167.38 scored s. Its steady NVML GPU busy was 16.8% and memory active
was 11.6%. The earlier NP reads ran at 73.2k and 47.5k scored pairs/s.
The new lease timed out at 260 s on the second pass and could not
qualify prefetch. The fresh timing combines host scheduling, page
residency, changed shape and first-use costs. The low busy fraction
does establish that continuously occupied GPU kernels were not the
limiter. The preparatory native part is retained and cost 414.73 CPU-s
at 1.98 GiB peak anonymous memory.

The modeled exclusive replay costs 28.66 GPU-min base, 2.80 guided
inverse, 20.99–21.18 guarded F, and 2.56 readout. Total is 55.0–55.2
GPU-min including completed successful base work, or 52.8–53.0 pending.
Inserting one measured slow part gives 57.2–57.4. Sustaining 47.5k base
pairs/s gives 68.5–68.7. Projecting the new cold rate across all
unscored base pairs would give 143.5–143.7, a stress case with no
evidence that it is panel-wide. Staying within 60 for total successful
work requires about 61.4k sustained base pairs/s across the remaining
work, or 57.1k with 60 GPU-min of new work. Guided pair demand uses the
exposed NP pilot and the readout lease uses the exposed Enveda pilot.
F uses the clean NP top-500 capacity and clean checkpoint timing.
The price excludes failed attempts and donor training. The donor base
ranker and streamed held-fold scores are sealed. No production replay
leases were submitted.

[Signed price](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/price.json) ·
[Input census](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/census.json) ·
[Grouped lease plan](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/grouped-replay-plan.json) ·
[Fresh NP native part](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/np-timings.json) ·
[Warm performance and parity](data/tmp/bench_20261120/refit/whole-source-v2/np-series/inverse-fast/profile-summary.json)

