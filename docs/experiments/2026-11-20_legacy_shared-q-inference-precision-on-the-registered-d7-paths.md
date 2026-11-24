---
date: 2026-11-20
line: legacy
arm: shared-q-inference-precision-on-the-registered-d7-paths
status: legacy
result: only all-FP32 passes the .006 nat cross-device gate on D7 paths (BF16 CUDA max .51 nat; each BF16 island fails); FP32 costs 2.39x sampler (.442 -> 1.058 s) and 2.74x teacher; FP32 reread flips 74 of 2,420 F+.1q crossings, native RR +.00001973
topics: speed, kaggle-serving, writer
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19632 at b2b89c7b
---
### Shared q inference precision on the registered D7 paths

Use the 18 frozen paths, 75 ordered acquisitions, 775 active targets and
step-15000 A checkpoint from denovo D7. Compare native unmasked teacher
scores separately from the formula-masked teacher and forced-token
incremental sampler, which must share the same mask and EOS convention.
Use full CPU/FP32 and CUDA/FP32 under highest matmul precision as the
reference, then isolate encoder, decoder, logits, attention and KV
precision. Test BF16, FP16 and FP32 CUDA high as short-precision controls.
Predict 9–24 CPU-s for the CPU pair (minimum ~4), <1 GiB scoped anon
vs .35 GiB, no GPU. Predict 18–65 s wall for CUDA with ten eager modes,
about 8–42 GPU-s versus ~4 GPU-s of conservative packed matched
attention/projection service, 15–50 CPU-s vs 6 and 1.8 GiB scoped
anon vs .45, 1.1 GiB device vs .3. Lease 90 s with the allocator
override. Time encoding, teacher and incremental paths independently.

22150 completed in 5 queue wall-s, 5 CPU-s and 1.5 GiB scoped anon.
The D7 BF16 CPU same-path maximum reproduced .49263 nat. Native
CUDA same-path reached .51392 in BF16 and .08155 in FP16. Full
IEEE FP32 reached 2.33e-5 on CUDA and 2.84e-5 on CPU. Against
FP32 CPU the maximum was 3.97e-5 nat for CUDA IEEE FP32 and
.05024 for CUDA FP32 high. Widening the entire decoder reduced the
same-device maximum to 4.09e-5, but its BF16 encoder still left
.25045 nat versus CPU FP32. FP32 attention, logits, caches and all
linear projections while using lower precision attention were
insufficient as individual interventions.

Before queueing mixed diagnostics, reverse the search:
start with the passing IEEE FP32 path and narrow one named region
at a time. Compare teacher and incremental scores against both
one another and CPU FP32. Predict 4–15 queue wall-s, 1.2–5.0 GPU-s
versus about 1.2 s of scheduled path work, 4–14 CPU-s vs 2 minimum,
and 1.6 GiB scoped anon vs .45 minimum, 1.1 GiB device vs .3.
Lease 30 s. This eager check selects arithmetic for a separate
compiled path and production-shape cost gate.

22156 narrowed each FP32 region independently. Every tested BF16
island failed the cross-device .006 gate. Maximum per-path deviations
were .02878 for encoder K/V projections on the decoder cross cache,
.04388 for encoder attention projections, .04819 for encoder FFNs,
.07109 for remaining-count projection, .07420 for all SDPA calls,
.13504 for decoder FFNs, .27961 for initial input projections and
.53463 for the final tied output projection. All-FP32 is the only
tested mode that passes. Add a reader opt-in that disables autocast
under highest matmul precision and retains FP32 token NLL payloads.
Keep archived AMP readers on their existing format and arithmetic.

Before queueing the compiled comparison, fill the actual 512 by 56
teacher bucket with repeats of the 18 D7 paths and benchmark the
usual 512 by 162 sampler with a fixed D7 acquisition. Compare all 18
teacher totals and a forced 54-target trajectory using the same
production KV workspace. Keep same batch/capture/replay extents in
both modes and measure cold setup and steady read independently.
Per arm predict 35–240 wall-s with compilation, at least .5 GPU-s
for a sampled tape and up to 10 GPU-s combined steady compute,
.015–.095 CPU-h versus .003 minimum and 4.5 GiB scoped anon versus
.5 minimum. Expect up to 9 GiB device because of static FP32 state
and self-KV buffers versus .65 GiB model and live state minimum.
Lease 285 s for each arm with the allocator override. The FORCE
comparison uses the sampler's own formula mask and FP32 log-probability.

Before selecting margin rereads, join the frozen policy trace to
ordered bag scan counts and archived q/F scores. Select same-formula
crossings within 2 × (.06 × scans + .1 × 1.2) nats for F+.1q and
within 2.4 nats for standalone q versus the canonical truth. The
radii round up the measured F per-view .05241 and D12 q per-path
1.117 maxima. The empirical screen leaves other checkpoints and populations open. Keep native paths and held
rosters, and re-read exact endpoints only. The A′ fitted safe policy
acts on calibrated probabilities and origin statistics, so proximity
of direct F+.1A′ evidence is a diagnostic for its raw evidence. The safe policy also needs a replay. CPU predict 1–6 s, minimum
one projected scan of touched Parquet columns, .5 GiB anon vs .1
and zero GPU.

The margin screen used .47 CPU-s and .45 GiB scoped anon. It selected
2,420 of 4,942 supported F+.1q crossings and .09356 of .16738
allocated judge debit. The direct F+.1A′ diagnostic selects 2,149
crossings. Standalone c2 q selects 68,247 truth/rival comparisons,
with many shared endpoint scores. Price one exact reread of each
distinct needed (qid, drawing) endpoint and one F read per distinct
physical graph/scan. No reread goes into an existing store.
For c2 expect 30–100 s wall with three FP32 token buckets, about
16 GPU-s actual steady versus 5 GPU-s packed AMP service, .015–.04
CPU-h vs .008 minimum and 3.2 GiB anon vs .6 minimum. Lease 130 s.
For F predict 12–45 s wall, 3–12 GPU-s versus ~1 s packed BF16,
.007–.022 CPU-h vs .004 minimum, 2.5 GiB anon vs .4 minimum.
Lease 65 s. For A′ predict 8–34 s wall, 2–12 GPU-s vs ~2 s needed
for encoder and decoder service, .005–.018 CPU-h vs .003 minimum
and 2.4 GiB anon vs .5 minimum. Lease 55 s. Strict FP32 device peak
should stay below 5 GiB in each arm, with model plus live state
floors around 1.0, 1.3 and .8 GiB respectively.

The compiled 512 × 56 teacher batch took 35.0 ms in AMP and
96.0 ms in IEEE FP32 (2.74×), including input, returned token payload
and host scatter. The complete 512 × 162 sampled tape took .442 s
and 1.058 s (2.39×). FP32 device allocation was 2.94 GiB versus
1.76 GiB. Cold wrappers took 31 and 32 s respectively. The 18 fixed
compiled teacher paths differed from CPU IEEE FP32 by at most
5.22e-5 nat; the forced longest path using the compiled size-512
sampler differed by 3.29e-5 nat. Native AMP had .3474 and .1171
nat maximum differences on those two comparisons. The verification
uses the sampler's own forced masked score and the teacher's existing
unmasked score against their corresponding CPU references.

Before queueing the fixed-drawing CUDA unit test, expect 3–12 s
wrapper, <.3 GPU-s versus ~.02 minimum, <7 CPU-s and 1.4 GiB
scoped anon vs .35 minimum. Lease 22 s, one CPU fixture and its matched
CUDA peer. Check teacher/step logits, formula-masked path sums and
CPU/CUDA comparison at .006 nats in full FP32.

The first F reread 22162 exited before model initialization because
the prebuild fragment file has null placeholders for later cache
appends. The retry resolves each placeholder against the existing
content-bound MolStore key index and asserts complete coverage
before reading. Same compute prediction and lease.

Before recomputing placement decisions, price a CPU-only join of the
screened evidence and a fixed-fit A′ replay on the union of its
affected bags. Project only the needed columns, rebuild within-formula
and within-origin ranks, and require the cached branch to reproduce
all original prefixes exactly. The FP32 branch replaces only read
endpoints. Thus it tests sensitivity to the verified changes while
leaving unmeasured scores and decoder proposals fixed. Predict 2–9
CPU-s with .85 GiB scoped anon vs .2 and no GPU.

The c2 key-representative table excluded 16 exact drawing endpoints
used by 66 trace comparisons. Recover only these from the original
release token banks and held query acquisitions. Predict 2–12 s
wall, <1 GPU-s versus ~.05 minimum, 2–8 CPU-s and ~1.8 GiB anon
versus .5 GiB. Lease 20 s. The existing c2 key-representative read
does not need repeating.

#### Which BF16 decisions change on the screened reread

| Receipt | IEEE FP32 reread | Effect on the same inputs |
| --- | ---: | --- |
| [F+.1q displacement trace](data/tmp/toys_20261119/astra/challenge_f0_placement/displacement/trace/RESULT.md) | 2,420 screened crossings | 74 strict sign flips, carrying .00425 of original allocated judge debit. Largest old flipped margin .078 nat. This compares raw within-formula evidence, prior to quantile-to-slot placement. |
| [F+.1A′ alternate scorer](data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/evaluation/RESULT.md) on the same trace | 2,149 screened crossings | 43 strict sign flips, carrying .000891 of original allocated judge debit. Largest old flipped margin .0746 nat. |
| [A′-scored safe placement](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/APRIME.md) | Frozen fits and original admissions on 699 touched bags | Cached inputs reproduce all 699 issued prefixes. FP32 replacements change 42 prefixes and two truth RRs, shifting native RR by +.00001973 on the original denominator. This remains inside the original paired interval and leaves the decision to hold unchanged. |
| [c2-rank standalone conditional q](data/aligned/c2tables/v1/eval/read.json) | 68,247 screened truth/rival comparisons | 2,745 strict sign flips and one additional tie-status change. Holding the other scores fixed changes truth position on 843 of 2,607 truth-supported bags and RR@25 on 431, with conditional mean RR@25 +.00302. This is a sensitivity replay of the standalone q arm, without learned-head refitting. |

The screen found a c2 margin change of up to 2.688 nats, which exceeds
the empirical 2.4-nat screening radius. The receipts cover screened rows and leave the unmeasured tail open. The A′ figure holds the learned fits and unselected physical
scores fixed. The old run discarded the sampled token tapes, so an
exact teacher re-read cannot reconstruct its distinct-path sampled
probability or a new proposal roster.

The separate [matched-quota c2-rank receipt](docs/history/c2rank-discriminative-2026-11-20/quota_precision.json)
already covers 1,347,720 raw scores with a BF16 encoder and FP32 decoder.
It measures −.00062 native judge at the released 118-peak quota. This
reread uses FP32 in both stages, keeps the archive's quota, and tests
only the explicitly screened scalar and placement decisions.

The c2 read 22161 used 71,846 canonical endpoints, 3.29M targets,
165 batches and 53.55 s in the reader. Its wrapper took 67 s, 79 CPU-s
and 1.6 GiB scoped anon. The 16 remaining native drawings read in 4 s
(22170). The F reference wire path reused 8,687 distinct physical
graph/acquisitions for 3,831 endpoint bags, in 41 batches (22166,
9 s wall, 13 CPU-s, 2.1 GiB anon). A′ reread 2,750 endpoints in 5 s
(22163). The policy/standalone ranking replay took 4.12 CPU-s
and .95 GiB scoped anon. The matched fixed-drawing CUDA and CPU
tests both passed in 22165.

Use `fp32=True` on TokenReader, ListReader or the aligned Decoder
with `torch.set_float32_matmul_precision("highest")` before capture.
The precision opt-in keeps the returned teacher tokens in FP32.
For F, `fread.fp32_wire_reader` uses the existing wire, scatter and
materialized graph inputs with autocast disabled. New reference
results are experiment scratch. The frozen production AMP defaults
and durable BF16 stores keep their existing numerical identities.

[D7 CPU](data/tmp/q_precision_20261120/cpu.json) ·
[D7 CUDA](data/tmp/q_precision_20261120/cuda.json) ·
[Precision regions](data/tmp/q_precision_20261120/mixed.json) ·
[Native AMP shape](data/tmp/q_precision_20261120/runtime-bf16.json) ·
[Native FP32 shape](data/tmp/q_precision_20261120/runtime-fp32.json) ·
[Selection scope](data/tmp/q_precision_20261120/margins.json) ·
[Endpoint and decision replay](data/tmp/q_precision_20261120/replay.json)

[Audit driver](data/tmp/q_precision_20261120/audit.py) ·
[Mixed arithmetic driver](data/tmp/q_precision_20261120/mixed.py) ·
[Compiled comparison driver](data/tmp/q_precision_20261120/runtime.py) ·
[Selection driver](data/tmp/q_precision_20261120/margins.py) ·
[Exact endpoint driver](data/tmp/q_precision_20261120/reread.py) ·
[Decision replay driver](data/tmp/q_precision_20261120/replay.py)

The largest old standalone c2 margin that flipped was 2.093 nats.
Absolute old-to-reference p50/p99/max was .115/.624/2.094 nats
over the main c2 endpoint read and .118/.641/1.045 for A′. For
the screened F endpoint bags it was .00196/.01664/.03406 nats.

[Screened F+.1q pairs](data/tmp/q_precision_20261120/f0-close.parquet) ·
[Screened F+.1A′ pairs](data/tmp/q_precision_20261120/aprime-close.parquet) ·
[Screened c2 pairs](data/tmp/q_precision_20261120/c2-q-close.parquet) ·
[FP32 F endpoints](data/tmp/q_precision_20261120/f0-fp32.parquet) ·
[FP32 c2 endpoints](data/tmp/q_precision_20261120/c2-fp32.parquet) ·
[Remaining 16 c2 endpoints](data/tmp/q_precision_20261120/c2-extra-fp32.parquet) ·
[FP32 A′ endpoints](data/tmp/q_precision_20261120/aprime-fp32.parquet) ·
[Resource receipts](data/tmp/q_precision_20261120/endpoint-resources.json)

