---
date: 2026-11-25
line: c3-iterate
arm: neural-formula-scorer
status: completed
result: "Fitted-K5 writer vs direct MSG raises z_np Top-25 22→27/204, MRR +.00874 [−.01996,.03189], and z_other 3→30/534, +.03861 [.02405,.05486], zero drops."
topics: shortlist, neural-ranker, c3-absent-truth, eval-protocol, shortcut-leakage
code: scripts/editsearch/c3_neural_score.py
scratch: data/tmp/c3_neural_portfolio_20261125
---

## 2026-11-25 · Native comparative scoring of the blind mixed slate

The [formula and MSG slate](2026-11-25_c3-iterate_neural-formula-catalogue.md)
adds 19 and two exact keys over the guarded fitted slate. The signed
[E2E experiment](2026-11-25_gemini_isoformer-e2e-v1.md) has no clean-z
raw candidate read. Its strict gate uses separately nominated NP500
true and permuted tables. Job 26248 emitted both, and CPU reader 26249
exited on importing the repository scripts. Reuse those outputs.
Repeat only the true-permutation endpoint through its original reader
on the CPU with the repository import path. The expected gate is
MRR@25 <= .11 on all 500 NP500 queries. The required work is 32k scores
per view and a per-query rank read. Expect 4–12 wall-s, 2–6 scoped CPU-s
(floor 1) and .4–.9 GiB anon (floor .3), with two CPUs and 2 GiB cap.
Do not start an E2E clean-z GPU read if the gate fails.

The new native score stage shares a graph store and physical count tape
for the distinct union of candidate drawings. Formulas belong to the
issued row, and every bag is an unchunked full list with no source
columns, scalar evidence or donor inputs. Retain the label-free
pre-writer ABSENT value on the fitted plus MSG slate. Evaluate
P(ABSENT) versus exact issued support, also by occupied width and
paired writer conversion. Empty, unreadable and unscored bags stay in
the denominator. Expect a majority of the 21 extra MSG truths to
reach the top 25 and positive MRR delta in z_np.

CPU graph preparation has one cache lookup per exact spelling and one
collation per distinct packed drawing and physical scan. Expect
20–30k drawing-query rows and 25–110k physical pairs, 25–150 CPU-s
(minimum 12), and 1.1–2.9 GiB peak anon (minimum .7). Use four CPUs
and 4.5 GiB cap. GPU work is one count per unique pair and one
comparative score per issued physical row in each bag. Price that
lease from CPU geometry and the same head's held profile before
dispatch. If admission fails, record the failed gate and retain the
model-independent nomination and writer diagnostic.

Job 26318 loaded the original reader with the correct import path. That
reader expects an `is_true` column which the score-table ABI omits.
Join the authoritative NP500 DB labels and independently recompute
the actually scored K64 nominee sets from each corresponding Kin2
tape. Keep the full 500 denominator, including queries whose truth is
outside the top 64. This repeats only the control read at the same
resource limit.

CPU 26319 reproduced all 24,787 finite nominations in each control
against the respective Kin2 tape. The exact E2E checkpoint scores
.58986 MRR@25 with right spectra (475/500 truth coverage) and .10348
under true permutation (250/500 coverage). This passes the .11 gate.
CPU score preparation now deduplicates identical within-query drawing
orders across arms. Only a changed comparative bag incurs another
network read.

CPU 26323 sealed 21,246 drawing-query pairs and 72,065 distinct graph-scan
pairs (50.84 million fragment-peak incidences) with 42,915 native candidate
rows after exact identical-bag reuse. It used 18.32 scoped CPU-s and 1.14 GiB
peak anonymous. Of 18,560 distinct drawings, 17,380 reused the common
graph cache. Score the frozen arms in one priority-2 unchunked K128
lease. Use two units per maximum batch for narrow lists and shared
count buffers. The preceding E2E no-RAG reads cost 0.13–0.16 wall-s per
much wider bag. Target 70–180 total warm wall-s with an analytic useful
GPU floor of about 32 GPU-s, plus separate cold compile, and 3–4 GiB
host and 8–14 GiB VRAM. Reserve 5.5 GiB host, 17.5 GiB VRAM, four CPUs
and 7 minutes. Report actual busy and peak. This is a comparative
research read with the original E2E permutation admission.

GPU job 26325 submitted with snapshot `d687e238fd4c`. The exact gate
uses the archived 26248 launch, which names the same checkpoint and
writes the two matched K64 tapes. Its score-table ABI lacks a native
checkpoint receipt. Preserve the [launch metadata](../../data/tmp/c3_neural_portfolio_20261125/e2e-perm-job.json),
[stdout](../../data/tmp/c3_neural_portfolio_20261125/e2e-perm-job.log)
and [late gate](../../data/tmp/c3_neural_portfolio_20261125/e2e-perm.json).
The late clean-z read compares expected-tie MRR and stable Top-25
gains/losses with 2,000 family bootstrap replicates and reports
pre-writer ABSENT by candidate width. Expect 5–30 CPU-s (floor 3)
and less than 1.2 GiB anon (floor .45) over 42,915 native rows and
738 query labels. Use four CPUs, 2.4 GiB cap and zero GPU.

### 2026-11-25 · Count setup retry

Job 26325 exited on first count compilation because isotope table
construction was inside the compiled callback, which tried to trace
the adduct regex. Build the fixed adduct tables before capture, using
the established Omni count callback. The stage produced no candidate
scores. Retry with the same geometry, checkpoint and 7-minute lease.

The retry is GPU 26359 (snapshot `ddef2b25eebe`), with
`c3-neural-after-26359.service` dispatching the late CPU read after
successful exit. The adjacent CPU test run 26360 passed all 23 tests.

### 2026-11-25 · Append only newly issued writer structures

After the base E2E scores and the sealed writer ledger, retain identical
candidate sequences and their scores. Reflink the original packed graph
prefix. Prepare new cached graphs only for new physical writer drawings.
Count only graph-scan pairs missing from the original signed count tape.
Run full comparative context for a bag whose ordered candidates change.
Evaluate paired writer RR and Top-25 gains and losses before and after the
frozen pre-writer P(ABSENT) gate. Use the same no-RAG head, score scale,
capacity and full denominator. Report matches and neutral formula
subsets before interpreting spectrum-conditioned conversion.

At most 35,424 new writer slots are available before exact-key dedup.
Plan 10k–30k added score rows and 25k–120k missing physical pairs.
The lower bound reserves one cache read per distinct new candidate,
one count per missing pair and one comparative read per changed bag.
Expect 40–240 CPU-s (floor 25), 1.3–3.4 GiB anon (floor .8), four
CPUs and 5 GiB cap for the CPU geometry. GPU reserves 5.5 GiB
host, 17.5 GiB VRAM and a 12-minute cap under the same two-unit
native shape profile. Expect 40–260 GPU-s useful work (floor 25).
The final read is one ordered multiarms score join, no new graph
work. Use a 2.8 GiB host cap, zero GPU and a 120 s limit.

The expanded verifier waits for the base GPU 26359 and the writer ledger
at `c3-neural-expanded-verify.service`. Snapshot `a821362df9bb` covers
the append reader and its ordered candidate reuse. The regression tests
include a changed same-formula identity and a reordered bag, both of
which require a fresh comparative score.


### 2026-11-25 · Exact writer conversion stages

The late reader now reports a monotone per-query series from allocated
truth formula to exact raw draw, nomination, finite verifier score and
stable Top-25 rank. It excludes truths available on the original direct
tape or any direct comparator. Report the complete outside-direct pool,
its equal-budget intersection, and the precursor-correct, wrong and
missing-formula slices. These reads use only the already signed score
and draw ledgers after issuance. Predict coverage will exceed raw
conversion and measure whether the next loss occurs at nomination or
ranking. The additional tables are projection-only. The read keeps
the existing 120 s and 2.8 GiB CPU reservation.

### 2026-11-25 · Reattach pending result reads

While 26359 remains queued, move the existing late direct read into
the expanded verifier controller. One controller polls the same
GPU job, writes the late direct read when it succeeds, and waits
for the writer ledger before preparing the appended slate. This
preserves the previous CPU limits, exact checkpoint, native score
receipt, and read order across a queue subscription failure.

### 2026-11-25 · Sealed direct clean-z comparison

GPU 26359 scored the 42,915 native rows in 113.2 lease-s, with
4.80 GiB process VRAM, 2.93 GiB peak anonymous and .201
lease-average process GPU activity. CPU 26434 opened labels
after the signed native tape and preserved all 738 held queries.

| Pool | Top-25 fitted | Top-25 fitted + MSG | MRR@25 fitted | MRR@25 fitted + MSG | Paired delta [family 95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| z_np | 3/204 | 22/204 | .01471 | .09261 | +.07790 [+.03532, +.14009] |
| z_other | 1/534 | 3/534 | .00187 | .00562 | +.003745 [0, +.009260] |

All 21 newly supported exact keys ranked in the Top-25 and
neither panel lost a previously supported truth. This passes
the preregistered direct result. Fitted menus and precursor
menus had identical exact reach and MRR before adding MSG.
The MSG slate's z_np kinetic-only MRR was .09139, so the
direct gain comes primarily from candidate coverage. The
comparative head adds .00121 MRR on this frozen MSG slate.

Pre-writer ABSENT AUC was .6233 in z_np and .8836 in z_other,
with just three present truths in z_other. The top-20% router
selected 36 absent of 40 z_np queries versus 182 absent of 204
overall. The induced enrichment is small in z_np at that budget.
Any writer-router interpretation still requires sealed writer
capture and rank results.
[Native score receipt](../../data/tmp/c3_neural_portfolio_20261125/native/native.json)
· [Paired held read](../../data/tmp/c3_neural_portfolio_20261125/native-read/read.json).

### 2026-11-25 · Writer geometry sealed and right-sized score lease

CPU 26522 sealed 169,231 graph-scan pairs, with 97,166 new
and 72,065 inherited. It retained all 42,915 directly scored
rows and stages 75,310 changed comparative rows. The count
plan has 67 fixed buffers, 99.35 million fragment–peak
locations and a two-unit K128 score cap. It used 61.2 CPU-s
at 4.12 GiB peak anonymous.

The same checkpoint and two-unit base score peaked at 4.80
GiB. The new count buffer is about 10 MB per batch instead of
8.74 MB, with the same 1.5M comparison-pair cap and similar
fixed graph extents. The additional native work grows batch
count and host tables. Forecast 5.4–6.4 GiB whole-process
VRAM and set queued 26528 to 8.0 GiB at the same host cap,
snapshot, comparator and priority. The original 17.5 GiB
declaration was based on a different wider-panel profile.
[Appended geometry](../../data/tmp/c3_neural_portfolio_20261125/writer-verify/geometry/geometry.json).

### 2026-11-25 · Final blind mixed-slate held read

GPU 26528 finished the changed slate in 77.5 lease-s, at
4.78 GiB whole-process VRAM, 2.97 GiB peak anonymous and
.382 lease-average process activity. CPU 26547 verified
all ordered scores and carried the full clean-z denominators.
Use 6.0 GiB GPU reservation for this same two-unit replay
from the measured peak and 25% margin.

| Pool | Direct MSG Top-25 / MRR | Precursor writer Top-25 / MRR | Fitted-K5 writer Top-25 / MRR | Fitted-K5 writer vs direct MRR delta [family 95% CI] |
| --- | ---: | ---: | ---: | ---: |
| z_np, 204 | 22 / .09261 | 26 / .08431 | 27 / .10135 | +.00874 [−.01996, +.03189] |
| z_other, 534 | 3 / .00562 | 30 / .04332 | 30 / .04423 | +.03861 [+.02405, +.05486] |

Fitted-K5 writer captured five new exact z_np and 27 new
z_other hits, with zero Top-25 drops on either panel. All
32 new nominations scored and reached the Top-25. Pooled
738-query MRR rose from .02966 to .06002. In z_np the
precursor writer's four extra hits coincided with lower
mean reciprocal rank than the unchanged direct slate.

Fitted-K5 vs precursor writer on the full panel gives
z_np +.01704 MRR [+.00521, +.03321] and z_other +.00090
[−.01608, +.01760]. On the equal-budget overlap, z_np
precursor / fitted Reach@25 is 25/185 vs 26/185 and z_other
is 30/515 in both. Their matched MRR is .08757 vs .10635
and .04492 vs .04586, respectively. K5 adds one net hit
and misses the registered three-hit gate.

Outside every direct lane, fitted formula assignment and
writer generation give z_np 151 formula-covered queries,
six exact draws and five nominations reaching Top-25.
For z_other the corresponding sequence is 454, 44 and 27.
Sixteen of the z_other Top-25 writer hits occur where the
precursor formula was wrong, offset by losses on other
queries versus precursor-only sampling. No additional exact
writer key is lost after nomination. At a 20% pre-writer
ABSENT budget, the router retains just two of the five
z_np gains and four of the 27 z_other gains. MRR gains under
that fixed router are .00507 and .00562.
[Final held receipt](../../data/tmp/c3_neural_portfolio_20261125/writer-verify/read/read.json).
