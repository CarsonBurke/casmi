---
date: 2026-11-28
line: specworld
arm: analog-delta-quarter
status: stopped
result: Epoch-one reserve .52243 and W1 .16129 vs Forward-v4 .45740 across 1,181 identical bags. The .36114 gap stopped fitting. The matched-width CPU probe found a roster advantage on a small W1 subset.
topics: analogs, library-matching, training-recipe, shortcut-leakage, eval-protocol, speed
code: scripts/specworld/profile_analog_delta.py, src/casmi/specworld/analog_delta_training.py
scratch: data/tmp/specreader_analog_20261128/quarter
---

## 2026-11-28 · Fold-0 quarter-data fit

Use all 60,941 fold-0 owners and the sealed catalogue, Writer V5
and graph-edit pool. Each pass uses the signed first physical
acquisition per owner and the registered wrong peak view when
available. Refresh the listwise negatives at every update from
the model's current scores. Select at NLL plateau using the
independent family- and copy-disjoint reserve. Read the identical
1,181 competitive W1 same-formula bags against Forward-v4.0
(.45740) and Physics v5 (.41229), then official NP500 SwapGuard.
Predict W1 below .45740 on the quarter-data dose given the
preflight's weak truth/rival directional separation. Predict
lower permuted rank correlation after conditioning on fixed
independent null spectra. Require the user's .090 permutation
MRR and .12 median rank correlation caps. No H2 access.

[Full-width catalogue debug](2026-11-28_specworld_analog-delta-fit.md)
used 4.010 ms with 48.25% GPU process activity on 128 × 41
staged rows. For the quarter fit keep the full 52-wide masked shelves
on the device and replay 256-owner fixed-shape tiles. This removes
recurring host ingress. Expect 4–11 ms for each of 239 updates
at warm steady state and target at least 70% warm GPU activity.
Read GPU busy, ms/update and fold epochs separately.

Stage the complete fold in bounded groups of 1,024 owners with
one resident condition index and one signed ledger validation.
The floor is the 2,836,988 exact candidate references, one
guarded donor search per distinct candidate and condition, one
projection per live candidate–donor pair, and 15.7 GB packed
geometry. A 256-owner catalogue stage used 75.62 scoped CPU-s
with 1.91 GiB anon. Forecast 12,000–23,000 CPU-s for the full
fold based on the measured geometry floor and single-load reuse,
with 2.4–4.2 GiB peak anon including the shared roster and cache
views. Declare 6 GiB, four granted CPUs and a 3h30m cap for the
observed mixture of serial and parallel preparation. Shards
publish atomically with the exact owner-count receipt.

Prepare the signed 134-owner independent reserve with its first
physical scan and its frozen same-formula Top3 catalogue candidates.
Restore its exact truth for NLL selection. Competitive bags alone
contribute to NLL. Expect 20–90 CPU-s and 1.5–2.5 GiB peak anon
for one signed roster join and one edit projection per live lane.
Use a 4 GiB cap, two CPU slots and 180 s wall.

Qualify the resident-device ingress on the existing two physical
catalogue tiles. Replay 8,192 captured calls at zero learning rate
with no scores or checkpoint. Predict 15–35 warm device seconds.
Use 4 GiB scope host, 5 GiB mlq host, 3 GiB device, two CPUs and
150 s admitted wall including capture. This diagnoses whether host
ingress explains the shortfall in device activity.

The real fit loads the signed 15.7 GB fold geometry once. The
analytic GPU floor is one full-slate score, mined exact-key
loss and backward pass per owner per epoch, plus one reserve
forward read. Use two consecutive reserve epochs without .003
NLL improvement after at least three complete fold passes.
Allow 40 epochs as a resource guard, with 40–115 GPU-s at its
bound and 30–120 s for tile I/O, compile and capture. Plan 21 GiB
device, 5 GiB scope host, 6 GiB mlq host, four CPUs and 360 s
admitted wall. Release only a reserve-selected plateau endpoint.

CPU reserve job 29376 hit its cap in cold generic candidate
fragment materialization. The queued full geometry 29374 was
cancelled before admission. Keep the graph delta and measured
donor fragment index. Produce new peak hypotheses from the exact
adduct mass and the complements of locally shifted fragments,
which removes cold candidate fragment enumeration in every lane.
Each candidate now needs only its shared drawn graph. This is
the first fit recipe, with no earlier trained quarter endpoint.

The pinned two-tile resident qualifier used 3.091 ms/update and
63.61% process activity across 85 warm samples. To meet the gate,
use the real 256-owner, width-52 shape with device-resident tiles
as planned. The qualifier obtained zero fit epochs.

Retry the reserve with its prior CPU allocation and wall cap.
Use the same upper resource declarations for full staging until
the lower cost appears in its scoped work log.

Stage only the registered competitive W1 same-formula drawings and
both official NP500 raw right/permuted archives. Preserve every
archived physical acquisition per drawing. The W1, NP500 right
and NP500 perm floors are 327,674, 171,915 and 167,285
drawing-acquisition comparisons. Reuse one native library context
per panel and project in bounded groups. Use the shared exact-key
expected-tie comparator and the common-drawing Spearman on the
official raw right/permuted archives, the law used by Arm A's
comparator. Report the number of defined correlations. Keys, donor
conditions and local mass hypotheses never use held scores. For
NP500 the same family veto covers both sides of the reassignment.
The lead's quarter scope leaves the H1 MRR read for the all-fold fit.

Forecast 1,600–4,500 CPU-s for W1 and 850–2,450 CPU-s per NP500
preparation at one search and projection per actual drawing/view
rather than a full catalogue sweep. Declare 5 GiB and four
CPU slots per panel, with 90 minutes W1 and 65 minutes NP500
admitted caps for the observed serial fraction and cache variation.
Expect 1.6–3.6 GiB peak anon. The GPU replay streams the exact
sealed tiles and reduces matched drawing scores after inference.
Forecast 9–40 GPU-s plus 25–155 s for I/O and compile. Use
5 GiB scope host, 6 GiB mlq host, four CPUs and 5 GiB device,
with a 260 s cap. Replay requires the selected quarter endpoint
and all three held geometry receipts.

The redesigned reserve job 29383 also reached its declared wall
cap before publishing. Use the first 12 same-formula reserve
rivals by the archived candidate rank, matching the fit loss's
up-to-12 negative dose. The independent 134-owner inventory stays
fixed, and the W1 and SwapGuard reads still use their full frozen
candidate slates. Log retrieval and graph-cache phases separately
to distinguish active work from lock or I/O stalls. With at most
1,742 reserve drawings, expect 18–65 CPU-s, 1.5–2.5 GiB anon and
no GPU. Keep the two-slot, 4 GiB and 180 s admission.

The redesigned full-fold pack is job 29385. It preserves completed
1,024-owner prefixes under a bound input and projection receipt,
so a restart cannot repeat or silently substitute committed tiles.
The first reserve retry showed 68,555 memory-high events with
1.5 GiB anon and no published output. Use random mmap access hints
for touched graph and peak pages to avoid speculative read-ahead.
The 12-rival reserve is job 29396. Held geometry jobs are 29387
(W1), 29388 (NP500 right), and 29389 (NP500 permutation).

Batch candidate-side donor retrieval within each exact acquisition
condition, sharing requests with the same drawing, exact-owner
veto and family/copy component. The pack still emits the original
owner and candidate order. This removes one parallel dispatch
per owner without changing any neighbour or control ordering.
Fit job 29397 depends on the corrected fold and reserve packs.
Held replay 29398 also requires all three signed held geometry jobs.

The held identity check bound 132,312 W1 drawings in the registered
1,181 bags and 24,787 drawings in each 500-bag NP500 lane. Their
physical acquisition counts match the registered preparation
floors. It read no analog scores.

### 2026-11-28 — Fit residency and iteration time

The signed fold has 239 tiles and occupies 14.66 GiB in the dense
training layout. A compact copy retains every live donor lane in
its original dtype. The compiled step predicts measured donor lanes
in compact form and restores the fixed slate shape for attention and
evidence reduction. One real tile preserved all 11,486 live lanes and owner fields
bit for bit. At the signed maximum of 13,992 live lanes per tile,
the compact stack occupies 3.91 GiB. Cap the GPU share at 3 GiB and
pin the remainder once before the fit. The queued job 29397 declares
6.5 GiB device, 5 GiB host and two CPU slots. Its device forecast
includes the tiles, CUDA context and fixed-shape training workspace.
The actual peak awaits the fit. Job 29398 still depends on it.

| Completed stage | Scoped wall time |
| --- | ---: |
| Fold-0 fit geometry, 29385 | 2 h 28 min 10 s |
| Reserve geometry, 29396 | 22 s |
| W1 geometry, 29387 | 15 min 12 s |
| NP500 right geometry, 29388 | 2 min 43 s |
| NP500 permuted geometry, 29389 | 3 min |
| Earlier GPU qualifier, 29377 | 29 s |

Fold geometry exceeded the 30-minute launch-to-read budget by itself.
This attempt reuses that signed preparation. Any future full rebuild
needs a cheaper retrieval and projection path before the entire read
can meet the budget.

### 2026-11-28 — Epoch-one distribution gate

The original job 29397 loaded the compact tiles in 13.22 s, compiled
and captured in 31.07 s, and reported 3.70 GiB peak Torch reserve at
capture. Its first epoch took 1.01 s (4.23 ms per step). It was stopped
after the lead requested an epoch-one comparison, since the old job
retained no checkpoint for that epoch. Its dependent read was skipped.

Reuse the sealed geometry to compare the epoch-one EMA on the independent
reserve and all 1,181 W1 bags before any second epoch. Predict a positive
gap; the reserve has at most 12 negatives per bag and uses archive-ordered
catalogue rivals. A gap above .10 stops the fit and publishes the epoch-one
checkpoint for CPU diagnosis. The crossed comparison must control for
pool width because rank alone depends on the number of rivals. W1 is a
stop gate here. Reserve NLL still selects an eventual plateau checkpoint.

Reuse the measured 13 s load, 31 s warm capture and about 1 s per epoch.
The gate adds one inference on each sealed W1 drawing-acquisition and
streaming reads of 1.8 GiB of geometry. Forecast 5–50 s for the gate and
under 180 s for the admitted fit, with 6 GiB VRAM, 5 GiB host and two CPUs.
Nothing is rebuilt for this gate.

The CPU 2×2 is conditional on an epoch-one stop. Cross reserve and W1
queries with two equal-width, exact-key pools restricted to shared
formulas. Use six catalogue, three Writer and three graph-edit rivals
from the signed fold-0 tapes for the training-style pool and archived
W1 rivals for the release-style pool. Both cells for one query share its
first acquisition, truth drawing and null controls. Score the union of
both pools once per query, then rank each pool separately. Report raw and formula-balanced
MRR and measured donor coverage for truths and rivals. The pooled rivals
test source and formula-pool effects on common support. The diagnostic
approximates the fit's per-owner proposals at 12 rivals per query.

At most 34,190 drawing/acquisition comparisons are needed for the four
cells. Common formula and quota support reduce that count. Forecast 60–270
CPU-s at up to 3.5 GiB peak anon. Declare 5 GiB, four CPUs, zero VRAM and
a 300 s wall cap. Job 29448 runs the gate. Job 29449 runs the held replay
after a successful gated fit. Job 29458 activates the CPU diagnostic
when the fit writes a distribution-stop receipt.

### 2026-11-28 — Old-roster read and stop

Job 29448 stopped after one fold-0 epoch. The epoch-one EMA scored
.52243 MRR@25 on 125 competitive reserve bags and .16129 on the
1,181 W1-disjoint same-formula bags. Forward-v4 scored .45740 on the
same W1 rows. The gap was .36114, above the registered .10 stop.
This diagnostic did not select a plateau endpoint, so the dependent
SwapGuard replay was skipped.

Tile loading took 12.76 s, compile and capture 5.90 s, epoch one
.77 s (3.24 ms per step), and W1 scoring and checkpoint publication
9.40 s. The complete fit stage took 28.84 s. Torch reserved 3.60 GiB
at capture and peak host anon was 2.35 GiB. Process GPU activity
was 12.67% over three warm samples, below the 70% gate. CUDA event
spans covered 99.99% of the step window, a separate measurement.

CPU job 29458 ran for 12.72 s and used 12.37 CPU-s with 1.40 GiB peak
anon. Matching took 2.01 s, packing reserve and W1 took 5.67 s and
5.00 s, and scoring each took .02 s and .01 s. This control covers
11 common formulas, 11 reserve queries and 13 W1 queries, with 12
rivals per query. Formula-balanced MRR was .578 roster and .634
release on reserve queries, and .688 roster and .505 release on W1
queries. The W1 pool change was −.183 on this subset. Usable donor
coverage rose from .526 to .718 among the W1 rivals. The two reserve
cells show a smaller effect in the other direction. The matched-width
comparison has limited formula support and cannot reconstruct the
full-slate .361 gap.

Receipts are `data/tmp/specreader_analog_20261128/quarter/gated-fit/epoch-one.json`,
`gated-fit/stopped.json` in the same quarter directory, and
`data/tmp/specreader_analog_20261128/quarter/epoch-one-shift.json`.
