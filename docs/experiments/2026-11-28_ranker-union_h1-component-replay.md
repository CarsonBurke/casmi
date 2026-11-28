---
date: 2026-11-28
line: ranker-union
arm: h1-component-replay
status: stopped
result: "On 9,107 exact shared H1 drawings Physics .56841 vs archived legacy Stage-2 .56738, +.00103 [−.04170,+.04278]; Forward timed out at 450 s on both backends and E2E waits on K512 device qualification."
topics: neural-ranker, retrieval-recall, forward-model, eval-protocol
scratch: data/tmp/ranker_union_20261128/h1-component-replay/
---

## 2026-11-28 · Before the read

The signed first-legacy-formula V7 K512 slate contains 38,814 offers on
154 H1 bags. The existing Physics-v5 result is .57580 MRR@25 vs .18863
for the V7 source order, with 128 truths proposed by both. The identical
Physics checkpoint on 2,059 keys shared with the archived K128 scores
has median within-query rank correlation 1.0. The archived release can
answer a different parent question; this replay holds every offer fixed.

Issue Forward-v4.0 and the E2E v10.2 joint reader on the exact drawn
isomer rows and held acquisitions. Use the served Stage2-v5.3 bundle
only where its inputs can be reconstructed under the release law.
Read archived legacy ranks on supported keys and expose the support
rather than fill invented scores for newly nominated keys. Bind all
candidate and scan identities, then join H1 labels. Include one fixed
blend that adds within-query Physics-v5 and E2E z-scores at equal
weights, with constant-score queries contributing zero from that arm.

Predict E2E MRR@25 between .48 and .58 and the fixed blend at least .02
above the better single reader if their conditional leaf errors differ.
Keep the complete 154-query denominator and report paired Murcko-family
intervals. This is a held component read. The full union-ranker V4
fit, chemistry-weighted gate and H2 sit outside this replay.
See [wide-slate serving qualification](2026-11-28_kaggle_active-v7-board-autopsy.md)
and [the fixed-slate Physics read](2026-11-28_ranker-union_producer-crossfit.md).

### Legacy support admission

Read the frozen Omni-total Stage-1 tape only on keys it shares with
the 38,814 V7 offers. Report the complete legacy shortlist separately
and compare issued legacy ranks with Physics on the intersection.
Unscored V7-only keys remain unscored by legacy. Predict fewer than
one-quarter of the V7 slate rows overlap, since the previous Physics
scoring archive overlaps on 2,059 keys (5.3%) and uses a different
readable K128 order. Budget 1–8 CPU-s, up to .8 GiB anon, two CPUs,
1.5 GiB cap and no GPU.

### Legacy support result

The frozen legacy Stage-1 tape covers 2,285 of the 38,814 V7 offers
on 150 queries, with 107 truths on the intersection. On those same
candidates, with misses retained in the 154-query denominator, Physics
scores .55986 and legacy order .53326 (+.02661 [−.00788,+.06104]).
The complete legacy Stage-1 list is .16450 with 126 truths. That
comparison changes nominations and is not an estimate of the gain
of a fully scored release. CPU 28717 took 6 lease seconds and .57 GB
peak anon. [Legacy support receipt](../../data/tmp/ranker_union_20261128/h1-component-replay/legacy-support.json).

### Prebuilt comparator preparation admission

All 36,091 exact drawings already have CountFP records. Attach the
sealed scans, count rows and native graph cache to the release
prebuilt seam. The Omni reader uses the same native isotope law,
ordered adduct vocabulary and hit cap. Preserve the original
576,125 pair count file bytes. Prepare the needed 1.063 GB packed
graph view in its exact dense row order using existing cache records.
Predict 18–80 CPU-s (floor one cache gather and one sequential
write), 10–75 s wall and 1.2–2.2 GiB anon. Declare 3 GiB host,
two CPUs and 100 s. The archived E2E tape overlaps on 2,195 exact
query/key/drawing rows, but its scores are slate-comparative. No
archived E2E scores are reused. The archived Stage-2 scores cover
9,107 exact drawing and key witnesses. A full new Stage-2 score
requires the release's candidate-specific legacy Stage-1, tree and
writer evidence, and must be independently qualified.

The ensuing scorer budgets will be recorded from the event tape
and physical shapes before admission. Their preparation qualifies
the fixed slate and leaves GPU slots to the existing teacher jobs.

### Prepared pack and donor projection admission

CPU 28718 sealed the exact 154 bags, 38,814 offers and 36,091
cached drawings in 43 lease seconds, using 13.08 scoped CPU-s
and .73 GiB anon. The transient graph pack has 1,065,141,423
bytes. The 576,125-pair NPZ is reused byte-for-byte. All twelve
packed physical scan arrays reproduce the release H1 bytes.
The archived 9,107 Stage-2 scores are retained only as a
coverage witness.
[Prepared pack](../../data/tmp/ranker_union_20261128/h1-component-replay/pack/manifest.json).

The frozen E2E donor tape has 2,831 donors across 144 H1
queries, with up to 25 donor positions and 4 detailed peak
positions. The candidate projection addresses 722,583 actual
candidate/donor pairs and 970,350 padded positions. All 38,462
Morgan fingerprints are cached. Keep invariant donor and peak
arrays by reference and write about 68.6 MB of signed
candidate-relative features and key/flag rows. Predict 8–30
CPU-s (floor cached intersections and formula deltas once),
10–45 s wall and .8–1.35 GiB anon. Declare 2 GiB host, two
CPUs, 65 s and no GPU.

The H1 E2E census has 154 intact tiles in 16 geometry buckets,
495.84M padded fragment/acquisition items against 409.95M
useful. The largest whole-query tile has 11.46M pairs and
10.49M edge capacity. The release owner's W1 run failed at
13 GiB on a smaller maximum tile. Do not admit the intact H1
reader under the original 13 GiB estimate. Requalify the
tiled reader and its maximum fixed-shape memory before launch.

### Forward-v4.0 replay admission

Use the stock Forward-v4.0 endpoint and resident eager FP16
reader on all 576,125 candidate/acquisition pairs. The exact
4-scan unit plan yields 157,170 units, 2,252 native initial
tiles, 250,048 pair slots per tile and 128 MiB graph pages.
The comparable 372-tile probes used 17.65–30.08 model-stream
seconds, implying about 107–182 useful GPU-s for the issued
H1 geometry. Predict 145–400 scoped wall seconds including
shared load variance, use 3 GiB host, 3.5 GiB VRAM, two CPUs
and a 450 s cap. Queue at priority 2 after the pinned Physics
complement frees its lease. Compare raw likelihood on the
same exact offers after verifying candidate and scope
receipts. The result cannot substitute for the physical T4
release benchmark.

The RAG projection sealed 38,814 rows in CPU job 28734, with a
10 s lease, 1.36 scoped CPU-s and .65 GiB anon. An initial attempt
stopped before publication on a non-contiguous key output. The
corrected output preserves all 2,831 archived donor slots. On
2,346 common query/drawing/formula cells, all projected
candidate-relative pair values and exact/substructure flags
match the archived values bit for bit. Forward job 28735 depends
on the signed Physics complement completing.
[Donor projection](../../data/tmp/ranker_union_20261128/h1-component-replay/library/manifest.json).

### Archived Stage-2 overlap admission

Read the 9,107 archived legacy Stage-2 scores on exact
query/key/drawing matches. Score the identical partial slate
with Physics. Retain the full 154-query denominator and the
overlap's recall. Predict the point gap is within .03 in
either direction. Because the legacy model calculated these
values in its original parent context, label this read as
archived support. Stage2-v5.3 still needs native feature
issuance on every new candidate. Budget 1–6 CPU-s, two CPUs,
1.5 GiB cap and no GPU.

CPU 28743 measured .56841 for Physics-v5 and .56738 for the
archived legacy Stage-2 scores on the 9,107 shared drawings.
The matched difference is +.00103 [−.04170,+.04278], with
117/154 truths in the shared support. The read used 6 lease
seconds and .57 GB peak anon.
[Exact drawing overlap](../../data/tmp/ranker_union_20261128/h1-component-replay/legacy-stage2-overlap.json).

Predict Forward-v4.0 MRR@25 .55–.62 on the complete H1 V7 slate.
The prior K128 H1 difference favored Forward-v4.0, while the
current candidate distributions differ enough that a clear
ranker ordering may move. Compare architectures on this exact
replay and retain a separate partial archive comparison.

### E2E capacity check

The release owner's 24-query tiled K128 parity run (28714)
preserved the top four on those archived slate queries.
Its 9.28 GiB reserved device
peak applies only to that measured K128 case. The subsequent
wide W1 lifetime run (28723) exhausted the 13 GiB PyTorch
allocator on a 1,024 MiB readout gather. It used 13.5 GiB
device memory before stopping. The H1 fixed comparison has
a larger maximum tile. Its signed shapes and donors are
ready, with the full E2E replay awaiting the release
qualification.

### Forward backend correction

Inspection of job 28735's environment found that it had not
enabled `CASMI_FORWARD_RAGGED_FP16`, although the registered
resident timing reference used it. The comparator now explicitly
enables the release's ragged FP16 backend. If the initial dense
read misses its cap, retry once on that measured backend with
the same signed physical roster, 3 GiB host, 3.5 GiB VRAM,
two CPUs, and 450 s. The initial attempt cannot establish the
qualified backend's runtime.

Dense job 28735 reached the registered 450 s cap and emitted
no score tape. Corrected ragged FP16 job 28755 was submitted
at the same priority and caps. No change was made to the
stock checkpoint, candidate set or acquisitions.

The correctly configured ragged FP16 attempt 28755 also
reached the 450 s cap without a score tape. The comparable
K128 timing did not bound the full H1 K512 replay under the
observed shared load. Neither full Forward run logged
per-tile progress, so no defensible completion-time forecast
or partial score read can be recovered. The endpoint and
physical pack remain bound for a future instrumented replay.
