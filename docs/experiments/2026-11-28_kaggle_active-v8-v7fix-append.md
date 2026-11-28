---
date: 2026-11-28
line: kaggle
arm: active-v8-v7fix-append
status: completed
result: 'Frozen v7-fix Stage-2 plus clean K16 fails H1 noninferiority at −.00686 [−.02771,+.01159] on 154 queries. Native pre-C2 answer parity exact. No release.'
topics: kaggle-serving, writer, neural-ranker, eval-protocol
parent: 2026-11-28_kaggle_active-v8-clean-writer.md
scratch: data/tmp/kaggle_v8_20261128/v7fix-append
---

## 2026-11-28: active-v8-v7fix-append (kaggle)

The 123-feature refit failed held transfer on H1 (−.05831
[−.08380,−.03487]) and NP500 (−.02235 [−.03714,−.00709])
and failed both SwapGuard thresholds. Compare clean blind K16
with the unchanged 184-feature v7-fix Stage 2. The actual .518
release uses the pinned S2o-nbL-mk-e-m1-r300 five-booster
ensemble after guided Stage 1, then runs the C2 slot-fill
policy. Qualification of Stage 2 and of issued C2 output are
separate checks on the same frozen release path.

Bind the original H1 control to the 76,619 native Stage-2
drawings and their exact raw feature dump. Verify the frozen
boosters reproduce the native scores. The parity calculation
needs five booster reads of 184 features on 76,619 rows.
Expect 5–30 CPU-s, including a 3 CPU-s prediction floor.
Use four CPUs, 3 GiB host and a 90 s cap.

The first append test uses the same 154 H1 owners, raw scans,
candidate spellings and withheld analogue search as the
archive. Deduplicate the clean K16 against each owner's
native Stage-2 shortlist. A key previously in the tail may
enter this shortlist through independent Writer generation.
Force-admit the offers without displacing a legacy
Stage-1 nominee.
Build only the existing frozen input features. Keep the clean
generation and canonical likelihood columns out of the
boosters. Score both policies on the full query denominator.
Hold if the family bootstrap lower bound falls below −.01.
Predict an effect near zero because the clean Writer did not
recover additional truths on the previously read H1 reference.
The richer 500-wide native Stage-2 parent has its own reach.
H2 remains sealed.

### 2026-11-28: Native H1 control reproduced

The archived H1 source and all five Stage-2 weights match the
.518 overlay by digest. Jobs 29188 and 29190 reproduced all
76,619 raw predictions exactly and verified the same result
with the prohibited `pc_sids` and held labels projected out.
The saved Stage-2 scores precede the common lift above the
legacy tail. Its observed MRR@25 was .5272 and it reached
145/154 keys. The archived C2 continuation timed out and
there is no exact final issued H1 control from that run.
[Projected control parity](../../data/tmp/kaggle_v8_20261128/v7fix-append/h1-frozen-projected-parity.json) ·
[H1 control record](2026-11-24_lead_h1-e2e-bet-a-falsifier.md)

The saved 25-neighbour analogue tape, original Forward v2
peak densities and raw Stage-2 feature frame are reusable.
The pinned Omni checkpoint disables both list readout and
the inverse head, so score its new drawings only. Forward
v2 likelihood is candidate-local, while its readout compares
peak support across the shortlist. Splice original and novel
densities and recompute readout for the extended lists. Verify
base readout parity and then rebuild all query-relative
booster inputs over the union.

The new chemistry identity and packed feature preparation
covers at most 2,464 novel rows. It reuses old graph and
metric identities wherever cached. The analytic minimum is
one read of the 76,619-row control, one read of its 73 MiB
peak tape, and one guarded offer projection. Expect 12–75
CPU-s and 2–4 GiB anonymous. Use four CPUs and a 6 GiB
host cap. The first GPU run reads each novel drawing
through the pinned inverse, Forward-v2 and Omni once and
applies the existing Forward readout to both slates. The
archived H1 Stage 2 cost 323 s on the original 76,619
drawings. Allow 65–450 s for the small append and retained
readout, including coarse startup and graphs. Expect 4–10
GiB Torch reserve and 4–9 GiB host anonymous. Use four
CPUs, 12 GiB host, 12 GiB device and a 600 s lease.

The W1 archive has a verified input matrix and scores for
2,749 of the 2,750 historical IDs. This is pre-C2 development
parity. The official NP500 acquisition assignments are sealed.
Their available historical candidate tapes use supplied
formulas, and live v7-fix nomination requires a fresh blind
legacy run on both assignments. Neither archive is a ready
exact final release pair.

### 2026-11-28: Readout parity and append identity correction

Job 29198 prepared 1,996 offers missing from the H1 native
shortlist, representing 25,517 new candidate-scan pairs.
Preparation used 18.73 CPU-s and 1.15 GiB scoped anonymous
memory. Job 29201 reached the GPU control readout and
stopped on the original tolerance. Forty-nine of 76,619
values differed beyond that tolerance, with largest residual
0.000229. Check the finite mask and control output order
alongside a 0.0005 absolute tolerance to account for CUDA
float32 atomic accumulation.

The full 2.69-million-row prewriter ranking is available.
Extend the deduplication check to candidate keys already
present in that pool. This prevents a tail candidate from
reentering with invented empty catalogue features. Read
only owner/formula families probed by K16 and use the
archive's exact structure identity cache. Bind the archived
native submission and compare the per-ID control output.

Compute the W1 proposal ceiling using the held fold scores
of the shipped v7-fix Stage-2 ensemble on its archival native
shortlist. The 853,685 original rows on the 1,713 disjoint
queries agree on every drawing coordinate with the matching
subset of the native parity tape. Give every newly reached
K16 truth rank one and preserve all existing ranks. This
bounds proposal-only insertion on that shortlist. It does
not simulate the modified reader or C2 publication.
Expect 7–30 CPU-s and 2 GiB peak anonymous for the signed
joins and paired bootstrap. Reserve 4 GiB and four CPUs.

Job 29209 found 302 additional truth keys on the 1,713
archived W1-disjoint queries. The rank-one insertion ceiling
is +.17630 [.15621,.19703] unweighted,
+.04571 [.03706,.05961] under chemistry weighting, and
+.15906 [.14255,.17587] under board class weights.
The historical native OOF controls are .59011, .71414
and .59629 in those same scopes. None of those gains has
been measured after ranking. The oracle preserves all
legacy ranks and omits new false candidates.
[W1 proposal ceiling](../../data/tmp/kaggle_v8_20261128/v7fix-append/w1-frozen-proposal-ceiling.json)

Corrected H1 preparation (29206) excluded 451 offers
already on the native shortlist and 155 already in the
legacy tail. It leaves 1,841 distinct new drawings and
23,373 physical candidate-scan pairs. Job 29208 times the
exact frozen readers after admission.

The held metric pass binds the original and reranked answer
tapes to the sealed physical roster, then reads exact
metric keys and the stored H1 family map. Give both arms
the same archived prewriter control convention. Its minimum
is one pass over 154 paired top-25 answers and the shared
key cache. Expect 3–25 CPU-s and under 1.5 GiB anonymous.
Use four CPUs, 3 GiB and a 70 s cap.

### 2026-11-28: Native v7-fix append misses H1 noninferiority

The final H1 shortlist retains 76,619 native drawings and
adds 1,841 clean Writer drawings without replacing an
original member. Encode each new drawing as one independent
generated route in the existing metadata fields. The native
booster reads 184 unchanged features. The control matches the
archived per-ID Stage-2 answer keys on all 154 queries.
The repeated GPU Forward readout differs by at most
0.000168 and changes zero original raw top-25 lists.

Job 29208 took 166.5 scoped wall seconds, with 6.61 GiB peak
anonymous and 9.54 GiB Torch reserve. Timings were 33.84 s
for novel Stage-1 evidence, 24.66 s for novel Forward
density, .47 s for the comparative union Forward readout,
90.09 s for novel Omni and 6.91 s for ranking and answer
issuance. The original readout repeat took 2.02 s. The
held metric join used 86.79 CPU-s and 1.06 GiB anonymous.

On the 154 H1 queries, pre-C2 MRR@25 fell from .52724 to
.52038, a delta of −.00686 [−.02771,+.01159] by paired
bootstrap over 143 families. Seven queries improved, 17
regressed and 130 were unchanged. The append reached zero
additional truths. The lower bound fails the −.01 release
threshold. Stop this arm before a new NP500 serving replay,
full W1 ranking, C2 publication or T4 release rehearsal.
The .518 control remains in place.
[H1 prepared plan](../../data/tmp/kaggle_v8_20261128/v7fix-append/h1-exact/plan.json) ·
[Exact frozen score receipt](../../data/tmp/kaggle_v8_20261128/v7fix-append/h1-exact/scores/manifest.json) ·
[Paired held read](../../data/tmp/kaggle_v8_20261128/v7fix-append/h1-exact/paired/manifest.json)
