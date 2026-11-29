---
date: 2026-11-29
line: retrieval-tail
arm: incumbent-locations
status: completed
result: 'Exact v7-fix timsTOF present C1/C2: 5/672 beyond top 25 (0.74% [0.15%, 1.48%]); 1 on the shelf, 4 in the wide pool, 0 outside. Strict NP C2 1/113. H1 Orbitrap 36/154 (23.38% [16.56%, 30.67%]). The 8% timsTOF gate fails.'
topics: retrieval-recall, shortlist, catalogue-prior, dev-panels, board-probes
scratch: data/tmp/retrieval_tail_20261129/
---

## 2026-11-29: incumbent-locations (retrieval-tail)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prospective read

The [zero-stratum probe](2026-11-23_gen_zero-stratum-b-c-d.md) weakly identifies a deep tail. The [unmasked membership audit](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md) shows why the W1 simulated-C3 mask has to be carried as a separate intervention. The [ceiling audit](2026-11-28_lead_ceiling-audit.md) puts existing v6 R@128 at .8868 given W1 catalogue presence, but uses a different route and cutoff. I expect more loss from positions 2–25 than from complete pool misses on clean C2, and more misses on H1 and masked C3.

Point predictions in percent of catalogue-present owners, in order of issued rank 1, issued ranks 2–25, deepest surviving shelf positions through 500 (including publication omissions), reached before the shelf, and no recorded reach:

| Cell | Rank 1 | Ranks 2–25 | Shelf tail | Reached, off shelf | Outside recorded pools |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 timsTOF C1 | 88 | 8 | 2 | 1 | 1 |
| W1 timsTOF C2 | 59 | 27 | 9 | 3 | 2 |
| W1 timsTOF masked-present C3 | 40 | 25 | 13 | 12 | 10 |
| H1 catalogue-present | 43 | 27 | 15 | 9 | 6 |
| Strict bench NP C2 | 71 | 19 | 7 | 2 | 1 |

Forecast loss of .02–.06 board RR from C2 shelf-tail and deeper at .45 class weight, conditional on C2 being present and sampled like this panel, with P(.08 gate reached on eligible timsTOF C1/C2) = .75. W1 masked C3 does not enter the gate. Use literal final issuance for RR, report provenance and depth separately, and weight within each supported class before using .16/.45/.39. A missing class or an intervention contributes a scope gap. Use family resampling where the frozen roster provides family identifiers. H1 is a distinct chemistry stress cell.

CPU read only. The minimum is one projected candidate-key/order pass per immutable tape, one final-list pass, and joins against already cached exact membership. Forecast 35–120 CPU-s and .5–1.2 GiB anon, including canonical metric-key lookups where the tape lacks keys. Use two CPUs and a 3 GiB job cap. No truth insertion, fit, H2 access or GPU in this read.

### Scorer parity and weighting check

Before the scorer pass, predict fewer than two changed issued hits among
W1 timsTOF C1/C2 and no change to the 8% gate. The
[earlier scorer audit](2026-11-23_gen_zero-stratum-b-c-d.md) found
three lost W1 hits, all outside the NP cell. Check the scorer's
stereo-retaining key at literal publication positions, after the
composition and ring prefilter. Count any disagreements separately
from candidate membership. Show both the class-only weighting and
the frozen probe weights within the supported W1 classes. Use a
shared family bootstrap across classes. Forecast 10–45 CPU-s, with
a floor of one top-25 scan and one scorer-key calculation per
compatible distinct drawing, under .6 GiB anonymous.

### Held-fold ancestry check

The v2 composition record documents that the released five-booster
ensemble was trained on W1. Check the separately archived held-fold
Stage-2 control over the same 500-row input shelves, and any finished
writer replay with a signed parent. Predict 5–12% top-25 misses
on held-fold timsTOF C1/C2 at Stage 2, above the same-stage served
mean. The Stage-2 comparison diagnoses rank inflation only. Use
the same guarded candidate lists and no new fits. Forecast 3–20
CPU-s, one projected read of the seven collapsed label/score tapes,
and <.6 GiB anon.

### Exact v7-fix location census

The seven W1 comparator v2 lanes bind 2,750 owners to the same
v7-fix release SHA and publish literal top-25 lists. Restrict to
the 1,250 bags whose served scans are all timsTOF, then join the
frozen unmasked metric-key membership certificate. This leaves 1,213
owners. Every retained owner has a packed PubChem witness. The
other 37 have no admitted catalogue witness. For NP and e180 the
v2 harness uses measured precursor masses. W1 original C3 is a
catalogue-mask intervention even when the truth is certified present.
Strict bench NP C2 is the signed 113-owner membership subset replayed
on these v7-fix lanes. Its historical .510 release scores are a
different endpoint.

The 154 H1 controls come from the signed native v7-fix slot-fill
baseline and reproduce its archived .48523 MRR. These are all C2
and use 1,997 Orbitrap scans. The unmasked isomer store gives every
H1 truth an exact metric-key witness.

Read the post-slot-fill answer scores for the actual retained shelf
and use the full ranked pool and recorded Writer draws for reach.
Composition, ring count and skeleton gate the deep metric-key join.
Native Stage-2 membership also checks for truth drawings removed
during metric collapse. None changed the shelf classification. No
unissued shelf truth was in positions 1–25 or beyond 500. Literal
position equals the distinct-metric-key position for every issued
hit. W1 has one shelf C2 truth at position 49 and four e180 C2
truths that survive only in the wider ranked pool. Of 12 masked C3
off-shelf truths, 11 appear in recorded Writer draws and one in the
wide ranking. H1 shelf truths are at positions 26–366. All nine
H1 off-shelf hits have a wide-ranked witness.

Each cell is **owner count / board-weighted RR lost**, where loss
is the class weight times mean (1 minus issued RR), with non-bin
owners contributing zero. This prices perfect rank-one recovery
under each cell's sampling distribution. The strict NP and H1 rows
are alternate C2 scenarios. The masked-C3 row prices the W1 masking
intervention at .39 for scale.

| Cell | N | Issued 1 | Issued 2–25 | Shelf 26–500 | Reached off shelf | Outside recorded pools |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 present C1 | 40 | 39 / .00000 | 1 / .00200 | 0 / .00000 | 0 / .00000 | 0 / .00000 |
| W1 present C2 | 632 | 591 / .00000 | 36 / .01512 | 1 / .00071 | 4 / .00285 | 0 / .00000 |
| W1 masked-present C3 | 541 | 301 / .00000 | 176 / .08205 | 7 / .00505 | 12 / .00865 | 45 / .03244 |
| Strict bench NP C2, W1 subset | 113 | 107 / .00000 | 5 / .00996 | 1 / .00398 | 0 / .00000 | 0 / .00000 |
| H1 C2, Orbitrap | 154 | 60 / .00000 | 58 / .12645 | 27 / .07890 | 9 / .02630 | 0 / .00000 |

The eligible W1 top-25 miss count is **5/672 (.74%)**. C2 alone
is .79% [.16%, 1.57%] on 589 families. The strict NP C2 subset is
.88% [0%, 2.78%] on 101 families. Masked C3 is 64/541 (11.83%
[9.24%, 14.68%]) with 44 of the 45 recorded complete misses from
e180. H1 is **36/154 (23.38% [16.56%, 30.67%])** on 143 families.
Even pooling the deliberately masked W1 cell into the W1 count would
yield 69/1,213 (5.69%). H1's conditional class-weighted tail
ceiling is .10519. W1 C1/C2 can recover at most .00356 board RR
from below rank 25 under the class-only scenario, versus .01712
from improving the keys already issued at ranks 2–25. Ten new
false C2 rank-one promotions that push a correct rank one to rank
two would cancel perfect recovery of all five eligible misses.

The W1 forecasts put too much probability on the deep tail.
The released five-booster ensemble was trained on these 2,750
W1 queries. Its exact ranks measure the shipping ordering on a
development panel with that ancestry. Also, these timsTOF cells
have no public-source owners, C1 has only NP, and 519 of the 632
C2 owners are e180. The strict NP cell, where coverage is already
high, cannot certify how frequently obscure natural products
reach the shelf on the board. H1 reveals a real shelf and selection
problem on harder chemistry with a different instrument.

CPU 30161 used 127.56 scoped CPU-s at .68 GiB anon, 95 s elapsed
and 2.86 GiB including charged cache. CPU cost slightly exceeded
the forecast. It includes digest verification of the wide tapes
and exact key checks after the inexpensive prefilter.

[W1 v2 archives](../../data/tmp/kaggle_v8_composition_20261128/w1-comparator-v2/) ·
[Unmasked membership protocol](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md) ·
[H1 exact baseline](2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md) ·
[Location builder](../../data/tmp/retrieval_tail_20261129/locations.py) ·
[Owner rows](../../data/tmp/retrieval_tail_20261129/owners.parquet) ·
[Location receipt](../../data/tmp/retrieval_tail_20261129/locations.json)

### Held-fold sensitivity

On identical native Stage-2 shelves, the exact served mean has
5/672 keys below rank 25 and the existing held-fold booster has
10/672. Four are physically outside the shelf for both, all
e180. Held-fold misses are 8/519 e180 and 2/113 NP C2. On the one
completed final writer replay at the read's input cutoff, lane 0
has one miss in both arms on 96 eligible owners, with MRR .96181
served and .94618 held. The forecast of 5–12% prewriter misses
was too high. The rest of the final held-fold issuance remains
unmeasured here. CPU job 30165 used 1.45 scoped CPU-s and .17 GiB
anon. No model fitting or reranking job was run for this census.
[Held builder](../../data/tmp/retrieval_tail_20261129/held.py) ·
[Held read](../../data/tmp/retrieval_tail_20261129/held.json)

### Competition scorer and decision

RDKit 2026.03.3's stereo-retaining competition key agrees with
the project metric-key rank on all 1,367 retained issued lists
against their panel truth drawings. The initial composition-only
scorer pass exceeded its 80 s cap. Using the shared skeleton and
metric-key stores, then enumerating only stereo-sensitive drawings
with a compatible skeleton, completed in 4.97 scoped CPU-s and
.30 GiB anon in job 30167. The intermediate retry produced no
result because a NumPy integer reached the JSON encoder.

Across 622 families, the eligible W1 miss share is **.74%
[.15%, 1.48%]**. At .16/.45 class weights, the tail oracle is
**+.00356 [.00072, .00708]**, and the same calculation with the
frozen probe weights inside each class is **+.00318 [.00012, .00937]**.
The issued-rank 2–25 oracle is **+.01712 [.01135, .02373]** or
**+.01398 [.00739, .02180]** with probe weights. The H1 scenario
at .45 reaches **+.10519 [.07452, .13800]** for perfect tail
recovery. These intervals resample measured families and leave
uncertainty about hidden chemistry and class-source mix unresolved.

The **8% timsTOF gate stays closed**. Both the wider-pool audit
and the held-fold check support closing this pass without Phase 2
GPU jobs. The H1 signal is largely shelf ordering (27/36 misses),
with nine opportunities to nominate a key from the wider pool.
The gate can be reassessed on a copy-closed, label-unseen,
catalogue-present timsTOF panel enriched for obscure natural
products, with the same exact issued endpoint. H2 stayed sealed.

Phase 2 cost context if that gate opens. The v6 archive encoded
the truth formula. A measured-formula test needs fresh encoding
with the frozen V6 EMA and a single global budget shared with
legacy nominees. The nearby V7 encode lease was 8.4 s at
1.43 GiB anon and 1.05 GiB VRAM for 1,713 queries. This is an
encoder reference. It excludes shortlist rescoring and issuance.
Choosing one formula per W1 timsTOF bag by archived native
Stage-2 score (ties by candidate ID) exposes 5.94M physical
drawings and 16.34M drawing–scan terms before the C3 eligibility
mask. At three formulas the count is 24.09M terms. The strict NP
C2 cell has 697,161 terms with one formula. Copy-closed stock
Forward-v4.0 at 30 microseconds per warmed device term implies
about 496 model-only GPU-s for the one-formula timsTOF scope.
Measured count and scoring rates give 1,850–6,650 lease-s
including feeder work but before candidate reissue, at up to
3.53 GiB measured anon and 3.87 GiB device reservation on the
reference jobs. Exact shelf rescoring and final issuance still
need separate pricing. The comparative E2E reader has a
512-drawing intact-slate limit. Chunking a wider formula changes
its comparator. A future test can use Forward for the full
formula and E2E on a budget-matched retained slate. The gate
would compare literal issued RR, displaced correct keys and
false promotions on unchanged physical acquisitions.

[Scorer and weighted intervals](../../data/tmp/retrieval_tail_20261129/audit.json) ·
[Scorer builder](../../data/tmp/retrieval_tail_20261129/audit.py) ·
[V6 formula caveat](2026-11-28_kaggle_active-v7-board-autopsy.md) ·
[Forward cost reference](2026-11-28_ranker-union_matched-formula-stack.md) ·
[E2E runtime reference](2026-11-28_kaggle_wide-slate-runtime.md)
