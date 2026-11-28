---
date: 2026-11-28
line: ranker-union
arm: served-slate
status: stopped
result: "H1 archive legacy K128 + V7 K512 recall .95455 vs .81818 (+.13636 [.07895,.19634]); W1 masked archive .72154 vs .69060 (+.03094 [.02329,.03955]). Strict V4 ranker blocked before fit on family-safe producer tapes."
topics: retrieval-recall, neural-ranker, c3-absent-truth, shortcut-leakage, eval-protocol, kaggle-serving
code: scripts/specworld/substructure_nominate.py, scripts/specworld/union_family_routes.py, scripts/specworld/pack_union_ranker.py, scripts/specworld/train_union_ranker.py, scripts/specworld/read_union_ranker.py
scratch: data/tmp/ranker_union_20261128/
---

## 2026-11-28 · Before the reads

Predict legal W1 disjoint catalogue recall near .72 and H1 near .92 by K512, with a larger proposal gain on H1. These are registered expectations from the served-formula and C3-mask audits. V7's published W1 .88616 used truth-formula slices and does not estimate legal serving recall. Predict chemistry-weighted MRR@25 improves .010–.025 against active-v7 if the generator preserves incumbent coverage. Expect most gain from ranking candidates already proposed, then C3 generation, then catalogue additions. Predict the unregularized ranker fails the perm gate given V7's .10503/.21818 and Stage2-v5.3's .09761/.08670. Test matched shuffled-spectrum scoring and optimize wrong-spectrum logit dispersion and correlation using fit-only partners.

Use first legacy formula and served substructure-v7 source scores. Keep archived legacy candidates and add measured top-K V7 offers up to 512, mask C3 catalogue witnesses before admission and fusion, and retain independently generated offers. Deduplicate by metric key. Score each candidate with query-centered E2E v10.2, Physics v5/v6, Forward-v4.0, absent-peak evidence, Substructure-v7 raw likelihood and source rank, Judge-v2, and legacy Stage 2, with source-rank provenance. Treat missing evidence explicitly. Train set attention with exact-key listwise loss, V4 zero-exposure copy closure, and family/group-disjoint scores and fold predictions. H2 stays sealed.

Freeze the candidate budget on fit/reserve recall. Report the paired MRR@25 and recall/ranking contributions with family-level intervals on W1 disjoint, NP500, H1, and z_np, against exact active-v7 and v7-fix replays on the same signed queries. Apply kaggle-v8 chemistry weights and class weights .16/.45/.39 only where the signed support permits. Require SwapGuard perm ≤ .090 and rho ≤ .12. Measure 400 query T4 serving including input preparation, resident V4 ms/step, GPU busy and ≤720 s per full epoch at held-loss plateau.

Before admission, measure the actual signed tape width and score availability. The fit's minimum input movement is two candidate feature views per owner per epoch, plus the resident read of each feature view. With 240,400 owners and 512 candidates at 32 paired BF16 channels this is about 14.7 GiB per epoch before folds, excluding model activations and scoring the inputs. Use length buckets and shared capture. Size the actual feature precompute, fit and serving jobs in append-only entries from the joined rows and measured profile before queueing.

### Evidence

- [Substructure v7](2026-11-27_specworld_substructure-v7.md) and [Stage2-v5.3](2026-11-27_gemini_stage2-v5-refit.md) supply the held baselines and SwapGuard receipts.
- The lead's ceiling audit separates missing parent, proposed nonwinner and first on the signed W1 cohort. Kaggle-v8's served-formula and C3-mask audits qualify the catalogue ceiling.

## 2026-11-28 · Family routing admission

Combine the signed Engine A key/copy routes with the cached corpus-representative Murcko identities. Keep distinct acyclic owners separate unless their physical acquisitions link them. Assign the connected components by acquisition load. Predict 3–12 CPU-s (floor about 1 CPU-s for projected reads, hashes, edge union and writes), .25–.60 GiB anon (floor about .10 GiB), two CPUs, 1.5 GiB cap, and zero GPU work. The route should cover 240,400 exact keys and 1,601,698 scans without a split copy or nonempty scaffold family. Store under `data/tmp/ranker_union_20261128/family-routes/`.

## 2026-11-28 · Route result and feature admission

The final family/copy route covers all 240,400 owners and 1,601,698 acquisitions. Four folds contain
60,941 / 59,370 / 61,107 / 58,982 owners and 400,425 / 400,425 / 400,424 / 400,424 acquisitions.
The cached corpus-representative Murcko identity yields 125,381 families. 10,127 acyclic owners
have no shared scaffold identity. Combining families with signed copy groups yields 124,553
components. The largest spans 9,566 owners and 81,415 acquisitions. There are zero family,
copy-group or physical-copy crossings. Job 28549 used 1.131 CPU-s and .534 GiB peak anon. The final
projected build reproduced both output digests from the initial build, whose imports drove peak
anon to 1.074 GiB.

The available source archives do not supply the training experiment. V7 and Physics v5 fit on
all V4 owners. E2E v10.2 and Forward-v4.0 used V4 fit data. Judge v2 used 79,054 fit owners and
covers older catalogue slates. Stage2-v5.3's out-of-fold replay covers W1. The published gen-v3
tape covers its locked 768-query read. The route defines which families and physical copies every
producer must exclude upstream. Each outer fold requires source checkpoints that exclude its
held groups even when producing inner training views. Both views use the fixed slate, with
matching wrong-spectrum partner identity across producer receipts. Production scoring must
recompute spectrum-dependent ranks, including source-dependent ones, on that partner.

Within-query centering removes query offsets. Relative source membership and source ranks can
still carry prior signal. The source scales, held permutation MRR and matched-spectrum rank
correlation determine whether the centered inputs are usable. Board class standardization and
chemistry weighting remain separate endpoints. All six W1 chemistry cells are represented
among the 1,713 donor-disjoint queries, which retain .478 of the full W1 weight before
renormalization. The chemistry read preserves the six original cell masses. The board does
not provide the joint class-by-chemistry mixture.

[Route manifest](../../data/tmp/ranker_union_20261128/family-routes/manifest.json).

## 2026-11-28 · H1 first-formula candidate diagnostic admission

The frozen H1 Omni-total K128 Stage-1 archive binds all 154 signed bags. Its first readable
formula agrees with the truth on 150/154. The later Stage-2-sorted replay is a different input.
Use the signed H1 roster and explicit empty C3 exclusion table. Re-encode on the Stage-1
nominee formula, score the exact V7 catalogue with its frozen source calibration, and union
with the archived Stage-1 depth. Read R@48/128/256/512 and report the support by branch. Treat
this as a held proposal diagnostic. The fit/reserve width has yet to be selected.

Preparation projects the signed archive and rebinds 154 bags. Predict 3–10 CPU-s (floor 1),
.60 GiB peak anon (floor .06), 1.5 GiB cap. Encoding covers one padded B192 batch: predict
1–4 GPU-s including warm execution (one forward floor about .03 GPU-s), up to 1.5 GiB VRAM
and 1.2 GiB anon. Declare 2 GiB VRAM and 2 GiB host, with 75 s including cold setup. Scoring
visits 143 formulas, 143,126 unique drawings and 157,217 candidate pairs, with up to 38,814
key lookups for depth 512. Predict 15–300 CPU-s including cold key fill (floor 2–4 CPU-s for
cached scatter additions and lookups), .9–2.2 GiB anon, 3 GiB cap, four CPUs. Use admitted
CPU jobs and the regular shared GPU queue.

## 2026-11-28 · H1 held proposal result

The first readable Stage-1 formula matched 150/154 truths (.9740). The 150 unchanged formula
inputs reproduced all 8,192 archived V7 slope bits per query. Each of the four changed formula
inputs produced different slopes. The union preserves legacy K128 and adds V7 candidates
deduplicated by the exact metric key. Intervals use 5,000 paired draws over 143 families.

| V7 depth | V7 alone | Legacy K128 + V7 | Paired gain vs legacy K128 |
| --- | ---: | ---: | ---: |
| 48 | .58442 | .88312 | +.06494 [.02548, .11466] |
| 128 | .69481 | .91558 | +.09740 [.04667, .15287] |
| 256 | .80519 | .94156 | +.12338 [.06711, .18182] |
| 512 | .83117 | .95455 | +.13636 [.07895, .19634] |

Legacy K128 recalled 126/154 (.81818). The union at V7 K128 finds 15 additional truths and the
union at K512 finds 21. This updates the .92 K512 expectation. The candidate ranker, adoption
depth, and board gain require independent fit/reserve and held reranking.

CPU 28551 prepared the signed inputs in 6 s with .64 GB peak anon. GPU 28553 re-encoded 154
queries in 10.6 s scoped with 1.07 GiB VRAM, 1.46 GiB peak anon and 12.02 CPU-s. The one-batch
GPU work fell below the busy sampler's resolution. CPU 28556 scored 157,217 candidate pairs and
issued 38,814 distinct keys in 27.07 s wall and 75.48 CPU-s. Cold key resolution took 20.2 s.
Peak anon 2.88 GiB exceeded the prediction and approached the cap. Forkserver workers inherited
Torch imports through the scoring entry point. Stage-local imports remove Torch from that
worker import path. Post-fix whole-job peak has yet to be measured. CPU 28559 read the recall
from the existing outputs with .596 GiB peak anon. H2 stayed sealed.

[Score receipt](../../data/tmp/ranker_union_20261128/h1-nomination/score/nomination.json) ·
[Paired recall](../../data/tmp/ranker_union_20261128/h1-nomination/score/h1-recall.json).

Focused integration verification budgets 10–25 CPU-s, 2 GiB peak anon, two CPUs and a 3 GiB cap.
The verification reads small fixtures and performs no training.

## 2026-11-28 · Exact training-slate dependency

The archive audit found no complete family-safe ancestry for the incumbent
inverse model. It found a historical negative exposure on a frozen C2
target, and the release Stage-1 boosters lack family-disjoint training
roles. The complete E2E v10.2 stack also requires fresh exclusion-aware
producer checkpoints. The signed routes alone cannot make these scores
out of fold. Native Forward-v4.0, Judge-v2, absence, Stage-2 and generated
candidate tapes still lack full matched issuance on this roster. No
final ranker, panel MRR, SwapGuard result or T4 runtime is available.
See [producer crossfit](2026-11-28_ranker-union_producer-crossfit.md).

The release owner confirmed the only archived exact active-v7/v7-fix
pair is on 16 common visible training-copy IDs. W1 has guarded Stage-2
and C3 component replays, NP500 has matched constituent engine scores,
and H1 has the archived v7-fix Stage-2 parents. None provides the pair
of complete issued releases on the required same-query panels. The
chemistry protocol requires the full 2,750-query W1 population and
reads the instrument-matched regime. A W1-disjoint report cannot be
used as that gate by assigning zeros to the other queries.
[Release panel protocol](../../data/tmp/kaggle_v8_20261128/protocol_panel/report.json).

The NP500 archive confirms the nomination blocker directly. All
43,359 readable primary draws across 500 queries have the truth
formula, so it cannot supply a blind first legacy formula.
The signed 3,569 physical scans are available for a fresh
pre-Stage-2 replay. A 10 ppm neutral-mass index census has
33,850 hypothesis lanes, 2.31M isomer drawing/query pairs and
14.55M drawing/acquisition pairs before legacy library, guided
generation or model features. This is a catalogue proxy for
work, not an exact runtime. A fresh replay must also close
the independently unresolved processed-copy exclusions.

Physics-v6's first lattice fit stopped before held-loss
plateau, and its held scoring prerequisite did not seal. A
fold-safe Physics-v6 score tape remains unavailable.
[Physics-v6 record](2026-11-28_specworld_physics-v6-lattice.md).

The signed catalogue proposal, generator-provenance and
attention-ranker code is staged. The exact original fit
stopped at producer admission. A formula-picker training
slate and a reduced feature set would alter the requested
serving distribution, so those separate fit designs were
left unexecuted. No ranker checkpoint, full V4 epoch time,
plateau, matched panel MRR, SwapGuard, shuffled control, or
400-query physical T4 time was produced. H2 stayed sealed.
