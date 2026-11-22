---
date: 2026-11-20
line: omni-scale
arm: detection-floor-augmentation-for-m1-pack-built
status: legacy
result: pre-registration only: floor-pack augmentation for m1 predicts -.002 unfloored and +.010 at 1% floor on W1; pack built (1,895,548 spectra, 66.8 mean peaks, even .25% floor halves it to 37.5); superseded by the acquisition-augmentation record
topics: omni, spectrum-density, instrument-shift
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22581 at b2b89c7b
---
### 2026-11-20 · omni-scale: detection-floor augmentation for m1 · pack built, prediction

**Why.** omni2's degraded read: a serve-time floor at 1% of the base peak
costs omni-kin2 -.023 [-.029, -.016] on W1 (73 to 30 peaks), and kin2
the same. The hidden set's floor is unknown (lead).

**Design** (`casmi.omni.floors`, commit 89c9067):
- A floor pack of kgroups' spectra, `data/e2s/floors128`.
- Block 0 is the pack as recorded. Blocks 1 to 7 apply floors at
  .25, .35, .5, .71, 1, 1.41 and 2% of the base peak.
- Each block is derived from the packed peaks (a relative floor commutes
  with the 128-peak cut). It is tested equal to the floored source
  spectra packed by `PackedSpectra.build`, raw counts included.
- Raw counts: the kept count where the floor removed a kept peak (so not
  cut); else the source store's count over the floor, with the 513 rule.
- Each step reads each distinct spectrum as recorded with probability
  .5, else through a uniform floor, from a counter hash of (seed, step,
  spectrum). Every candidate of a list sees the same variant.
- A floor only removes peaks, so the base plan, costs and edge counts
  bound every block, and nothing is recounted.
- Config: `--floors data/e2s/floors128 --floor-none 0.5`.

**Pack.**
- Build cost: 124 s, 75 CPU-s, anon peak 1.38 GB, 7.0 GB on disk.
- 1,895,548 kept spectra, 66.8 mean peaks as recorded.

| floor | mean peaks | share thinned | share still cut |
|---|---|---|---|
| none | 66.8 | | .343 |
| .25% | 37.5 | .513 | .058 |
| .5% | 30.2 | .624 | .036 |
| 1% | 23.4 | .737 | .022 |
| 2% | 17.1 | .839 | .011 |

So training spectra carry many peaks under .25% of the base peak, and
even the lowest floor halves the mean.

**Prediction.** W1 RR@25 on same-formula rows (2,215 queries), strict
regime (exclude 51). m1-aug minus an unaugmented m1 twin, same init
(kin2), lists r0 and steps:
- Unfloored: -.002, expected within [-.006, +.002].
- At the 1% floor (omni2's `data/e2s/omni/deg/w1-f01`): +.010, expected
  within [+.004, +.016]. That is about half the floor's loss; removed
  peaks did carry signal.
- Enveda at 1%: +.01 to +.02, with intervals crossing 0 at n=128.

**Cost.** The twin is a second m1, about 23 GPU-min. Floored reads are
about 1 GPU-min a network.

