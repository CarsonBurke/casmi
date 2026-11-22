---
date: 2026-11-20
line: omni-scale
arm: acquisition-augmentation-distribution-matched-cpu
status: legacy
result: pre-registration only: distribution-matched acquisition augmentation for m1 (broad .25) predicts -.002 unfloored and +.008 at 1% floor on W1 RR@25; CPU: matching to visible sets changes almost nothing (keep-peak-set .967-1.000)
topics: omni, spectrum-density, instrument-shift
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22676 at b2b89c7b
---
### 2026-11-20 · omni-scale: acquisition augmentation, distribution-matched (supersedes the floor pack) · CPU build and measurement, prediction

**Why redesign.** The lead and the user found the static floor pack
unconvincing: 50% of spectra clean and a fixed 7-point grid. Its review
also found defects:
- Readers crashed on its 8N raw counts.
- Peaks tied on decimal floors.
- Old runs could not resume.

eb0d455 fixed those, but the pack is now removed (`casmi.omni.floors`,
`data/e2s/floors128`).

**Does omni already model detection?** Yes, in its score.
- The mixture likelihood sums over observed peaks only.
- Kinetics censors a predicted ion below the floor instead of charging
  it as absent. The floor is the weakest kept peak's weight plus a
  learned shift per (domain, cut), at kinetics.py:617-621. The detected
  share is at kinetics.py:742.
- Q reads the floor, the kept and raw counts and the cut flag
  (query.py:333-334).

So a variant moves the model's floor with its peaks, and augmentation
teaches the rest (the peak gate, Q) how structure looks under other
detection processes.

**Design** (`casmi.omni.acquire`):
- **Collation.** In the training collator, after the slots are laid out,
  each distinct spectrum gets a fresh variant per step from a counter
  hash of (seed, step, spectrum). A list's candidates and every query
  slot of a spectrum share it.
- **Kernel** (numba), in order:
  - log-normal intensity scatter, s uniform on [0, .3];
  - detection with a logistic rise of width uniform on [0, .5] decades
    around threshold t, relative to the scattered base peak, which is
    always kept;
  - the export's k strongest;
  - weights renormalised, and the slot compacted in place.
- **Raw counts.** A cap that bites gives an exact count. For a spectrum
  the pack cut, the count is the kept peaks plus the source tail's
  expected detections, read from per-spectrum count curves
  (`data/e2s/acq/kgroups`, 25 log-spaced relative intensities). The 513
  rule holds when nothing is lost.
- **Plan bounds.** A variant only removes peaks, so the base plan bounds
  every batch.
- **Not drawn yet:** noise peaks and m/z jitter. Both add or move peaks,
  and so add edges the plan never counted.
- **Prior, matched part** (`Prior.matched`). A variant's floor is
  max(own, y), so y's CDF is F_target / F_train, made monotone from the
  right. A variant's count is min(own, k), so k's survival is
  S_target / S_after-floors, simulated through the curves on all kept
  spectra and made monotone from the left. Where a removal cannot reach
  the target (a denser, lower-floor set), the variant stays as
  recorded.
- **Prior, broad part.** With probability `broad`, t is log-uniform on
  [1e-4, 5e-2] and k log-uniform on [16, 256].
- **Config:** `--acquire data/e2s/acq/kgroups --acquire-target
  FILE:SET --acquire-broad 0.25`.

**Mistake caught before any run.** The first prior drew t and k straight
from the target's own distribution, compounding with each spectrum's
own acquisition. A training-like target then left 27% of spectra their
peak set and cut mean peaks from 67 to 26.

**Measured on 32,768 kept spectra** (`acq_emergent.log`):

| target | broad | keep peak set | mean peaks | cut share |
|---|---|---|---|---|
| training (self-match) | 0 | .998 | 66.9 | .343 |
| W1 | 0 | .967 | 66.4 | .342 |
| Enveda-S1 | 0 | 1.000 | 67.0 | .344 |
| any of the three | .25 | .73-.75 | 54.4-54.7 | .257 |
| any of the three | .5 | .53-.55 | 44.1-44.3 | .188 |

At broad 0, the 67 peaks in the first row is the recorded mean.

So against the visible sets, matching changes almost nothing: W1 sits
next to training, and Enveda is denser with lower floors. The broad
part does nearly all the work. The calibration that matters is the
hidden set's quantiles, requested from kaggle through the lead.

**Cost.**
- Kernel: 7 to 10 µs a slot after compiling.
- Curves: 226 s wall at idle weight, 132 CPU-s, 105 MB.

**Prediction.** W1 RR@25, same-formula rows, strict regime (exclude 51).
m1-aug at broad .25 minus an unaugmented twin:
- Unfloored: -.002, expected within [-.006, +.002].
- At a 1% floor: +.008, expected within [+.003, +.014].
- Enveda: within ±.002.
- A hidden set calibrated as floored moves the matched part, and these
  predictions with it.

**Twin rule (lead).** m1 runs with augmentation, and the twin is held. It
is released if m1-aug's unfloored W1 read falls below what scale alone
should give minus .006 (m1-aug - omni-kin2 on unfloored W1 top1 under
+.009), or if kaggle's floor probe lands in between. The m1 receipt
confounds scale with augmentation.

