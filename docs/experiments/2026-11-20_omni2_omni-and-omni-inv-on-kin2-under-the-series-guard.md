---
date: 2026-11-20
line: omni2
arm: omni-and-omni-inv-on-kin2-under-the-series-guard
status: legacy
result: pre-registration only: omni vs omni-inv (J inverse channel) warm from kin2, predicted J +.015 on W1, bar is late fusion with c2 q; read in omni2_omni-over-kin2-j-s-read-and-the-enveda-block-under-the.md (J -.0005 [-.007,+.006])
topics: omni, inverse
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21262 at b2b89c7b
---
### 2026-11-20 · omni2: omni and omni-inv on kin2, under the series guard · planned

**Arms.** A matched pair, identical except J:
- `--ladder omni`: E kinetics, donor matching, group units, Q, R, scalar
  prior, one unit epoch;
- `--ladder omni-inv`: the same plus J, the inverse channel
  (`casmi.omni.inverse`).

Both start warm from kin2's ema_16400, with kin2's 16400 read as the
base read, under the completed series guard (2,822 steps an epoch). The
library is read nowhere. The instrument class (domain) is read on the
calibration path only, so goal 2's "no library token, keep the
instrument class" is already the preset. Checkpoints: the scheduled
final step, never selected by S1.

**Price.** About 10 GPU-min an arm in one 15-min slice each, 21 for the
pair. omni-e1 took 555 s at one epoch, at 108 ms/step with the reads and
compile. J's per-cell MLP adds roughly a tenth to the step.

**Analytic minimum.** 2,822 steps x 108 ms = 5.1 GPU-min an arm, 10.2
for the pair.

**Reads.** Each arm is read on:
- W1 same-formula rows against kin2 and against each other. omni-inv
  is also read with J zeroed (`--without-inverse`), on the same graphs.
- Bench v3 dev against stage1, stage2 and fwd_readout on identical rows,
  per stratum (`casmi.omni.benchread`).
- Both series panels once incumbent rosters exist there.

**Prediction.**
- omni's S1 sel is .725 +- .015. omni-e1 reached .735, but the guard
  takes 4.7% of its data, and 102 S1 truths are now unseen structures.
- omni-inv minus omni on W1 same-formula rows is +.015, range -.005
  to +.04.
- omni-inv minus its own J-zeroed read is larger than omni-inv minus
  omni, because R co-adapts to J.
- **The bar J must clear (lead).** omni-inv alone must beat the
  cross-fitted one-weight fusion z(omni) + w z(q) of the matched omni arm
  with c2's q, on identical rows, on both held panels. Before the series
  panels carry q, the same read runs on bench v3 dev (formula folds,
  `data/tmp/omni2_20261120/fusion_cf.py`) as the first gate. There the
  reference is omni-full2 + w q at .539 all, .817 e180/C2. My
  expectation is that J alone falls short of it. c2 is a separately
  trained model with far more capacity on the inverse direction, and
  J reads only omni's own units. The informative reads are therefore
  also omni-inv + w q against omni + w q: whether J adds anything that
  late fusion with c2 does not already supply.
- If J adds nothing, the diagnosis starts at these points:
  - J's logit scale (out weight norm);
  - its share of the cell margin;
  - whether the detached glob starves the candidate side.

