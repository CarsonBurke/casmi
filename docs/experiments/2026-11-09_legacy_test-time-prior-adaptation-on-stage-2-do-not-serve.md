---
date: 2026-11-09
line: legacy
arm: test-time-prior-adaptation-on-stage-2-do-not-serve
status: legacy
result: label-shift EM prior tilt on Stage 2: do not serve; W1 tilt-minus-calibrated e180 .5 -.015 [-.022,-.011], A3 -.013 [-.018,-.009]; calibration alone gains only near source mix (W1 +.0125, -.006 on c3-heavy); no probe-consistent mix reproduces W1 > A3 > P6
topics: prior-shift, decision-layer-2q
moved_from: ABLATIONS.md line 9227 at b2b89c7b
---
## 2026-11-09: test-time prior adaptation (label-shift EM) on Stage 2: do not serve

**Question.** Offline evaluation overpredicts the LB, and the probes point to a shift in the candidate-side prior.
Can a transductive label-shift correction of the Stage-2 posterior (Saerens et al. 2002), fitted without labels on
all served queries at once, recover that shift?

**Method** (`src/casmi/prior_shift.py`).
- The prior is log-linear over candidate patterns, read from candidate attributes only:
  - origin: COCONUT/LOTUS, PubChem-only, edit-generated, other;
  - popularity bin;
  - generation routes;
  - library membership;
  - env_ratio level (synthetic-typical, neutral, NP-typical).
- Each list also gets a null "truth not shortlisted" class. That makes 12 tilts plus the null.
- Calibration is bias-corrected temperature scaling ("bias" variant) or temperature only ("temp" variant),
  fitted on out-of-fold eval scores under the LB-mix source weights. Member truths also enter as NP-cleared
  copies at share .22.
- The source mass the tilt normalises by is cross-fitted by the frozen query folds.
- The tilt is fitted by MAP with a Gaussian ridge toward no shift. Serving keeps the raw scores when the fit
  fails or |θ| exceeds 4.
- Wiring sits behind an optional `prior_shift.json` asset (`submit --prior-shift`, `build_assets --prior-shift`,
  the kernel stage-2 asset map). Nothing is staged by default.

**Validation** (CPU; `scripts/prior_shift/`; outputs in `data/tmp/prior_shift_20261109/`).
- Systems: A3, P6 and W1, each on its own OOF shortlist (3805 instances).
- Scenarios reweight eval instances by truth attributes:
  - pure bin label shifts;
  - class mix;
  - non-member share;
  - e180 share .3 or .5 of the whole population, which is where forensics places the hidden test.
- Each replicate bootstraps the eval queries (Poisson), draws 400 served queries and fits the tilt on them without
  labels. There are 100 replicates over ridges 0 to 100.
- A separate run bootstraps the source fits (`source_boot.py`, 12 refits per system).
- Calibration (calibrated θ = 0 minus raw) and tilt (adapted minus calibrated) are reported separately.
- The ridge rule was fixed before the results were read (`select.py`). It picked the bias variant at ridge 30.
  Its no-shift p95 gate rests on about 5 tail points, so it is a screen, not a proof of safety.

**Results** (MRR@25; tilt at ridge 30, bias variant; ranges are 5 to 95 % over source refits).

| tilt minus calibrated | none | e180 .3 | e180 .5 | e180 .5 + non-member .5 | non-member .5 | c3-heavy |
|---|---|---|---|---|---|---|
| W1 | +.000 [-.004, +.003] | -.008 [-.015, -.002] | -.015 [-.022, -.011] | -.003 | +.009 | +.001 |
| A3 | -.001 | -.006 [-.011, +.001] | -.013 [-.018, -.009] | -.001 | +.010 | +.001 |
| P6 | -.001 | +.003 | +.002 [-.003, +.004] | +.013 | +.013 | +.004 |

- **Why the tilt fails on e180.** The tilt recovers pure bin shifts and the non-member share. On the e180 mixes it
  moves mass the wrong way: COCONUT/LOTUS share .11 against .31 true, synthetic-env share .48 against .32. e180
  changes the instrument and the candidate lists, which is conditional shift. EM explains it as a prior
  change.
- **Null mass is the main estimation error.** e180 truths fall out of the shortlist about twice as often as the
  null logit fitted on np/pub predicts: truth absent .22 against .10 to .12 estimated at e180 .5. The same holds
  for c3-heavy, .157 against .065.
- **Calibration alone is not a robust gain.**
  - W1: +.0125 at the source mix, but -.006 on c3-heavy and on e180 .5 + non-member .5.
  - A3: +.004 at the source mix, but -.012 on c3-heavy.
  - P6: +.004 at the source mix, +.007 to +.009 on the e180 mixes, but -.026 on c3-heavy.
  - Its gain exists only near the source mix.
- **Ceiling.** The label-fitted hindsight tilt (log-loss optimum) moves MRR only -.005 to +.038 against the calibrated
  ranking. It is about +.01 on the e180 mixes.
- **Without a ridge.** At ridge 0, 34 to 46 % of no-shift fits fail and fall back to raw scores.
- **Probe-consistent mixes** (150; 4 pure probes, χ² ≤ 4). No mix reproduces W1 > A3 > P6, raw or adapted. They
  need an unreachable share near .37 and put e180 at a median .06, not forensics' .3 to .6. They are a weak
  check. On them the tilt gives W1 +.001 (p05 -.005) and P6 +.004 (p05 +.000).
- **Visible test** (all e180; A3 served rows).
  - The estimated prior points the right way: PubChem-only .80, synthetic-env .52.
  - On the masked panel the tilt still costs -.009 ± .007.
  - On the as-served panel it falls back, because the library tilt is above 4.
  - Fold-mean and single-fold score spreads agree (ratio 1.01), so the calibration scale carries over to serving.

**Decision.**
- Do not serve the tilt on W1- or A3-like stacks: under the e180-heavy shifts the LB evidence points to, it
  loses to calibrated θ = 0 beyond source-fit noise.
- Do not serve the calibration either: it gains only near the source mix.
- P6's small, consistent tilt gain does not offset P6's own LB deficit.
- Not evaluated: the e180-retrained Stage 2 and the interaction-constrained (spectral + prior) Stage 2. Add them
  with `extract.py --ranked NAME=PATH`.
- The EM does not require a separable score, because it tilts the calibrated posterior. Separability would not
  remove the conditional shift found here: that sits in the spectral and recall terms, not the prior.

