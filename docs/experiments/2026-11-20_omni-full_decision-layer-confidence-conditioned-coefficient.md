---
date: 2026-11-20
line: omni-full
arm: decision-layer-confidence-conditioned-coefficient
status: legacy
result: pre-registration only: confidence-conditioned coefficient g by K bins of base margin, predicted +.000 to +.006 on S2o-lm; read in 2026-11-20_omni-full_decision-layer-confidence-conditioned-coefficient-2.md (+.0020 K=2, stopped)
topics: decision-layer-2q, omni
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25600 at b2b89c7b
---
### 2026-11-20 · omni-full: decision layer · confidence-conditioned coefficient · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, as above; stand-in population at .198. Registered after the redundancy probe, before any fit.

**Why.** On the base's failed queries the gate has kind information (AUC .72-.75) but is overconfident. One global g must be small enough not to hurt there, which wastes its value elsewhere. Letting g vary with the base's own certainty is the servable, low-capacity form of the recalibration.

**Arm.**
- Ge-bin-K (K = 2, 4): v2's posterior and the point population, as Ge-pt.
- g is cross-fitted separately within K bins of the base's within-query z margin (top row minus second). Bin edges are quantiles of the training folds' margins.
- RR is per query and the mix is additive, so this is exactly a step-function g(margin) with K coefficients.

**Predictions** (mix at .198, paired 95% interval):
- Ge-bin-2 on S2o-lm: +.000 to +.006. On stage2_q: +.003 to +.009.
- C1 cost shrinks to -.010 to -.025 (from -.034 / -.032).
- Ge-bin-4 is within .002 of Ge-bin-2: the extra cut adds variance faster than signal.
- Neither closes a third of the shuffle gap (+.010 over Ge-pt). The information the gate lacks on failures is not recovered by rescaling.

**Decision rule.** Ship-worthy only under the original rule: S2o-lm's interval excludes 0 and no share in .10-.40 reads below -.002. Otherwise the levers are new evidence and more C1 queries.

