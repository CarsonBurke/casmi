---
date: 2026-11-09
line: legacy
arm: candidate-independent-per-peak-noise-gate-for-the-forward
status: legacy
result: pre-registration only: candidate-independent per-peak noise gate (post-hoc gf_ll_80 .4316 vs fwd_ll .3983); read in 2026-11-09_legacy_second-lead-takeover-orphaned-results-recorded-two-pre.md (fg_ll .415)
topics: forward-model, architecture
moved_from: ABLATIONS.md line 9183 at b2b89c7b
---
## 2026-11-09: candidate-independent per-peak noise gate for the forward model (running)

**Defect.** fwd-v2's noise gate is `noise_head(cat[glob[spec_mol], cond])`, where glob is the candidate's state.
Each candidate therefore sets its own noise share for the same observed spectrum, which is a likelihood loophole
when candidates are compared. Fixing the gate post hoc already helps: gf_ll_25 gives .4098 and gf_ll_80 .4316,
against fwd_ll's .3983 (gate profile, above).

**Design** (`ForwardConfig.noise_gate = "peak"`; the default "molecule" is unchanged).
- `PeakNoise` gives each observed peak a noise logit from the measured spectrum and acquisition only:
  - 14 `peak_features` (`forward/data.py`): position relative to the precursor, intensity and rank, peak count,
    13C isotope relations, and the mass defect of the peak and of its neutral loss;
  - the acquisition condition `cond` (adduct, library, domain, mode, CE, precursor);
  - 2 rounds of mean/max set pooling over the spectrum.
- Each peak's density is sigmoid(t_p)/range + sigmoid(-t_p) * q_c(p). The candidate enters only through q_c.
- The gate re-encodes the acquisition condition itself (`noise_logits`). So the retrieval model's cond, which
  carries the candidate's reference, never reaches it.
- The gate and its condition run in float32 under autocast. In BF16, packing (batch position and neighbours)
  moved a spectrum's logits by about 1e-3, a small candidate-dependent term. Tests pin invariance across
  candidates and across batch layouts. The A3 report fails if a query peak's logit differs across candidates
  by more than 1e-4.
- Init: zero output weights with the bias at the preimage of -1.2 under the 6 tanh bound. The model starts at
  a constant gate near fwd-v2's mean (-1.2). `train.initialise` drops noise_head and loads everything else from
  fwd-v2.

**Protocol.**
- Fine-tune from runs/forward/v2/best.pt with `data/tmp/fgate_20261109/fgate_v1.json`:
  5 epochs, lr 2e-4, muon .0025, chained 11-min sessions (at most 3), BF16 and compiled.
- Selection is on the six-cell dev macro (`studies/fgate_dev`): FCP np/pub C2/C3 plus 80 + 80 seeded e180
  C2/C3 queries.
- Standalone RR@25 uses the gate-profile protocol on the A3 truth-present formula groups, against fwd_ll and
  gf_ll_80, in np/pub/e180 x C2/C3 cells. Every cell, macro and paired interval is also read without the
  selection queries ("unselected"). These overlap A3 in npC2 46/113, npC3 40/95, pubC2 235/770 and
  pubC3 90/429, plus the e180 sample.

**GPU estimate before queuing.**

| item | GPU-s |
|---|---|
| training, 3 sessions | ≤ 2,700 |
| v2 dev baseline | ~120 |
| A3 scoring and peak export, 839k rows | ≤ 1,800 |
| readout variants | ≤ 900 |
| **total** | **≤ ~5,500** |

