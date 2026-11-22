---
date: 2026-11-09
line: legacy
arm: fit-fwd-v2-s-untrained-enveda-np-examples-library-row
status: completed
result: fitting fwd-v2's untrained library row (negative): np (248) fwd_ll RR -.044 [-.084,-.007] (a) / -.045 [-.087,-.011] (b), readout RR -.009 / -.003, truth LL +.171 / +.124 nats; shared isomer gain hurts ranking; not adopted
topics: forward-model, instrument-shift
moved_from: ABLATIONS.md line 9162 at b2b89c7b
---
## 2026-11-09: fit fwd-v2's untrained enveda-np-examples library row (completed, negative)

All fwd-v2 weights were frozen except library row 1, which serves the hidden test's library. The row was fitted
under the native timstof domain. Arms: (a) all libraries, (b) enveda-180 only. A test-matched arm collapses to
(b), because data/test is copied enveda-180. Scoring used the W1 shortlist, with only np rescored and spliced into
the production dump. Results are paired against fwd-v2's random row (95% CI):

| np (248) | (a) all libraries | (b) enveda-180 |
|---|---|---|
| readout RR | −.009 [−.042, +.024] | −.003 [−.031, +.025] |
| fwd_ll RR | −.044 [−.084, −.007] | −.045 [−.087, −.011] |
| truth log-likelihood, nats/spectrum | +.171 [+.148, +.194] | +.124 [+.102, +.146] |

- **Not adopted.** The fitted row explains np spectra much better, but the gain is shared by all isomers, so
  ranking gets worse. Library dropout showed the same pattern.
- **Reading:** forward likelihood is misaligned with discrimination. One suspect is the candidate-dependent noise
  gate (`forward/model.py` noise_head reads the candidate's glob). A gate-redesign follow-up is running.
- **Cost:** about 1,456 GPU-s, including a 901 s fit slowed by the host disk stall.
- **Code:** `forward/train.py` gains fit_lib / init / libs options; an Inductor `attention_bias` fix in
  `model.py`; tests. Scratch outputs are in `data/tmp/librow_20261108/`.

