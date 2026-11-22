---
date: 2026-11-22
line: omni-scale
arm: forced-domain-w1-read-qtof-token-on-np
status: completed
result: serving every W1 query as qtof instead of timstof gains +.021 [+.004, +.039] RR@25 on the board mix (np .75 / e180 .14 / pub .11), from np unknowns (+.031 [+.004, +.059]); qtof-specific (orbitrap mixed), e180 flat to −.007; calibration-route; every band held but pub qtof → orbitrap (−.050)
topics: omni, domain-token, instrument-shift, np-chemistry, e180, kaggle-serving
parent: 2026-11-22_omni-scale_step-0-which-of-the-domain-token-s-routes-carries.md
code: src/casmi/omni/evaluate.py (score), src/casmi/spectra.py (instrument_domain → DOMAIN_INDEX)
runs: m1 (runs/omni/ladder/omni-m1 ema, fp16), mlq 23080
scratch: data/tmp/omniscale_20261121/domforce/{build.py,read.py,contrast.py,prediction.md,force.json,tables/}
---

## 2026-11-22: forced-domain-w1-read-qtof-token-on-np (omni-scale)

**Question.** np and e180 queries are all timstof at serving (domain index 0; traced in the domain-route record).
m1's timstof calibration may carry a learned NP behaviour that serving them under another domain token avoids. If
so, how much is it worth on the board, and is it qtof-specific or any-non-timstof?

**Prediction (registered before submit, scratch prediction.md).** RR@25, forced minus native, paired:
- np/C2 qtof +.02 [−.02, +.06], orbitrap +.01 [−.03, +.05]; P(qtof ≥ +.10, inverse-like) < .1;
- np/C2+C3 qtof +.03 [.00, +.06], orbitrap +.015 [−.02, +.05];
- np/C1 qtof +.02 [−.02, +.06];
- e180/C2+C3 qtof −.005 [−.02, +.01], orbitrap −.015 [−.035, +.005];
- pub/C2+C3 forced timstof −.025 [−.045, −.005]; pub cross-forced (qtof ↔ orbitrap) −.01 [−.03, +.01].

**Treatment and control.**
- Treatment: m1 (fp16) scored on four W1 tables, with every spectrum's domain forced to native, timstof, qtof or
  orbitrap.
- Control: the native table. The same score call is used throughout, so differences are paired per query.

**Evaluation.** RR@25, 90% paired bootstrap.

| stratum | n | native RR | → timstof | → qtof | → orbitrap |
|---|---|---|---|---|---|
| np/C1 | 40 | .321 | 0 | +.011 [−.029, +.055] | −.053 [−.128, +.020] |
| np/C2 | 113 | .271 | 0 | +.018 [−.020, +.056] | −.034 [−.077, +.007] |
| np/C3 | 95 | .203 | 0 | +.047 [+.010, +.088] | +.061 [+.020, +.104] |
| np/C2+C3 | 208 | .240 | 0 | **+.031 [+.004, +.059]** | +.010 [−.020, +.041] |
| e180/C2+C3 | 628 | .762 | 0 | −.007 [−.020, +.006] | −.028 [−.044, −.011] |
| pub/C2+C3 | 1163 | .321 | −.018 [−.029, −.006] | −.005 [−.013, +.002] | −.023 [−.031, −.015] |
| pub/C1 | 128 | .291 | −.052 [−.091, −.014] | −.034 [−.057, −.012] | −.012 [−.041, +.014] |

On the board mix (np .75 / e180 .14 / pub .11), every query served as qtof, against today's serving with every
query as timstof: **+.0214 [+.0036, +.0394]** (contrast.py). The np-only oracle, qtof on np alone, is +.0209
[+.0034, +.0386] against native.

**Calls.**
- Every registered band held except one: np/C2 +.018 in [−.02, +.06], np/C2+C3 +.031 in [.00, +.06], np/C1
  +.011, e180 qtof −.007, e180 orbitrap −.028 in [−.035, +.005], pub → timstof −.018, pub orbitrap → qtof −.011.
- The miss: pub qtof spectra forced to orbitrap lose −.050 [−.068, −.033] (n=520), against a band of
  [−.03, +.01]. Orbitrap's rows are further from qtof's than predicted, in the direction that costs pub qtof.
- np/C2's qtof gain is not inverse-sized: +.018, with P(≥ +.10) ≈ 0. So the S1 forced-domain read was skipped
  (lead's condition).
- It is qtof-specific. Orbitrap helps np/C3 but costs np/C1 and C2, and costs e180. The gain is not
  "leave timstof", which would point to density. It is qtof's calibration rows, which matches the domain-route
  record (np/C2+C3: calibration carries +.023 of the full route's +.034).
- The read is m1's alone. kin2 and m2 are not read.

**What followed.**
- Sent to kaggle and the lead together. kaggle is building a board probe that serves inverse + omni as qtof,
  against v7.
- The lead set the next item after m2: refit timstof's calibration rows alone (energy and transmission scales) on
  training e180 + NP spectra, with W1 molecules excluded by ik14. It is read paired against all → qtof on the same
  W1 mix. If it beats all → qtof without the e180 cost, it replaces the token trick.
