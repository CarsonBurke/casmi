---
date: 2026-11-21
line: ranker
arm: guided-route-drop-at-strong-fit-result-held-out-setup
status: legacy
result: dropping guided routes at mean 1 (m1-noguide vs fam-m1): np·non -.113 [-.163,-.063], pub·non -.051, e180 C2 -.013 [-.023,-.003] at 1500 rounds; routes help e180 C2 too, prediction falsified
topics: ranker-gbdt, shortcut-leakage, generation
moved_from: ABLATIONS.md line 29220 at b2b89c7b
---
### 2026-11-21 · ranker: guided route drop at strong fit (`m1-noguide`) · result, held-out setup

`m1-noguide` against `fam-m1` at matched rounds: mean 1, family folds, e180 held out, so the e180 rows are the
transfer diagnostic. +2q best-of, 95% family interval; single-seed delta SD in the last column.
File: `read_m1_noguide.json`.

| population | @200 | @600 | @1000 | @1500 | delta SD |
|---|---|---|---|---|---|
| np·member | −.001 | −.005 | −.004 | +.008 | .008 |
| np·non | −.052 [−.104, .001] | −.086 [−.137, −.038] | −.101 | −.113 [−.163, −.063] | .010 |
| pub·member | +.001 | +.002 | −.005 | −.004 | .002 |
| pub·non | −.042 | −.044 | −.051 | −.051 [−.069, −.033] | .003 |
| e180 C2 | −.009 [−.021, .002] | −.013 [−.024, −.002] | −.010 [−.020, −.001] | −.013 [−.023, −.003] | .002 |
| e180 C3 | −.001 | .000 | .000 | +.001 | .002 |
| boardw | +.002 | −.001 | −.005 | −.001 | |

- **Prediction (d) is falsified, in the opposite direction.** Without the three route features, e180 C2 doesn't
  recover; it loses another −.010 to −.013, beyond 4 delta-SD at 600-1,500.
  - Against `inc`@600, `fam-m1` is at −.014/−.030/−.032 (200/1,000/1,500) and `m1-noguide` at −.023/−.041/−.045.
- The frontier's e180 C2 loss doesn't run through the routes. They help e180 C2 at strong fit, where at 600 rounds
  and sum-1 weights they were neutral.
- On C3 the drop costs more as the fit grows: np·non −.05 → −.11, pub·non −.04 → −.05. On members it stays within
  noise.
- For the lead's point 4: on a population stage 2 never trained on, the routes transfer. If their dev separation is
  partly seeding leakage, what they carry still helps a held-out acquisition population.
- Together with the sibling and density diagnosis, this says the routes are mostly catalogue-density signal, which
  e180's own truths have less of but still benefit from.
- The e180-in-training half (`e-noguide`, `e-m1-noguide`) is queued.
- Transfer line, `m1-noguide`@1500 against `inc`@600: e180 C2 −.045, FAIL.

