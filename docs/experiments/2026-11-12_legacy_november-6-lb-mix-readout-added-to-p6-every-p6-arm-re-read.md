---
date: 2026-11-12
line: legacy
arm: november-6-lb-mix-readout-added-to-p6-every-p6-arm-re-read
status: legacy
result: under LB-mix weights (C1 .20/C2 .61/C3 .19) P6 over A3 is only +.010 [-.015,+.036] (headline +.030); no-forward -.067 [-.105,-.029], no-DB-priors -.037 [-.067,-.007]; removing generated-only rows -.022
topics: decision-layer-2q, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6964 at b2b89c7b
---
### November 6: LB-mix readout added to P6; every P6 arm re-read under it

`casmi.studies.poe.readout` now also reports headline, Δ and its 90 % interval with the class weights rescaled
to the LB calibration's reachable mix (C1 .20, C2 .61, C3 .19; pools kept in proportion within class;
`poe.lb_mix`). It is computed from the saved OOF RR, so earlier arms are re-read without refits.

| arm | Δ vs A3, headline [90% CI] | Δ vs A3, LB mix [90% CI] |
|---|---|---|
| P6 base (`poe_v2`) | +.030 [+.007, +.054] | +.010 [−.015, +.036] |
| no route features (`abl_gen`) | −.011 [−.029, +.007] | −.011 [−.032, +.011] |
| no DB priors (`abl_db`) | −.005 [−.032, +.021] | −.037 [−.067, −.007] |
| no forward (`abl_fwd`) | −.048 [−.080, −.015] | −.067 [−.105, −.029] |
| no library/analogs (`abl_lib`) | +.023 [−.001, +.047] | +.005 [−.021, +.032] |

- Most of P6's headline gain is C3 weight. Under the LB mix it is +.010 and not resolved.
- Candidate support under the two mixes, on A3's frozen scores (`/tmp/ideation_C/guided.py`, cached):
  - Removing every generated-only row costs −.085 headline but −.022 under the LB mix, and lifts pub/C2 from
    .711 to .760.
  - Removing the plain (unguided) generated-only rows costs −.003 headline and gains +.002 under the LB mix.
    That keeps 93 % of the rows, so it is no material compute saving.

