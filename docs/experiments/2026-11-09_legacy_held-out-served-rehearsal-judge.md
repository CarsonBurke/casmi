---
date: 2026-11-09
line: legacy
arm: held-out-served-rehearsal-judge
status: completed
result: held-out served rehearsal (207 queries) does not reproduce LB order W1 .484 > A3 .455 > P6 .408: P6 - A3 +.006 [-.024,+.036], W1 - A3 -.027 [-.044,-.010]; served ~ offline (RR equal on 86%); LB gap is not a serving artefact
topics: eval-protocol, dev-panels, kaggle-serving
moved_from: ABLATIONS.md line 9103 at b2b89c7b
---
## 2026-11-09: held-out served rehearsal judge (completed, does not anchor)

The served pipeline was run on 207 eval held-out queries (533 spectra), drawn to LB_MIX with per-query exclusions:
C1 drops its own spectra, C2 the truth's library spectra, and in C3 the truth is absent from every DB. Folds were
held out. Data and scripts are in `data/tmp/heldout_rehearsal_20261108/` and `scripts/heldout_rehearsal/`.

| Combiner | Served lb_mix [90% CI] | − A3 [90% CI] |
|---|---|---|
| Stage-1 guided | .647 [.603, .688] | −.034 [−.067, −.002] |
| A3 LightGBM | .681 [.638, .723] | – |
| P6 | .688 [.643, .731] | +.006 [−.024, +.036] |
| rf_lme_dppm_ext2 | .687 [.648, .722] | +.006 [−.023, +.036] |
| full_lme_dppm | .689 [.648, .728] | +.008 [−.024, +.038] |

- **Served ≈ offline.** Served reciprocal ranks equal the offline OOF ones on 86% of queries. Truth route counts in
  the top 500 match on 99%.
- **The judge does not reproduce the LB order** (W1 .484 > A3 .455 > P6 .408). It puts P6 ≥ A3, all of P6's lead
  coming from C3.
- **Offline W1 would also fail.** On the same draws W1 is −.027 [−.044, −.010] below A3, so W1 was not rehearsed.
- **Conclusion:** the LB gap is not a serving-path artefact. Eval held-out queries, whose truths come from public
  libraries, differ from the hidden test population. No eval-query rehearsal at this mix can be a promotion judge.
- **Next:** a stratum scan (pool × class × truth popularity/prior × instrument) for populations that reproduce the
  LB order. Hypothesis: A3's env-prior and popularity features overfit to the popular truths of public libraries.

