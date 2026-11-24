---
date: 2026-11-09
line: legacy
arm: fix-1-stage-2-refit-of-w1-s-stack-with-e180-in-training
status: completed
result: fix 1 stage-2 refit with e180 in training, no arm passes the gate: e180xC2 +.029..+.039 vs W1; dropping clearing without e180 costs -.144; unconstrained e180 costs C3 .035-.095; e180n_fac np C2 -.027 [-.061,+.005]; recall (76% of e180 C3 absent) binds
topics: training-recipe, e180, shortlist
moved_from: ABLATIONS.md line 9436 at b2b89c7b
---
## 2026-11-09: fix 1, Stage 2 refit of W1's stack with e180 in training (completed, no arm passes the pre-registered gate)

Setup: W1's guided Stage-1 table, score tables, folds and hard-negative settings. Only Stage 2 changes.
Arms (`scripts/e180fix/s2.sh`):
- pools np/pub/e180;
- non-NP clearing .22 or 0;
- env prior yes or no;
- `casmi.rank --factorize` (LightGBM `interaction_constraints`: spectral and prior features in separate trees, with query shape in both);
- control w1n: W1 with clearing dropped and no e180.

Scoring: OOF, paired vs W1 (`scripts/e180fix/evaluate.py`; `data/tmp/e180fix_20261109/cells.md`). The decision rules were written before scoring (docs/history/lb-forensics-2026-11-09.md §5).

| cell (n) | e180n | e180c | e180n_env | e180n_fac | e180n_env_fac | w1n |
|---|---|---|---|---|---|---|
| e180 x C2 (536) | +.029 | +.039 | +.037 | +.038 [+.025, +.051] | +.031 | -.144 |
| NP members np/pub C1+C2 (999) | +.009 | -.010 | +.012 | -.007 | -.006 | +.014 |
| np C2 (113) | +.020 | -.004 | +.028 | -.027 [-.061, +.005] | -.021 | +.020 |
| np C3 (97) | -.095 | -.091 | -.054 | +.027 | +.048 | .000 |
| C3 np+pub (682) | -.048 | -.048 | -.035 | +.022 | +.041 | +.008 |
| all (2749) | -.004 | -.012 | +.001 | +.009 | +.012 | -.016 |

- **Clearing was W1's proxy for non-NP truths.** Without it and without e180, e180 x C2 falls by .144. With e180 in training, clearing costs NP members .019. Decision: drop it.
- **Unconstrained e180 training costs C3 .035-.095** on every C3 route.
  - Factorization recovers np/pub C3 (+.071 vs its twin) but costs np C2 .048 and NP members .016.
  - e180 C3 still loses in every e180-trained arm.
  - There is no no-e180 factorized control.
  - The partition leaks: `guided_sim` is in the prior block, and ppm is shared.
- **The env prior's sign on e180 x C2 depends on the constraint:** +.008 unfactorized, -.008 factorized. Decision: not kept. W1's kernel cannot serve it anyway.
- **Gate:** no arm passes. The unfactorized arms fail on C3. The factorized arms fail only on the np C2 point bound of .015, with intervals that include 0. Rule 3 read literally also rejects env.
  The best candidate, chosen after scoring and labelled as such, is e180n_fac. It is a drop-in for W1's `ranker_s2/fold*.txt`: identical feature lists, no code change.
- **LB pre-registration** (`data/tmp/e180fix_20261109/PREREG_e180n_fac.md`): point .487, 90% interval .44-.53. The expected gain over W1 is -.001 to +.007, which is below the public-LB noise. The judge's primary basis prefers e180n and e180n_env to this arm.
- **Recall is the binding constraint, not the ranker.** Every arm shares W1's pool. 76% of e180 C3 truths are absent, and 75% of those need part coupling, which the edit grammar lacks.
- Not measured: a corrected partition (`guided_sim` moved to spectral), a no-e180 factorized control, a factorization that shares membership features across both blocks; a bidirectional C3 seed-exclusion re-simulation.

