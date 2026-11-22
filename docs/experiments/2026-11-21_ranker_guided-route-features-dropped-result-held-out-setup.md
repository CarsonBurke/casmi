---
date: 2026-11-21
line: ranker
arm: guided-route-features-dropped-result-held-out-setup
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 29117 at b2b89c7b
---
### 2026-11-21 · ranker: guided route features dropped · result, held-out setup (`inc-noguide`, `fam-noguide`)

+2q best-of at 600 rounds (sum-1 weights), with the 95% family interval and the single-seed delta SD (√2 × the
eight-seed SD). e180 is held out; that read is the transfer diagnostic. File: `read_noguide_fam_inc.json`.

| population | `inc-noguide` − `inc` | `fam-noguide` − `fam` | delta SD |
|---|---|---|---|
| np·member | −.001 [−.016, +.011] | −.004 [−.012, +.001] | .008 |
| np·non (= np/C3) | −.032 [−.066, +.001] | **−.074 [−.115, −.039]** | .010 |
| pub·member | +.005 [−.002, +.011] | +.005 [−.001, +.010] | .002 |
| pub·non | −.029 [−.042, −.016] | −.018 [−.029, −.006] | .003 |
| pub/C2 | +.005 [−.002, +.012] | +.005 [.000, +.010] | .002 |
| e180 C2 | −.001 [−.009, +.008] | −.004 [−.011, +.004] | .002 |
| e180 C3 | −.001 [−.008, +.005] | −.001 [−.007, +.005] | .002 |

The one-representative bound moves with best-of: it is within .003 everywhere except fam np·non, where it is −.059.

- **The route features work only on C3.**
  - On C1 and C2, in both pools, dropping them changes nothing or helps slightly (pub/C2 +.005, about 2 delta-SD).
  - On C3, dropping them costs −.03 to −.07 on np and −.02 to −.03 on pub. C3 truths are generated products, and
    routes are their provenance.
  - Prediction (a) was wrong on members (predicted −.01 to −.05) and right in size on C3.
- **e180 doesn't move:** −.001 to −.004 on C2 and C3 alike, within noise. That includes e180 C3, where routes do
  separate truths (1.73 against .53).
  - At this fit strength the routes neither help nor hurt e180. The e180 C2 loss on the λ/rounds frontier does not
    run through them at 600 rounds.
  - `m1-noguide` (1,500 rounds, mean 1) tests the strong-fit end.
- **Prediction (b) fails on np C3.** It said the drop would cost the same on family and formula folds within ±.01.
  - Family folds lose −.074 against formula folds' −.032 on np·non, a gap about 3 SD of the difference.
  - pub·non goes the other way: −.018 against −.029.
  - Seeding leakage sits upstream of stage 2's folds, so it can't explain a fold-dependent loss. A stage-2
    explanation: with congeners held out of training, the model on family folds has less spectral memory of the
    series, and leans harder on the route provenance for np's generated truths.
- **Guard line** (transfer, `inc-noguide` against `inc`@600): FAIL. The worst population is np·non at −.032 (delta SD
  .010); e180 C2 is −.001. Under the amendment the gate read is `e-noguide` against `e-inc` (queued).

