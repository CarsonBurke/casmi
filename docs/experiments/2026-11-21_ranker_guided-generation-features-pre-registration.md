---
date: 2026-11-21
line: ranker
arm: guided-generation-features-pre-registration
status: legacy
result: pre-registration only: drop guided route features (noguide arms) to test dev seeding leakage; truth guided .89 vs rival .62 on np C2; read in ...guided-route-features-dropped-result... and ...-at-strong-fit-result...
topics: ranker-gbdt, shortcut-leakage, generation
moved_from: ABLATIONS.md line 28794 at b2b89c7b
---
### 2026-11-21 · ranker: guided-generation features (lead's priority arm) · pre-registration

The lead's concern: dev's guided generation is seeded by ranked_v3_frag_hn_nosid, whose folds are by query, so
congeners sit across folds. Its route counts may encode dev's stage-1 accuracy, which may not transfer.

**Measured before any fit.** Truth vs rival rows, mean over rows, `X_full`:

| pool / class | guided (truth / rival) | guided_routes | n_routes |
|---|---|---|---|
| np C1 | .84 / .55 | 4.2 / .88 | 3.5 / .89 |
| np C2 | .89 / .62 | 3.8 / 1.00 | 4.9 / 1.17 |
| np C3 | .92 / .57 | 4.6 / .93 | 3.2 / 1.42 |
| pub C2 | .80 / .57 | 2.8 / .83 | 3.8 / 1.01 |
| pub C3 | .89 / .54 | 3.3 / .80 | 2.6 / 1.11 |
| e180 C2 | .26 / .41 | .48 / .53 | 0 / .28 |
| e180 C3 | 1.00 / .41 | 1.73 / .53 | 0 / .22 |

On np/pub, routes separate truths from rivals 3-5×. On e180 C2 they point the other way. This is a candidate
mechanism for the frontier above: more fit leans harder on routes, which helps dev and hurts e180 C2.

**Arms** (families: `fam`, read against `inc`@600 / `fam`@600 / `fam-m1` per population):
- `inc-noguide`: the incumbent (sum-1, formula folds, 600 rounds) without `guided_routes`, `n_routes`, `guided_sim`.
- `fam-noguide`: the same on family folds.
- `fam-noguide6`: family folds without all six guided traces (adding `guided`, `guided_kind`,
  `log_guided_seed_literature`).
- `m1-noguide`: mean 1, family folds, 1,500 rounds, without the three. It tests the mechanism at the fit strength
  where e180 C2 lost.

**Predictions:**
- (a) `inc-noguide` vs `inc`@600: np·member and pub·member −.01 to −.05; np·non and pub·non −.03 to −.12 (C3 truths
  are 89-92% guided with the most routes); e180 C2 −.005 to +.02; e180 C3 within ±.01, because the `guided` flag is
  kept.
- (b) The loss from dropping is the same on family and formula folds within ±.01 per population. The leak is upstream
  of stage 2's folds; both fold schemes share the same seeding.
- (c) `fam-noguide6`: like (a) on np/pub, plus an e180 C3 loss of −.02 to −.08 (e180 C3 truths are 100% guided).
- (d) `m1-noguide` vs `fam-m1`, at matched rounds: e180 C2 recovers at least half of `fam-m1`'s loss against `inc`
  (−.014 at 200, −.030 at 1,000). np/pub keep at least half of `fam-m1`'s gains. If (d) holds, the frontier was
  partly the route features.

