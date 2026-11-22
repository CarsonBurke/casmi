---
date: 2026-11-21
line: ranker
arm: e180-in-training-amendment
status: legacy
result: unknown
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 29074 at b2b89c7b
---
### 2026-11-21 · ranker: e180 in training · amendment (lead, 2654bacc)

Enveda-180 is allowed data, and every shipped model is refit on all allowed data (6c77cb7). From here:
- Development fits train on np, pub and e180. e180 is read strictly out of fold by family.
- The guard (e180 C2 ≥ −.010, no population below −.015) reads against `e-inc`: the incumbent recipe on family folds
  with e180 in training.
- The held-out-e180 reads stay as the transfer diagnostic, not a gate. Against `inc`@600, `show` prints them as
  TRANSFER lines.

**Folds.** `arm_folds` balances family folds over the queries an arm trains on, per pool when e180 is in.
- The lab's stored `fold_family` balanced np and pub only, and left 985 of e180's 1,000 queries in folds 1 and 3.
- The new assignment gives 36/36/36/35/36 trained np, 227/227/226/227/227 pub and 123/123/123/123/122 e180 queries.
  No family is split.
- With one stratum the assignment is unchanged (asserted against the stored folds, seeds 0 and 7).
- A formula-fold arm cannot train on e180 (asserted).

**`m1-e180` was out of fold by family**, so its e180 numbers count as OOF. But its folds were the unbalanced ones:
each e180 query was scored by a model that had seen about half of e180, or all of it, depending on the fold. It is
refitted as `e-m1` on the balanced folds.

**np·non −.015**, correcting my earlier report:
- That figure was `m1-e180` against `fam-m1`, its own recipe without e180, at 1,000 rounds: −.015 [−.046, +.019],
  n 97, and −.032 [−.064, +.003] at 1,500.
- The single-seed delta SD there is about .010. So −.015 is within 1.5 delta-SD of 0 and of −.03 alike, and the
  query bootstrap, ±.03, dominates the seed term.
- Against `inc`@600, the guard's reference then, `m1-e180`'s np·non is +.155 to +.176 at every rung. So it was never
  a guard question.
- Under the amendment, the gate read is `e-m1` against `e-inc`.

**Queue (lead's order: guided first, in both setups):**
1. Held-out: `fam-noguide`, `fam-noguide6`, `m1-noguide`.
2. e180 in training: `e-inc`, `e-noguide`, `e-noguide6`, `e-m1`, `e-m1-noguide`, then `e-inc-s1`, `e-inc-s2`, the
   setup's own seed SD.
3. Then `fam-m1-serial`, its seeds, and tier 2.

Predictions:
- `e-inc` against `inc`, on np/pub: within ±2 single-seed delta-SD. e180 is a new pool of 614 trained queries at
  weight 1, and class totals are kept, so np/pub weights shrink by about a quarter. On e180 OOF C2: +.005 to +.015.
- `e-noguide` against `e-inc`: the held-out pattern repeats on np/pub (np·non and pub·non −.02 to −.04). On e180 C2:
  within ±.005.
- Route features carry no e180 signal, so training on e180 neither hides nor needs them there. If e180 C2 instead
  rises with the drop, the routes were hurting e180 even when trained on.

