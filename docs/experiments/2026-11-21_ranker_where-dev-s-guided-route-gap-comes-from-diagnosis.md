---
date: 2026-11-21
line: ranker
arm: where-dev-s-guided-route-gap-comes-from-diagnosis
status: legacy
result: route gap is catalogue density, not sibling leakage (siblings amplify up to 2x in pub; e180 gap -.065 despite 95% top-5 seeding); inc-nosub np·non +.021 not adopted; 8-seed bag-1 SD np·non .0072, np/C2 .0082
topics: ranker-gbdt, shortcut-leakage, generation, eval-protocol
moved_from: ABLATIONS.md line 28975 at b2b89c7b
---
### 2026-11-21 · ranker: where dev's guided-route gap comes from · diagnosis (lead's sibling check)

The lead framed the dev truth-vs-rival gap in guided routes as seeding leakage: the seeding stage 1
(`ranked_v3_frag_hn_nosid`) uses query folds, so a family member sits in another fold. Three reads say it is mostly
something else. Script: `diag/sibling_seed.py`. Fold map: `rank.query_folds(2749, 5, 0)`. Families: formula, or
Morgan Tanimoto ≥ .7.

1. **Siblings amplify the gap; they don't create it.** Mean per-query truth − rival guided routes, split by whether
   the family has a trained member in another seeding fold:

   | population | no sibling (n, gap) | sibling (n, gap) |
   |---|---|---|
   | np C2 | 72, 3.87 | 41, 4.32 |
   | pub C2 | 555, 1.64 | 214, 3.07 |
   | pub C3 | 299, 2.22 | 136, 3.42 |
   | e180 C2 | 507, −.07 | 10, 1.0 |

   The truth's stage-1 top-5 rate is not higher with a sibling: pub C2 .82 with, .89 without.
2. **e180's stage-1 seeding is at least as good as dev's.** The truth is in the stage-1 top 5 (the guided
   references) for 493 of 517 e180 C2 queries (95%), against 668 of 769 on pub C2 (87%). Yet the e180 C2 routes gap
   among those 493 is −.065, against +2.2 on pub C2 and +4.3 on np C2. The references are right, and the truth still
   gets no extra routes.
3. **`n_routes` does not depend on stage 1.** It counts routes from the NP-seeded generator
   (`casmi.generate.pipeline`: COCONUT/LOTUS seeds one edit from the query mass). It shows the same pattern: np C2 +6.3,
   pub C2 +3.1, e180 C2 −.28.

Diagnosis: the gap measures how many catalogue relatives a truth has one edit away.
- Dev truths are known catalogue compounds with dense neighbourhoods. e180 truths are not.
- This is a population difference between dev's truths and serving-like truths, not an artifact of stage 1's folds.
- Seeding leakage adds to it in pub, up to about 2×, but cannot explain e180's reversal.
- The same holds for the base generator, which has no stage 1 in it.

Consequence for the regeneration the lead asked to be priced:
- Family-OOF seeding would remove the sibling amplification.
- It would leave the density gap, and leave `n_routes` unchanged.
- The stage-2 fix is the one these features need anyway: arms that drop or constrain them (`*-noguide*`, queued),
  or training weights matched to serving's obscurity.

Caveats:
- Looser analogues than the family definition could still leak.
- e180's high top-5 rate means its stage-1 is confident. It does not show that e180's stage-1 was fitted the same
  way; I assumed the fold map rather than reading it from the run.

**Result, `inc-nosub`, and serial refits.** e180 was logged as "noise-fix decision".
- `inc-serial` reproduces `inc` bit for bit (max |Δ| 0 over every rung). The concurrent booster creation that
  aborted m1-l2_10 did not alter the fits that finished.
- `inc-nosub` against the incumbent's three-seed mean, +2q best-of, 600 rounds:

  | population | Δ [95% family CI] | z (seed SD) |
  |---|---|---|
  | np·non | +.021 [+.005, +.040] | +13 |
  | pub·non | +.005 [−.003, +.012] | +3.3 |
  | np·member | −.009 [−.026, +.007] | −1.0 |
  | pub·member | −.003 [−.009, +.002] | −1.6 |
  | e180 C2 | −.006 [−.013, +.001] | −2.2 |
  | e180·non | −.0035 | −3.2 |

  At 200 rounds every population is within ±.005 except pub/C1 (+.012) and np/C1 (−.009).
- So it fails the pre-registered "level within ±2 seed SD". Subsampling isn't only noise: removing it changes the
  trade, more C3/non-member and less e180 and members, with growing fit like the λ/rounds frontier.
- The seed SDs have 2 df, so the z values are rough, but the np·non interval excludes 0. nosub is not adopted as the
  lab's base.
- Per the rule, reads go to seed bags. The bag-k SDs come from `inc-s3`…`s7` (running).

**How arms are read from here: screen, then confirm on bags.** Pre-registered before the bag SDs are in.
- Every arm is fitted once (seed 0) and read against `inc`@R as now. Each population's delta sits beside the
  single-seed delta SD, √2 × the incumbent's seed SD at that rung.
- An arm is settled on the screen if, on every population the guard or the decision reads, the bar lies more than 2
  delta-SDs from its point estimate. A clear fail ends it, and so does a clear miss of the selection bar.
- Arms whose verdict lies within 2 delta-SD of a bar get seeds 1-3. Their bag-4, against `inc`'s bag-4
  (`inc&inc-s1&inc-s2&inc-s3`), is the read that counts, with the bag-4 SD beside it.
- So bags are spent where noise can change a decision, not on every arm.
- Shortlisted candidates are always read as bag-4. The release recipe is then a bag-4 if bag-4 beats bag-1 by more
  than its SD on the populations that matter. Otherwise it is one model.

**Result, eight seeds.** `inc` plus `inc-s1`…`s7`. File: `bag_noise_inc.json`. e180 was logged as "seed-bag noise".
SD of mean RR (+2q best-of) at 600 rounds; bag-k SDs come from disjoint seed groups:

| population | bag-1 (7 df) | bag-2 (3 df) | bag-4 (1 df) | bag-8 − bag-1 level |
|---|---:|---:|---:|---:|
| np·member | .0059 | .0024 | .0008 | +.0026 |
| np·non | .0072 | .0082 | .0099 | −.0017 |
| pub·member | .0016 | .0012 | .0011 | −.0004 |
| pub·non | .0020 | .0021 | .0018 | −.0018 |
| e180·non | .0006 | .0007 | .0009 | .0000 |
| np/C2 | .0082 | .0032 | .0007 | +.0035 |
| e180/C2 | .0017 | .0014 | .0004 | +.0009 |

- The 3-seed SDs above had 2 df and were rough. np·member .0089 is now .0059, and np·non .0016 is now .0072.
- Material at 600 rounds: np·member, np·non, np/C2 and pub·non. pub·member and e180/C2 sit at the bar.
- Bagging shrinks the SD on the member populations, roughly as 1/√k. It does not shrink it on the non-member, C3
  populations, where bag-2 and bag-4 SDs match bag-1.
  - With 1-3 df each, those estimates can't separate 1/√k from no reduction.
  - If it holds, C3's variation would not be seed-to-seed averaging noise but a few queries that flip under any
    perturbation. A bag doesn't settle those; only more queries do.
- Bag-8's level is within ±.0035 of the single-seed mean everywhere. Bagging is variance reduction, not a gain.
- The screen-then-confirm rule stands, with single-seed delta SDs of √2 × bag-1: np·non .010, np/C2 .012,
  np·member .008, pub·non .0028, e180/C2 .0024.

