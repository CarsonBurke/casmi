---
date: 2026-11-21
line: omni-full
arm: c2-aware-analogue-read-results
status: completed
result: withholding a candidate's own structure from analogue features (S2o-nb vs S2o-lm, +2q): np C2 +.039 [+.015,+.067], np C1 -.042, mix +.0035; S2o-nbL (LIB kept) np C1 .000, mix +.0047 [-.0001,+.0095]
topics: analogs, library-matching, shortcut-leakage
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25907 at b2b89c7b
---
### 2026-11-21 · omni-full: C2-aware analogue read · results

Regime: strict HELD_EXCLUDE, bench v3 dev, readout recipe, out of fold over formula folds. Every read is +2q (raw agrees in sign). Scripts in `data/tmp/omnifull_20261120/`: `ana_nb.py` (features), `arm_read.py` (`nb_read.json`, `nbL_read.json`), `nb_mech.py` (`nb_mech.log`, `nbL_mech.log`), `nb_pub.py`. Mix = C1 .22 / C2 .55 / C3 .19, renormalised.

**Build check.**
- Before withholding, `analog_features` reproduces the served ana_* exactly (max |diff| 0, nulls identical).
- Withholding changes ana_max on 1,031 of 1,371,319 rows in 671 queries. About 1,138 rows are one of their query's analogues; the rest are analogues that do not set the max.
- No C2/C3 truth row self-matches. The search already withholds their structure.
- A red-team review (subagent) found two defects in the first build, both fixed before the reads below:
  - (a) anb_s1 dropped to the second analogue's similarity only on the row that is the top analogue, which marks a measured candidate. ana_s1 is now the query's for every row.
  - (b) S2o-nbc's "C1-only" feature, ana_self × P(R | q), was void. A per-query positive factor keeps the within-query rank and the nonzero flag, and its boosters split exactly there (threshold 1e-35, pct .49-.50). It is replaced by a single separately set weight, `prior_fusion` with col:ana_self_r, fitted out of fold.
- The first fits (anb v0) are kept under `readout/omni-kin2/v0_anb/`.

| RR (+2q) | np C1 (40) | np C2 (113) | np C3 | e180 C2 (536) | e180 C3 | pub C1 (136) | pub C2 (779) | pub C3 | mix |
|---|---|---|---|---|---|---|---|---|---|
| S2o-lm | .958 | .891 | .575 | .881 | .189 | .788 | .762 | .419 | |
| S2o-nb − S2o-lm | −.042 [−.096, .000] | +.039 [+.015, +.067] | +.001 | +.009 [+.003, +.016] | +.007 | −.012 [−.039, +.014] | +.012 [+.005, +.019] | −.001 | +.0035 [−.0028, +.0092] |
| S2o-nbs − S2o-lm | −.042 | .000 | +.006 | +.003 | +.005 | −.015 | +.008 | −.003 | −.0016 [−.0074, +.0039] |
| S2o-nb~ana_self_r − S2o-lm | −.042 | +.033 | +.001 | +.009 | +.007 | −.008 | +.011 | −.001 | +.0037 [−.0025, +.0092] |
| S2o | .954 | .885 | .569 | .879 | .186 | .771 | .770 | .417 | |
| S2o-nbL − S2o | .000 | +.026 [+.007, +.050] | +.024 | +.010 [+.004, +.017] | +.007 | −.009 [−.033, +.011] | +.008 [+.001, +.015] | −.003 | +.0047 [−.0001, +.0095] |

- S2o-nbL is S2o with ANA → ANB and LIB kept. It is the twin kaggle can ship: S2o reads LIB, not libmatch's reader.
- Fused weights (standardised; the score's weight is 1.92):
  - ana_self_r, the gated excess: λ +.001 to +.005 per fold.
  - ana_self, ungated: λ −.004 to −.010.

**Mechanism.** On the same queries for every arm: C2 queries split by whether S2o-lm's (or S2o's) best non-truth row has a library reference.

| failure rate with a library rival | np C2 (35) | e180 C2 (66) | pub C2 (193) |
|---|---|---|---|
| S2o-lm | .343 [.20, .49] | .258 [.15, .36] | .539 [.47, .61] |
| S2o-nb | .200 [.09, .34] | .152 [.08, .24] | .482 [.41, .55] |
| S2o-nbs | .371 | .227 | .477 |
| S2o-nb~ana_self_r | .229 | .152 | .487 |
| S2o / S2o-nbL | .382 / .294 | .278 / .153 | .508 / .470 |

Failure rate without a library rival: np .103 → .064 under S2o-nb, e180 .113 → .109, pub .257 → .247.

The analogue channel's familiarity bias (share of queries where it prefers S2o-lm's best non-truth row over the truth, library rival vs other):
- np: ana_max .74 vs .28; anb_max .34 vs .27.
- e180: ana_max .82 vs .34; anb_max .26 vs .34.
- pub: ana_max .62 vs .40; anb_max .33 vs .40.

On NP C2 failures with a library rival, the channel prefers the rival in 12/12 cases served and in 5/12 neighbour-only.

**Against the registration.**
- S2o-nb − S2o-lm:
  - np C2 +.039: inside +.02 to +.06 (hit).
  - np C1 −.042: inside −.08 to .00 (hit).
  - e180 C2 +.009: inside .00 to +.03 (hit).
  - pub C1 −.012 and pub C2 +.012: both inside (hit).
  - C3 within ±.01: e180 C3 +.007, the rest ±.001 (hit).
- np C2 library-rival failure rate .200: inside .18-.28 (hit).
- Analogue-channel preference on those failures 5/12 = .42: at most .60 (hit). Familiarity gap under .15 on both pools: np .07, e180 −.08 (hit).
- S2o-nbs:
  - np C2 .000: inside .00 to +.03, but I predicted half of S2o-nb's gain and it kept none (miss).
  - np C1 −.042: outside −.02 to +.02 (miss). Given the excess as a free feature, the ranker relearned the C2 bias in full and did not win back C1.
- Addendum (S2o-nbc, replaced by the fused ana_self_r):
  - np C2 +.033: inside +.02 to +.04 (hit).
  - np C1 −.042: outside −.02 to +.01 (miss).
  - mix +.0037: inside +.003 to +.010 (hit).
- Neither registered failure mode occurred. (a) NP C2 moved. (b) The C1 loss did not outweigh the C2 gain: on NP about 2 C1 queries were lost against about 4.4 C2 queries gained, and the mix is +.0035.

**Reading.**
- The analogue channel's library bias was the self-match. Withholding the candidate's own structure removes it: the familiarity gap goes from .4-.5 to under .1. It also cuts library-rival failures by 40% on NP and Enveda, and lifts NP C2 by .04 and Enveda C2 by .01.
- The excess cannot be handed back as C1 evidence with what we have:
  - As a free feature (nbs), the ranker relearns the bias.
  - As one gated weight (~ana_self_r), the fit sets it to about zero.
  - The gate is fooled on exactly these queries. On NP C2 failures with a library rival, its out-of-fold P(R | q) has median .37 (above .5 in 4/12), against .0003 on other C2 queries. It reads the same reference match that the rival wins on. This is the regime line's identifiability wall again, per candidate.
- The C1 cost of dropping the excess depends on what carries the candidate's own reference:
  - With LM alone (S2o-nb): NP C1 −.042, 2 of 40 queries.
  - With LIB kept (S2o-nbL): NP C1 .000, pub C1 −.009.
  - So S2o-nbL keeps C1 and gains on C2: mix +.0047 [−.0001, +.0095] against S2o.
- On the board, hidden truths are mostly unmeasured and their rivals often measured. That is the population where this fix acts, so I read S2o-nbL as the shippable form. Serving it means `casmi.submit` calls `analog_features(withhold_own=True)`: one argument; the analogue search is unchanged.
- pub's library-rival failures barely move (.539 → .482). On S2o-nb's pub C2 failures with a library rival, the rival is preferred by:
  - c2_q in 92%, against 70% for other rivals;
  - joint_max in 77%;
  - pc_literature in 60%;
  - anb_max in only 46%.
  - c2's q is the next familiarity channel. The anatomy saw the same on NP (c2_pmi .71 vs .48), and it enters through +2q, outside the ranker.
- Caveat (red team): S2o-nb differs from S2o-lm in column order, under feature and bagging fractions of .8. So part of any step of a few thousandths is fit noise, which the query bootstrap does not include. The NP C2 steps (+.026 to +.039) and the library-rival failure rates are larger than that.

**Host cost.** CPU only, 0 GPU, each job in its own capped scope:

| job | CPU-s | peak anon | memory.peak | cap |
|---|---|---|---|---|
| features (ana_nb, two passes) | 78 | 2.54 GB | 6.0 GB, page cache at the cap | 6 GB |
| S2o-nb fit | 1,038 | 3.41 GB | 3.48 GB | 7 GB |
| S2o-nbL fit | 1,054 | 3.49 GB | 3.64 GB | 7 GB |
| S2o-nbs fit | 2,062 | 4.19 GB | 4.27 GB (scope lifetime, after S2o-nbL) | 7 GB |

Reads and fusions: under 5 GB caps, 1-2 min each.

