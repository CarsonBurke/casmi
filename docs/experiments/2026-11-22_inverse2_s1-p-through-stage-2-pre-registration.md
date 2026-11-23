---
date: 2026-11-22
line: inverse2
arm: s1-p-through-stage-2-pre-registration
status: completed
result: negative. S1-P fails the stage-2 hold (boardw -.006 at @300, np/C1 unit -.025); null without provenance (boardw +.0015) and on obscure truths. Its np gain is redundant with stage 2's spectral evidence; v7's inverse stays
topics: domain-token, inverse, ranker-gbdt, release, kaggle-serving
parent: 2026-11-22: inverse2, S1 domain decoupling (docs/experiments/2026-11-22_inverse2_s1-domain-decoupling-pre-registration.md)
---
### S1-P through stage 2: the token-free inverse in place of the served one · registered before any shortlist score

**Question** (the lead, after the S1 read): does S1-P's np gain survive stage 2? The read is against S1-A and against
f844f216 served qtof, with the e180 C2 bar at -.010. Kaggle asked for the boosters refit on S1-P's columns.

**What stage 2 reads today.** v7 is `e-m1:mk@300`: the lab's e180-in-training recipe on omni-full's anb_mk table. Its
inverse columns are W1's v3_frag (`runs/inverse/v3_frag`, served under each spectrum's own token). They are not
f844f216's: v7's overlay names v3_frag, and f844f216's config does not load in v7's frozen `InverseConfig`
(`domain_dropout`, `fragment_alternatives` and `serve_domain` are missing). So the incumbent's native columns are
v3_frag's, and f844f216 and S1-A enter as arms like S1-P.

**Prior from the token swap.** The token swap mostly washed out in stage 2. Alone, inv_mean's qtof swap on dev np
gains +.138 (kaggle 22716). Through stage 2 on CPU (omni-full, 71fe2bc0), e-m1:mk-tq-rep against e-m1:mk is boardw
-.001 at @300. Stage 2 has other channels that already read np chemistry, and it was fit on the token's columns.
I therefore expect a much smaller stage-2 gain than S1-P's standalone one.

**Run.**
- GPU (`scripts/inverse2/s1stage2/score.py`, one job): S1-P, S1-A and f844f216 score S2o-nbL's 1,371,319 shortlist
  rows (2,749 bench v3 dev queries), producing the six stage-2 inverse columns. S1-A and f844f216 are scored under
  own and qtof in one pass. S1-P has no token, so it is scored once.
  - Cost: kaggle's five-domain v3_frag pass took 215 s, so about 2-3 min per model, 8-12 min with loads and
    compiles.
  - Declared: host 16 G, VRAM 18 G (the S1 read peaked at 16.3 G).
  - Strictness: all three models are trained on the training split, less exclusions that contain the split's own,
    so dev's C2/C3 structures and C1 query spectra are held out, as they are for v3_frag.
- CPU (`components.py`): builds the components and the standalone inv_mean-alone read.
  - Components: `self` (the stored columns), s1-p, s1-a, f844 (each under its own conditioning), and s1-a-rep and
    f844-rep (qtof on the 1,250 timsTOF queries, which are all np and e180, and own elsewhere, as kaggle's `_rep`).
  - Each component becomes a `lab.py variant mk-<arm> --neighbour anb_mk --extra <component> --replace`.
  - Then an `e-m1` fit runs on mk-s1p, mk-s1a, mk-f844rep and mk-f844: 1,500 rounds on CPU, about 16 min each
    (e-m1:mk-tq-rep's 972 s), deterministic. The read is at @300 (v7's rung) and @1500.
- **Half-swap guard:** variant mk-self (the stored columns replaced by themselves) must reproduce mk's X_full,
  X_train and X_aug bit for bit before any fit is read. This is the cross-commit failure that withdrew a tq-rep read.

**Predictions.**

Standalone (inv_mean alone, best-of-spellings RR@25, 90% family intervals; v3_frag own np .065, e180 .249, pub .171):

| contrast | np | e180 | pub |
|---|---|---|---|
| S1-P - v3_frag own | +.10 [+.05, +.15] | -.01 [-.05, +.03] | .00 [-.02, +.02] |
| S1-P - S1-A own | +.09 [+.05, +.13] | .00 [-.02, +.02] | .00 [-.01, +.01] |
| S1-P - f844 rep | -.03 [-.07, +.02] | +.10 [+.07, +.13] | .00 [-.01, +.01] |

Stage 2 (e-m1 +2q best-of, family bootstrap 95%, against e-m1:mk at the same rung):

| arm | boardw | np·non | np·member | e180/C2 |
|---|---|---|---|---|
| mk-s1p @300 | +.005 [-.010, +.020] | +.02 | +.01 | -.003 |
| mk-s1a @300 | .000 [-.012, +.012] | .00 | .00 | .000 |
| mk-f844rep @300 | +.003 [-.012, +.018] | +.02 | +.01 | -.010 |

- S1-P against S1-A's arm: boardw +.005, np +.01 to +.02, e180 C2 within ±.005.
- S1-P against f844rep's arm: boardw ±.010, e180 C2 +.005 to +.010.
- P(S1-P's e180 C2 against e-m1:mk at or above -.010) = .8.

**Decision.** S1-P holds through stage 2 if its @300 arm against e-m1:mk@300 meets all three:
- e180/C2 at or above -.010;
- no population or pool x class unit below -.015 (the lab's GUARD_ANY);
- boardw at or above -.005.

A boardw gain is not required. S1-P's case is that it removes a token whose board-side value is unknown: the hidden
spectra are timsTOF, and dev np is timsTOF too. A stage-2 tie that holds e180 is what it must show. If S1-P holds,
the checkpoint, the refit e-m1:mk-s1p boosters (the release fit, on all trainable queries, `release` in lab.py) and
the serving cost go to kaggle. If it fails, S1-P stays a research result and v7's inverse stays.

**Not in this read:** stage 1 and ranker_g also read the inverse (kaggle's first ask). Their refit is bench's W1 chain
(`scripts/bench/refit_*`), a separate and larger job. Stage 2 is the cheap test of whether the columns are worth that.

## Amendment (before any read): the stage-1 refit, registered with the full chain started

The lead asked for the full chain in parallel, so the stage-1 refits run now, ahead of their own stage-2 read. Both are
casmi.rank with S1-P's guided-pool scores in place of inv_v3_frag. Every other input and argument is v7's chain
(data/tmp/guided/chain.sh RANKARGS): [A] on the unguided pool, [F] on the guided one. Script:
data/tmp/inverse2_20261121/s1refit/refit.sh. Its read is casmi.studies.validation against v7's own stage-1 rankings
(data/eval_v2{,g}/ranked_v3_frag_hn_nosid.parquet).

Predictions, S1-P's refit minus v3_frag's, out of fold. The standalone read (np +.083 RR@25, e180 -.008, pub -.012)
is diluted by the priors and analogs that carry stage 1:
- headline (validation's rank_score diff): +.005 [-.010, +.020];
- np C2 mrr: +.02 [-.01, +.05];
- e180 C2 mrr: -.005 [-.020, +.010];
- pub C2 mrr: -.005 [-.015, +.005].

A refit noise floor of about .02 applies to every cell (bench), so only a cell beyond it counts. The shortlist and
stage-2 rebuild on [F]'s ranking (the chain_sf precedent) goes ahead only if np C2 mrr is at or above +.01 and e180 C2
is at or above -.015. CPU hours for each step are measured (/usr/bin/time) and recorded with the read.

## Amendment (before these reads): the lead's two cuts after the failed hold

The registered read failed the hold rule (results in the next section, to be written). The lead's hypothesis is
that dev np is solved from provenance (shortcut audit item 1: np/C2 provenance-only .909, 0% of np C2 truths in
popularity bin 0 against 59% of the reference). Under that hypothesis, a spectral column can add nothing on dev np,
whatever it would add on the board's obscure NPs. Two cuts, both on CPU:

1. **Arm e-m1-noprov** (lab.py): e-m1 with the audit's provenance family dropped. That is 45 features: origin,
   catalogue/popularity and list shape. 139 inverse, forward, library-similarity, omni and analog features remain.
   It runs to 600 rounds, read @300 and @600. It is fitted on three variants: mk (v3_frag), mk-s1p and mk-s1a. This
   arm was never selected on any inverse's columns, so its S1-A - v3_frag contrast also prices the selection bias in
   the -.006 every swap paid under e-m1.
2. **The current arm (e-m1@300), restricted** to queries whose truth is in popularity bins 0-1 (report.POPULARITY_EDGES:
   prior_score < 4.5), by pool x class, and to np queries whose truth is not a COCONUT/LOTUS member (np·non, which is
   np/C3 in this panel). A per-query bootstrap by family; n is reported, because np has few queries there.

Predictions (S1-P minus v3_frag columns, +2q, 90% intervals):
- noprov @300: np/C2 +.03 [.00, +.07]; np/C3 +.03 [-.01, +.07]; pub/C2 .00 [-.015, +.015]; e180/C2 -.005
  [-.015, +.005]; boardw +.015 [.000, +.035]. The noprov base itself sits far below e-m1 on np (np/C2 ~.75).
- Selection bias: noprov S1-A - v3_frag boardw -.002 [-.010, +.006]. Under e-m1 it was -.006. If the noprov
  contrast is near 0, about .004 of the -.006 is the e-m1 arm being tuned to v3_frag's columns.
- Restricted e-m1@300, popularity bins 0-1: np +.01 [-.03, +.05] (n small); pub +.005 [-.01, +.02].

The lead's decision rule (casmi-ce): if S1-P's gain shows in cut 1 or cut 2, dev cannot price it, and the board
probe judges S1-P (it takes the T4 slot). If both are null, the gain is redundant with features the board also has,
and C takes the slot. Operationally, "shows" means np (C2 or C3) at or above +.02 with its 90% interval above 0, in
either cut, and e180/C2 at or above -.010.


## Results

Every arm is e-m1 (lab.py, family folds, mean-1 weights, e180 in training) on its variant. Each variant is v7's
stage-2 matrix with the inverse's six columns and their contexts replaced by `--replace`. The mk-self placebo
(v3_frag's own stored columns through the same path) gives bit-equal X_full, X_train and X_aug. Read: lab.py
`read`, +2q, family bootstrap 90%. Logs are in data/tmp/inverse2_20261121/s1stage2/read*.log.

**The registered read: S1-P fails the hold.** S1-P minus e-m1:mk at @300 (+2q):

| cell | S1-P | S1-A | f844rep | f844 |
|---|---|---|---|---|
| boardw | -.0059 [-.0177, +.0041] | -.0061 [-.0114, -.0007] | -.0175 | -.0073 |
| np/C1 (40) | -.025 | .000 | -.038 | -.029 |
| np/C2 (113) | +.002 | +.002 | -.013 | -.010 |
| np/C3 (97) | +.010 [-.021, +.041] | -.009 | -.013 | -.019 |
| pub/C2 (779) | +.001 | -.011 | -.003 | -.008 |
| e180/C2 (536) | -.002 | -.000 | +.001 | +.006 |

Against the three conditions: e180/C2 passes (-.002). The unit guard fails (np/C1 -.025, below -.015). boardw fails
(-.0059, against a floor of -.005). The lead's ship bar (boardw +.010) is far off. Prediction: boardw +.005
[-.010, +.020] came in at -.006, inside its interval but below the point. S1-P against S1-A's arm: boardw +.0002,
with pub/C2 +.012 [+.003, +.022]. S1-P against f844rep: boardw +.012 [-.000, +.026]. At @1500 S1-P gives boardw
+.002 and np/C3 +.051 [+.012, +.095], but e180/C2 -.006 (not the registered round).

Fit cost: one e-m1 arm is ~21 min wall and 1.5 CPU-h (5,535 CPU-s, f844's fit), with peak memory 3.8 GB.

**Why it washes out (headroom.py, headroom.json).**
- S1-P beats v3_frag standalone on 44 of 113 np/C2 queries. On those 44, e-m1:mk already has RR .9545, and S1-P's
  stage-2 delta there is .000 at both @300 and @1500.
- The per-query correlation between standalone and stage-2 deltas is -.01 on np/C2. In the other cells the
  transfer slope is about .05: stage 2 passes on ~5% of a standalone delta.

**The lead's cut 2 (obscure truths, popularity bins 0-1).** It cannot price np/C2: only 2 of its 113 truths are in
bins 0-1 (108 are in bin 3). All np/C3 truths are in bin 0.
- @300: np/C3 +.010 [-.017, +.038], null. Obscure pub/C2 bin 0 (n=140) -.025 [-.047, -.002], a loss.
- @1500: np/C3 +.052 [+.017, +.089], but at an unregistered round.
- Prediction (np +.01, pub +.005): np came in at +.010; pub came in below its interval for bin 0 (registered on
  bins 0-1: -.012 [-.026, +.000], at its lower edge).

**The lead's cut 1 (e-m1-noprov, 45 provenance features dropped).** S1-P minus v3_frag columns:
- @300: boardw +.0015 [-.014, +.016]; np/C2 +.001 [-.024, +.026]; np/C3 -.018 [-.058, +.022]; e180/C2 +.003.
- @600: boardw -.004; np/C1 -.039 [-.083, -.004]; e180/C2 +.011.

Without provenance the base itself falls (np/C2 .943 to .749, boardw -.146 against e-m1), so there is headroom and
S1-P does not fill it. The predictions (np/C2 +.03 [.00, +.07], boardw +.015) were wrong. They encoded the lead's
hypothesis that provenance masks the spectral gain, and the data reject it.

**Selection bias of the swap cost.** Under noprov, S1-A minus v3_frag is +.0023 [-.015, +.018]; under e-m1 it is
-.0061. The point estimate attributes ~.008 of e-m1's swap cost to the arm being tuned on v3_frag's columns. The
interval cannot pin it.

**Decision.** By the registered rule, S1-P does not hold, and v7's inverse stays. By the lead's rule after the
cuts, both cuts are null, so the gain is redundant with features the board also has, and C takes the T4 slot. S1-P's
standalone np gain (+.083 RR@25 on np113) is redundant with stage 2's spectral evidence: forward, omni, the anb
analogs and library similarity. Popularity is not what carries it. Which of these absorbs it is not attributed (a
few more CPU fits, not run). Stopped as moot: the stage-1 refits [A]/[F] (registered above, never run) and the kaggle
shim's parity check (23286). The shim checkpoint stays on disk (runs/inverse/inverse2-s1-p/kaggle-v7.pt).

**For the next inverse (the bag model):** a standalone gain is not evidence that the model helps. Its read must be
the stage-2 swap (an e-m1:mk-VARIANT arm against e-m1:mk and against mk-s1p), with standalone RR as a diagnostic.
