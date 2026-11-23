---
date: 2026-11-22
line: inverse2
arm: s1-p-through-stage-2-pre-registration
status: running
result: pending (registered before any shortlist score)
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
