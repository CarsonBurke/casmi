---
date: 2026-11-20
line: omni-full
arm: an-omni-centred-readout-in-place-of-stage-2
status: legacy
result: omni-centred readout vs stage2_q on stage 2's rows (strict held-out): A1 -.025 mix [-.037,-.014] (C3 +.058, C1 -.074); A4 at board mix (A4h) -.001 vs stage2_q; class weights only slide the C3 vs C1/C2 point; libmatch LLR S2o-lm +.007 [-.001,+.015]
topics: omni, ranker-gbdt, decision-layer-2q, prior-shift
moved_from: ABLATIONS.md line 25247 at b2b89c7b
---
## 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)

**Question (lead).** Can omni become the whole ranker, not a feature beside stage 2? Stage 2's ~.10 over stage 1
comes from nonlinear interactions between channels and the prior (decode: few-parameter fusions lose .06-.10 to the
trees). The test is a learned readout over omni's channels, c2's PMI and prior, and the explicit prior, against
stage 2 + 2q.

**Design.**
- **Rows.** Stage 2's own rows: W1's top-500 of stage 1, all formulas, 1,371,319 rows of 2,749 bench v3 dev
  queries (`anatomy_20261120/s2`, with its exact 141 inputs).
- **Not the full served roster** (`.worktrees/roster`, being built). The question here is replacement on stage
  2's own rows.
- **Learner.** Stage 2's own (`casmi.rank.fit_boosters`: LambdaRank, 600 rounds, PARAMS, non_np_share .22, np/pub
  training pools, e180 scored only), so an arm differs only in its inputs, its interaction constraints, its
  objective or its pools.
- **Folds.** The same five truth-formula folds (crc32) for every arm, the stage-2 refit S2 included. Queries held by
  the series guard or the Enveda confirmation panel (313) are scored, never trained.
- **omni channels.** omni2's guard-clean omni-kin2, scored on every shortlist row. Its total, rho-weighted ll,
  R_cell, R_list, per-spectrum ll max/mean/min, spectra read, and its own prior.
- **c2 channels.** Native q on every row. PMI and prior on the predicted formula's rows only: dc2's reread
  exists on the predicted and truth formulas only (0 of 385,509 other rows), so elsewhere its presence marks the
  truth's formula.
- **Families.** INV (with stage-1-guided generation, which reads it), FWD, OMNI, OMNIP, PMI, C2P, C2Q, LIB,
  FORM (ppm and list shape), PRIOR (catalogue, popularity, NP, generation, and the formula's literature/NP/library
  counts).

**Arms.**
- S2: stage 2's 141 inputs refit.
- S2e: S2 with e180 in training.
- A1: OMNI, OMNIP, PMI, C2P, C2Q, PRIOR, LIB, FORM.
- A2: A1 without c2; the clean arm on the panels.
- A2e: A2 with e180 in training.
- A3: A1 + INV.
- A4: everything.
- A5: A1 without PRIOR and LIB.
- A6: A1 with each tree reading one family.
- A1x: A1 with the rank_xendcg objective.
- A1e: A1 with e180 in training.
- E: OMNI, PMI, FORM. Evidence only, no per-structure offset.
- E+P: A1's inputs with each tree reading either the evidence families or the rest.
- A1-c2p: A1 without c2's prior.
- A1-x*y: A1 with one family pair kept apart.
- SHAP interaction blocks on the truth-minus-top-rival margin of A1 (`interactions.py`).

**Leakage by input.**
- **Dev.**
  - omni-kin2: clean (train_excluded_mols, series guard).
  - Inverse, F, c2 PMI/q: C2/C3 query spectra withheld.
  - c2's prior: structure-trained, with eligible sets covering 1,423 dev keys. A possible structure leak, hence
    A1-c2p.
  - Catalogue and NP features: a selection shortcut on np/pub (public pool is COCONUT/LOTUS; 249/250 np truths
    in COCONUT), none on e180.
  - Stage 1/2 scores: W1's out-of-fold boosters.
- **Held panels.**
  - Inverse, F, c2 and the stage boosters all trained on panel spectra: leaky.
  - omni-kin2 and kin2: clean.
  - Catalogue, library and formula features: clean. Bench's panel prepare withholds the panel's references from
    library and analog search, but the readout's weights come from dev's selection.
  - Only A2/A2e are read there, against kin2 and omni-kin2. The shortlist itself was cut by a leaky stage 1 for
    every scorer alike.

**Predictions (before any read; stage2_q on identical rows).**
- A1 - stage2_q:
  - e180 C2: -.02 to +.01.
  - np/pub C2: -.02 to -.06.
  - C3 cells: +.03 to +.08.
  - Overall: within +-.02.
- A3 - stage2_q: 0 to +.02.
- A4 - stage2_q: +.01 to +.03.
- S2 refit + 2q within .01 of served stage2_q. The formula folds are stricter than W1's query folds.
- **Prior vs evidence, per pool** (A1 - E+P is the value of prior x evidence interaction; E+P - E is the prior's
  additive value):
  - e180: A1 - E+P +.01 to +.04. Stage 2 loses .095 without the prior on e180 C2 while the prior alone reads .023,
    so its prior acts through interaction, as a tie-break among spectrally close rivals. E+P - E is +.02 to +.06.
  - np: A1 - E+P +.03 to +.08. E+P - E +.15 to +.30, the selection shortcut.
  - pub: A1 - E+P +.02 to +.06. E+P - E +.10 to +.25.
  - If e180's A1 - E+P is under +.01 while np/pub's is large, the interaction is selection learning. The served
    design would then be E plus a separately set prior.
- A1-c2p vs A1: within .01 overall. If larger on np/pub C2 than on e180, c2's prior carries memorised structures.
- A6 vs A1: -.03 to -.06 on C2 cells.
- SHAP: the largest off-diagonal block is PRIOR x OMNI on np/pub, and FORM x OMNI on e180.
- Panels (Enveda block 0-128): A2e > omni-kin2 alone > kin2.

**Price.**
- GPU about 6 min: omni-kin2 and kin2 on the all-formula table (about 2.9M instances, 1.5x W1's 1.92M at about
  110 s), plus an omni-kin2 channel rescore of the Enveda panel (about 1 min). Analytic minimum about 4 min.
- CPU about 0.6-1.0 CPU-h per arm at 5-6 threads (S2's measured refit: about 270 s per fold-parallel round);
  about 15 arms in total, about 3 GiB peak each.

**Pre-registration, follow-up (2026-11-20 evening, before any read of these arms).** Strict HELD_EXCLUDE; bench v3 dev
on stage 2's rows.
- **Training class weights.** Every readout arm so far trains at the recipe's CLASS_MIX (C1 .16 / C2 .45 / C3 .39),
  twice the board budget's C3 share (C1 .22 / C2 .55 / absent .19, renormalised: HIDDEN_MIX).
  - Measured before these fits: A4 (stage 2 + omni + c2) is -.020 vs stage2_q at a C3 share of .10, breaks even
    near .30 and is +.011 at .40. Its C3 gain is bought with C1/C2 at the share it trained at.
  - Twins at HIDDEN_MIX: A4h, S2oh, A1h, S2h.
  - Prediction vs the CLASS_MIX twins at HIDDEN_MIX: C1 and C2 losses shrink by .01-.03, the C3 gain shrinks by
    .02-.04, and the mix improves by +.005 to +.015.
  - S2h vs S2 changes less (within ±.005): stage 2's inputs carry less class-specific signal to trade.
  - The worst case over C3 shares .10-.40 improves for A4h.
- **libmatch's reader LLR in place of stage 2's lib_* features** (family LM, fitted on the np-series lists only):
  - S2-lm vs S2 and S2o-lm vs S2o: within ±.005 overall. C1 +.00 to +.02, from calibrated per-condition reading;
    C2 -.00 to -.01.
  - A2-lm vs A2 on the clean Enveda block: within ±.01. Its truths are unreferenced under the served condition, so
    the LLR only demotes referenced rivals.

**Reads of the follow-up (strict HELD_EXCLUDE; bench v3 dev, stage 2's rows; paired stratified bootstrap, 2,000 draws;
mix = C1 .22 / C2 .55 / C3 .19, renormalised; `data/tmp/omnifull_20261120/pairread.py`).**

| pair | C1 | C2 | C3 | mix |
|---|---|---|---|---|
| A4h - A4 | +.039 [+.017,+.062] | +.029 [+.022,+.036] | -.082 [-.094,-.070] | +.009 [+.003,+.016] |
| S2oh - S2o | +.020 [+.007,+.035] | +.010 [+.004,+.015] | -.061 [-.070,-.052] | -.002 [-.007,+.003] |
| S2h - S2 | +.019 [+.003,+.037] | +.014 [+.008,+.021] | -.060 [-.069,-.052] | +.000 [-.005,+.006] |
| A1h - A1 (guided fix) | +.039 [+.016,+.063] | +.028 [+.022,+.036] | -.072 [-.083,-.061] | +.011 [+.004,+.018] |
| A4h - stage2_q | -.014 [-.044,+.016] | +.008 [-.001,+.018] | -.011 [-.022,+.001] | -.001 [-.009,+.009] |
| S2oh - stage2_q | +.009 [-.016,+.035] | +.016 [+.009,+.024] | -.043 [-.053,-.034] | +.003 [-.005,+.011] |
| S2-lm - S2 | +.004 [-.018,+.026] | -.002 [-.007,+.003] | -.000 [-.004,+.004] | -.000 [-.006,+.005] |
| S2o-lm - S2o | +.014 [+.001,+.027] | -.003 [-.007,+.001] | +.003 [-.001,+.007] | +.002 [-.002,+.006] |
| S2o-lm - stage2_q | +.002 [-.027,+.030] | +.003 [-.004,+.011] | +.021 [+.012,+.030] | +.007 [-.001,+.015] |
| A1 - stage2_q (guided fix) | -.074 [-.113,-.037] | -.035 [-.047,-.022] | +.058 [+.043,+.073] | -.025 [-.037,-.014] |
| A2 - stage2_q (guided fix) | -.022 [-.054,+.008] | -.011 [-.020,-.001] | -.005 [-.016,+.007] | -.012 [-.022,-.003] |

- Against the pre-registration:
  - The mix moved as predicted for A4h (+.009) and A1h (+.011). S2h stayed within ±.005.
  - The class trade was larger than predicted. The C3 gain did not shrink by .02-.04; it vanished. A4h - A4 C3 is -.082, and stage 2 traded as much as the omni arms (S2h - S2 C3 -.060), not less.
  - Diagnosis: the training class weight sets one global C3-vs-C1/C2 operating point. Every readout, with or without omni, slides along it at nearly zero net mix. None of A4's C3 gain was evidence-driven: at the board's shares A4h reads -.001 against stage2_q.
- libmatch's LLR: as predicted. S2o-lm erases S2o's C1 cost (+.014 [+.001,+.027]) and is the best readout against stage2_q (+.007 [-.001,+.015]). It is not shipped: kaggle's kernel has no libmatch reader, and kaggle ships S2o.

