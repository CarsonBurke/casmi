---
date: 2026-11-21
line: omni-full
arm: s2o-nbl-c2q-c2-s-q-inside-the-ranker-pre
status: legacy
result: pre-registration only: c2 q as a ranker feature (S2o-nbLq) vs S2o-nbL + 2q; predicts board mix -.010 to +.005 (point -.005), pub C2 +.00 to +.02; ship needs board mix >= +.003; read in the results record
topics: decision-layer-2q, neural-ranker
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26518 at b2b89c7b
---
### 2026-11-21 · omni-full: S2o-nbL + C2Q, c2's q inside the ranker · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, readout recipe (LightGBM lambdarank, np + pub training, formula folds, out of fold). The lead asked for this after the c2-familiarity read. c2_q prefers library molecules over close unmeasured relatives, which is right on C1 and wrong on C2. Through + 2q it enters outside the ranker, where nothing can condition it on the candidate being a library row. Inside the ranker it can interact with in_library, LIB and ANB.

**Arms:**
- S2o-nbLq = S2o-nbL + C2Q.
- S2o-nbLh = S2o-nbL under the hidden class mix (C1 .23, C2 .57, C3 .20).
- S2o-nbLqh = S2o-nbLq under the same mix.
- Arms without c2 are read + 2q, as served; arms reading C2Q are read as they are.
- Pairs: S2o-nbLq - S2o-nbL + 2q, and S2o-nbLqh - S2o-nbLh + 2q.

**Known going in:**
- A4 (stage 2 + OMNI + all of c2: OMNIP, PMI, C2P, C2Q) against S2o + 2q: -.015 [-.024, -.006]. Under the hidden mix, A4h - S2oh: -.004 [-.011, +.004].
- So c2 inside the ranker has lost before. Two things differ here: only C2Q enters, without c2's prior and PMI, and ANB replaces ANA.
- e180 is not a training pool. The ranker's use of c2_q is learnt on np/pub, while + 2q's weight is fitted on np/pub queries too.

**Mix definitions:**
- Bench mix: C1 .22 / C2 .55 / C3 .19 over bench's pools.
- Board mix: the same class shares, pools weighted np .43 / pub .43 / e180 .14 within each class (C1 over np/pub). These are kaggle's weights.

**Predictions** (S2o-nbLq - S2o-nbL + 2q):
- pub C2 +.00 to +.02; np C2 -.01 to +.02; np C1 -.03 to .00; pub C1 -.02 to +.01; e180 C2 -.02 to +.01; every C3 within ±.01.
- Board mix -.010 to +.005, point near -.005. My lean is that the ranker underuses c2_q against + 2q's fixed weight, as A4 did, but loses less without c2's prior.
- On pub C2 queries where the base fails against a library rival, the failure rate falls by at least .03.
- Hidden-mix pair: -.005 to +.008.

**Decision rule.** S2o-nbLq or S2o-nbLqh becomes a ship candidate only if three conditions all hold:
- its board-mix delta is at least +.003;
- the interval's lower bound is above -.002;
- np C1 is not below -.02.
Otherwise c2_q stays in + 2q, and the library preference is better handled by a library-conditioned fusion weight (a design for later).

**Price.** Three fits at about 1,300 CPU-s and 3 GB each, run one at a time; one paired read. CPU only.

