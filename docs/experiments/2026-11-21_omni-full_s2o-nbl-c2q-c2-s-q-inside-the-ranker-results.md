---
date: 2026-11-21
line: omni-full
arm: s2o-nbl-c2q-c2-s-q-inside-the-ranker-results
status: completed
result: c2_q inside the ranker (S2o-nbLq minus S2o-nbL +2q): C3 gains (np +.066 [+.022,+.111], pub +.036) but C1/C2 lose (pub C1 -.038, np C2 -.029); board mix -.010 [-.021,+.001], bench mix -.011; ship rule fails, c2_q stays in +2q
topics: decision-layer-2q, neural-ranker, ranker-gbdt
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26552 at b2b89c7b
---
### 2026-11-21 · omni-full: S2o-nbL + C2Q, c2's q inside the ranker · results

Regime: strict HELD_EXCLUDE, bench v3 dev, out of fold over formula folds; arms without c2 read + 2q. Intervals: paired stratified bootstrap, 2,000 draws. Script `data/tmp/omnifull_20261120/nblq_pairs.py`, output `nblq_pairs.json`, log `nblq_pairs.log`.

**S2o-nbLq - (S2o-nbL + 2q):**

| cell | delta | registered | verdict |
|---|---|---|---|
| pub C2 | -.008 [-.020, +.004] | +.00 to +.02 | miss |
| np C2 | -.029 [-.060, -.002] | -.01 to +.02 | miss |
| np C1 | -.033 [-.094, +.021] | -.03 to .00 | miss (just) |
| pub C1 | -.038 [-.070, -.009] | -.02 to +.01 | miss |
| e180 C2 | -.018 [-.031, -.006] | -.02 to +.01 | hit |
| np C3 | +.066 [+.022, +.111] | ±.01 | miss |
| pub C3 | +.036 [+.020, +.053] | ±.01 | miss |
| e180 C3 | +.008 [-.001, +.018] | ±.01 | hit |
| bench mix | -.011 [-.019, -.003] | | |
| board mix | -.010 [-.021, +.001] | -.010 to +.005, point near -.005 | hit at the edge; point missed low |

- Library-rival failure rate on pub C2 (fails, and its own top rival is a library row): .107 for S2o-nbL + 2q, .078 for S2o-nbLq, a fall of .029 against the registered "at least .03" (miss by a rounding margin). np C2 .080 to .062; pub C1 .184 to .147.
- Hidden-mix pair, S2o-nbLqh - (S2o-nbLh + 2q): board mix -.005 [-.014, +.004], at the edge of the registered -.005 to +.008. The cells have the same shape: C1 and C2 below 0 (pub C1 -.029, np C2 -.011, e180 C2 -.010), C3 above (np +.056, pub +.014).
- Not registered, read beside them: S2o-nbLh - (S2o-nbL), both + 2q: board mix -.015 [-.021, -.009]. The hidden mix costs C3 heavily (np C3 -.143, pub C3 -.090) for small C1/C2 gains (pub C2 +.009, e180 C2 +.018).
- **Decision rule: fails.** Neither arm's board-mix delta reaches +.003 (-.010, -.005). c2_q stays in + 2q. S2o-nbL stays the ship candidate as fit.

**Diagnosis** (exploratory, after the read):
- The shape is not "the ranker underuses c2_q", my registered lean. It is a trade. C2Q inside the ranker gains on C3 (np +.066, pub +.036) and loses on C1 and C2, most on C1 (truth in the library).
- Late fusion on top does not undo it. S2o-nbLq + k q against S2o-nbL + 2q: board mix -.006, -.007 and -.021 for k = .5, 1 and 2. C1 and C2 stay below 0 at every k while the C3 gain stays at +.05 to +.11 (`nblq_fused.py`, log `nblq_fused.log`). So C2Q inside the ranker changes how the other features are used, not just q's weight.
- One hypothesis is refuted: that q's missingness became a truth cue learnt on C3. q is missing on 0-0.3% of truths and 1-2% of rivals in every cell, and on queries S2o-nbLq ranks worse, its top rival lacks q in 0-1% of cases, the same as S2o-nbL's (`nblq_miss.py`, log `nblq_miss.log`).
- What fits, untested: the ranker learns to discount q on library rows. c2fam found c2_q's per-row offset tracks library-ness (+.86 on library rows whether c2-exposed or not). Inside the ranker, q can interact with in_library, LIB and ANB, and the C3 queries (truth never a library row, rivals often library rows) reward discounting library rows' q. That would explain:
  - fewer library-rival failures (pub C2 .107 to .078);
  - the C1 loss, where the truth is the library row;
  - C2's net loss: failures move from library rivals to others.
  A per-row check would compare q's SHAP or partial dependence by in_library between S2o-nbLq's boosters.
- What this leaves for the design: the C3 gain is real and large (np C3 +.066 is 19% of the class mix on the board), and late fusion keeps C1/C2. A class-aware combination is the obvious next arm: + 2q for rows the C1/C2 routes favour and the ranker's learnt use for generated-truth rows. The pre-registered alternative, a library-conditioned fusion weight, is the same idea with fewer degrees of freedom. Neither is built here.

**Host cost.**
- S2o-nbLq: 1,010 CPU-s, 3.76 GB peak.
- S2o-nbLh: 2,202 CPU-s, a cumulative 4.39 GB (second arm in the same process).
- S2o-nbLqh, alone: 1,033 CPU-s, 3.82 GB.
- One earlier attempt was OOM-killed at its 5 GB cap. It was the third arm in one process: the scope's peak ratchets per arm (3.76, 4.39, then over 5 GB) because the allocator does not return earlier arms' memory.
- A single refit peaks at 3.84 GB. Measured stage by stage (`memprobe.py`, S2o-nbLq's fit replayed at one boosting round, log `memprobe.log`):
  - candidate table and bench: about 1.0 GB (the table itself is 0.51 GB, 1.37M rows by 69 columns);
  - the gathered float32 training matrix: about 0.8 GB (about 1.1M rows by 190 features), plus the C1 copies;
  - each fold's training rows, concatenated as a fresh copy before binning: about 0.7 GB, transient;
  - the five binned fold datasets, about 0.17 GB each (one byte per cell), all held at once because `rank.fit_boosters` trains the folds concurrently: about 0.85 GB.
  The feature matrix itself is under 1 GB, as expected. The peak is that matrix plus a fold copy plus all five binned datasets at once, on a 1 GB base. Building each fold's dataset from shared bins (LightGBM `Dataset.subset`) instead of a concatenated copy would save the transient 0.7 GB. It is not needed under the 8 GB line.
- Pair reads: 17 CPU-s, 1.0 GB; the two exploratory checks 24 CPU-s, under 0.9 GB.
- GPU: none.

