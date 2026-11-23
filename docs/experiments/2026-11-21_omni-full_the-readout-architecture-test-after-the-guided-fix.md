---
date: 2026-11-21
line: omni-full
arm: the-readout-architecture-test-after-the-guided-fix
status: legacy
result: omni-centred readout A1 trails stage2_q on mix -.025 [-.037,-.014]; best is S2o (stage2 inputs + OMNI, +2q) +.005 [-.003,+.012], noise; prior is additive on pub/np, interaction on e180
topics: omni, ranker-gbdt, catalogue-prior
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26001 at b2b89c7b
---
### 2026-11-21 · omni-full: the readout architecture test after the guided fix · results

Regime: strict HELD_EXCLUDE (series guard and Enveda confirmation panel scored, never trained), bench v3 dev on stage 2's own rows (1,371,319 rows, 2,750 queries; e180 1,000, np 250, pub 1,500), out of fold over the five truth-formula folds. Deltas are paired, with 95% stratified bootstrap intervals (2,000 draws, resampled within pool × class). Mix = C1 .22 / C2 .55 / C3 .19, renormalised. Arms that read no c2 are read + 2q (the served c2 fusion). The guided fix: stage-1-guided generation's features, its seed's literature included, read the inverse model, so they sit in INV, not PRIOR. The pre-fix fits are archived in `readout/*.guidedprior/`. Every number here is from refits after the fix. Code: `scripts/omni/readout.py`. Reads: `data/tmp/omnifull_20261120/{read6,read6_kin2ch}.log` (roster) and `chain5_pairs.py` → `chain5_pairs.{json,log}`. Pre-registration: the omni-full entry above.

**Against stage2_q** (the served stage 2 + 2q):

| arm | e180 C2 | e180 C3 | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 | mix |
|---|---|---|---|---|---|---|---|---|---|
| A1 | -.027 [-.045,-.008] | +.014 | -.053 | -.037 [-.086,+.006] | +.155 | -.080 | -.039 [-.057,-.023] | +.076 | -.025 [-.037,-.014] |
| A3 | -.019 | +.011 | -.007 | -.024 | +.170 | -.089 | -.036 | +.089 | -.020 [-.032,-.009] |
| A4 | -.011 | +.009 | +.020 | -.039 | +.172 | -.075 | -.025 | +.104 | -.010 [-.020,-.000] |
| A4h | +.018 [+.005,+.033] | -.009 | +.021 | -.006 | +.014 | -.024 | +.003 | -.016 | -.001 [-.010,+.008] |
| S2 (refit) | -.017 | +.000 | +.027 | -.019 | +.005 | -.009 | -.001 | +.017 | -.003 [-.009,+.002] |
| S2o | +.014 [+.003,+.025] | +.006 | +.031 | +.004 | +.024 | -.024 | +.002 | +.026 | +.005 [-.003,+.012] |

**Within the readout:**

| pair | e180 C2 | e180 C3 | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 | mix |
|---|---|---|---|---|---|---|---|---|---|
| A5 - A1 (no PRIOR, no LIB) | -.016 | +.003 | -.119 | -.072 | -.056 | -.117 | -.122 | -.025 | -.075 [-.088,-.062] |
| A6 - A1 (each tree one family) | -.047 [-.063,-.031] | -.015 | -.003 | -.029 [-.069,+.008] | -.101 | -.009 | -.001 [-.016,+.015] | -.070 | -.023 [-.034,-.013] |
| A1-c2p - A1 | -.002 | +.009 | +.011 | +.011 [-.015,+.037] | -.015 | +.013 | +.013 [+.002,+.023] | -.043 | +.003 [-.004,+.010] |
| A1e - A1 (e180 trained) | +.054 [+.039,+.070] | -.009 | +.028 | +.002 | -.038 | -.009 | -.004 | -.021 | +.007 [-.000,+.014] |
| A1x - A1 (rank_xendcg) | -.020 | -.017 | -.014 | -.108 | -.096 | -.076 | -.086 | -.064 | -.060 [-.070,-.049] |
| Es+Ps - Es (prior, additive) | +.011 [-.010,+.033] | -.017 | +.040 | +.270 [+.204,+.341] | +.180 | +.077 | +.276 [+.252,+.300] | +.070 | +.125 [+.111,+.139] |
| Es*Ps - Es+Ps (prior × evidence) | +.056 [+.039,+.073] | +.018 | -.039 | +.048 [+.016,+.081] | +.011 | -.019 | +.006 [-.007,+.017] | +.015 | +.014 [+.006,+.021] |
| A1 - Es*Ps (+ C2Q, OMNIP) | +.009 | +.013 | -.023 | +.001 | +.032 | +.013 | -.009 | +.013 | +.003 [-.003,+.009] |

- The prior/evidence split is read on the arms that were fitted:
  - Es = OMNI, PMI, LIB, ANA, FORM.
  - Ps = PRIOR, C2P.
  - Es+Ps: each tree reads one side. Es*Ps: unconstrained on the same inputs.
  - Es*Ps is A1 without C2Q and OMNIP; A1 - Es*Ps above shows they add +.003. Two things differ from the registered E and E+P: library sits on the evidence side, and the interaction pair shares one input set.
- Single family-pair separations (A1-x*y, roster): every pair is within ±.004 of A1 on the mix. The largest C2 move is e180 C2 under A1-omni*prior, -.017 against A1 (.821 vs .838); the other pairs move e180 C2 by under .006. np C1 and pub C1 move by up to ±.027, on 40 and 136 queries.

**omni's training over its warm start** (kin2ch = the kin2 checkpoint read as omni's channels, minus the same arm on omni-kin2; not pre-registered):

| arm | e180 C2 | np C2 | pub C2 | C3 cells | mix |
|---|---|---|---|---|---|
| E | -.093 [-.118,-.068] | -.048 | -.023 | -.026 to -.041 | -.044 [-.057,-.031] |
| A1 | -.030 [-.045,-.017] | -.048 [-.090,-.010] | -.001 | -.010 to -.032 | -.010 [-.018,-.002] |
| A2 | -.027 | -.026 | -.003 | -.018 to -.071 | -.013 [-.020,-.006] |
| A3 | -.030 | -.064 | -.002 | -.010 to -.022 | -.011 [-.020,-.003] |
| A4 | -.020 [-.032,-.009] | -.022 | +.006 | -.004 to +.009 | -.003 [-.010,+.004] |

**Panels** (Enveda block 0-128, shortlist RR@25; strict HELD_EXCLUDE; panel scores regenerated after the refits; `panelread6.log`):
- Clean on the panel (stage-1 shortlist aside): A2e .947, A2 .912, A2-lm .908, Os+Pse .945, Os+Ps .874, Os .846, Ose .844, O .801, Pe .665, P .512, Ps .002, omni-kin2 .795, kin2 .779 (-.016 [-.056, +.026] against omni-kin2).
- Leaky reference: stage 2 .956, stage 1 .865.
- At formula scope: A2 .918, A2e .952.
- `panelread6.log` holds the only copy: the read's JSON write failed (OSError, file name too long, from the scorer list).

**Against the pre-registration:**
- A1 - stage2_q:
  - e180 C2 -.027: miss, just below -.02 to +.01.
  - np C2 -.037 and pub C2 -.039: hit (-.02 to -.06).
  - C3: pub +.076 hit, e180 +.014 under, np +.155 over (+.03 to +.08).
  - Mix -.025: miss (±.02).
  - A1's C3 edge does not survive the board's class weights. A1h - stage2_q reads C3 -.005 / +.013 / -.025 (e180 / np / pub) and mix -.014 [-.026, -.003]. stage2_q itself was trained at CLASS_MIX, so this is not a matched comparison. It shows that A1 at the board's weights still trails, and its C3 edge is gone.
- A3 - stage2_q -.020: miss (0 to +.02).
- A4 - stage2_q -.010: miss (+.01 to +.03). At the board's class weights (A4h) it is -.001 [-.010, +.008]. A4 is S2o plus OMNIP and c2 read inside the trees: A4 - S2o -.015 [-.024, -.006], A4h - S2oh -.004 [-.011, +.004]. S2o (stage 2 + OMNI, c2 by +2q) at +.005 [-.003, +.012] is the best plain twin.
- S2 refit within .01 of stage2_q: hit (-.003). The formula folds cost stage 2 nothing on the mix, but they do cost e180 C2 -.017.
- Prior vs evidence, per pool:
  - e180: interaction +.056 on C2 against +.01 to +.04 (above the range); additive +.011 against +.02 to +.06 (miss, under).
  - np: interaction +.048, hit (+.03 to +.08); additive +.270, hit (+.15 to +.30).
  - pub: interaction +.006, miss (+.02 to +.06); additive +.276, miss, over (+.10 to +.25).
  - The pre-registered decision rule ("e180's interaction under +.01 while np/pub's is large means selection learning; serve E plus a separately set prior") has the opposite outcome. e180 carries the largest interaction and almost no additive prior, so there the prior works as a tie-break among spectrally close rivals. On pub the prior is additive, the selection shortcut. np has both. The fused read agrees. Es+Ps[ev]~Ps, the evidence term plus one separately weighted Ps score (`read6.log`), against Es*Ps:
    - e180 C2 .705 vs .829 (-.124): the tie-break is lost.
    - np C2 .884 vs .843 (+.041): a free prior weight exploits the selection shortcut harder than the joint model.
    - pub C2 .736 vs .738.
    - C3 loses: np .519 vs .668, pub .342 vs .454.
    - The unweighted roster mean is -.050.
    - Ps, unlike Es*Ps's prior side, drops C2P, so inputs change too.
- A1-c2p vs A1 +.003: hit (within .01). Removing c2's prior helps np/pub C2 a little (+.011/+.013) and costs e180 C2 nothing, so there is no sign that it carries memorised structures; the leak bound on it is under .01.
- A6 vs A1: e180 C2 -.047 hit; np C2 -.029 [-.069, +.008] and pub C2 -.001 miss (-.03 to -.06). Same pattern as the split: cross-family interaction is worth about .05 on e180 C2 and nothing on pub C2.
- SHAP (refit A1, `shap_A1_chain5.log`; mean |interaction| on the truth-minus-top-rival margin; the pre-fix blocks in `shap_A1_fixed.log` stay withdrawn). Registered: PRIOR x OMNI largest on np/pub, FORM x OMNI on e180. Miss on all three:
  - np C2: C2P x PRIOR 1.21 is largest, then C2Q x PRIOR .64 and OMNI x PRIOR .48. np C1 and pub C1/C2 have the same top block (.93, .69, .69); OMNI x PRIOR is third on np C2, and fourth on np C1 (.33, after PRIOR x ANA .49) and on pub C2 (.30).
  - e180 C2: OMNI x C2Q .62, then OMNI x ANA .38. FORM x OMNI is .012. FORM carries almost nothing in A1 on any cell (main block .003-.008), so it could not have been the e180 partner. That expectation came from the pre-fix blocks.
  - Diagnosis, hedged: mean |interaction| is unsigned, so it cannot tell redundancy from complementarity. A1-c2p, which drops C2P, is +.003 against A1 and +.011/+.013 on np/pub C2. That shows C2P can be dropped given the rest of the arm, C2Q included. It does not show C2P is redundant with PRIOR specifically. What the blocks do show: on NP/pub, A1's margin runs through c2's prior and the catalogue prior, and omni's largest partner there is the prior. On e180 it is c2's q and the analogues.
  - OMNIP's blocks are exactly 0 on every cell. omni's prior features carry no split in A1 and do nothing in this arm.
- Panels, registered A2e > omni-kin2 > kin2: hit on point order (.947 > .795 > .779). The last step is not resolved: kin2 - omni-kin2 is -.016 [-.056, +.026].
  - Decomposed on the e180-trained arms:
    - A readout over omni alone adds nothing (Oe .806 and O .801, against omni-kin2 .795).
    - Library adds about +.05 (Os .846, Ose .844).
    - Prior adds about +.10 on top (Os+Pse .945).
    - Without omni, prior and library reach only .665 (Pe), so omni carries about .28 of A2e's .947.
  - The np/pub-trained prior transfers less: Os+Ps reads .874.

**Reading.**
- omni does not replace stage 2 on stage 2's rows. The omni-centred arm A1 (no INV, FWD or FWDR) reads -.025 against stage2_q.
  - INV (A3 - A1) recovers +.005 [-.001, +.011].
  - FWD and FWDR (A4 - A3) recover a further +.010 [+.003, +.018], to -.010.
  - At the board's class weights, A4h is -.001.
  - The best readout is still stage 2's inputs plus OMNI, with c2 fused outside by +2q: S2o +.005 and S2o-lm +.007 against stage2_q, and S2o-nbL +.003 [-.003, +.008] over S2o-lm. All are inside noise.
- Diagnosis:
  - The gap from A1 is stage 2's spectral inputs, the forward model most.
  - Reading c2 inside the trees costs at the training class weights (A4 - S2o -.015 [-.024, -.006], mostly np/pub C2 and e180 C2, against C3 gains). At the board's weights the cost is not resolved (A4h - S2oh -.004 [-.011, +.004]). So c2's in-tree C3 gain is the class-weight trade again, and +2q is no worse.
  - Per pool: the nested bound on NP C2 (entry above) found fwd/omni add +.001 there, so the spectral inputs pay on e180 and pub, not np.
- omni's own training adds where omni carries the read. kin2ch loses .044 on E (omni + PMI + FORM), .010-.013 on A1, A2 and A3, and .03-.09 on e180 C2 in each. Next to all of stage 2's inputs (A4), the mix difference is not resolved (-.003 [-.010, +.004]), but e180 C2 still loses .020 [-.032, -.009].
- The prior's role differs by pool: e180 interaction, pub additive, np both. An evidence-only score plus a separately set prior would cost e180 C2 .12 and gain np C2 .04, by exploiting the np selection shortcut harder. The served ranker should keep them in one model.
- Board weight: kaggle's joint posterior (`data/tmp/kaggle_20261120/population/posterior.json`, 2026-11-21) puts the e180-like (Enveda-acquisition) share at .14 [.08, .23], untied and tied alike, and the np and pub weights at about .43 each. An earlier ~.03 figure was wrong (ABLATIONS 8bfad7a). So the e180 findings above (interaction as tie-break, A6's e180 loss, omni's e180 C2 gains over kin2ch) carry about a seventh of the board's weight, and np/pub carry the rest. On np/pub, the prior is additive (np also interactive), and the omni-centred readouts trail stage2_q on np and pub C1/C2 in every arm. The board-weighted conclusion is unchanged: S2o-type readouts (stage 2's inputs + OMNI, c2 by +2q) are the form to keep.

**Leakage by input** (as registered; nothing new enters):
- Dev:
  - omni-kin2 and kin2ch: clean (train_excluded_mols, series guard).
  - Inverse, fwd, c2 PMI/q: C2/C3 query spectra withheld.
  - c2's prior: structure-trained over 1,423 dev keys; bounded above at under .01 by A1-c2p.
  - Catalogue and NP features: selection shortcut on np/pub (249/250 np truths in COCONUT), none on e180.
  - Stage 1/2 scores: W1's out-of-fold boosters.
- Panel:
  - A2/A2e/Os/P inputs (omni-kin2, kin2, catalogue, library with the panel's references withheld, formula): clean.
  - The readout weights come from dev.
  - The shortlist was cut by a leaky stage 1 for every scorer alike, so panel RR@25 is an upper bound for all of them.

**Cost.** GPU: 0 this read (the omni-kin2 and kin2 channels were scored earlier, inside the 15 min used so far). Host, all in one capped scope (`omnifull-chain5`, MemoryMax 7 GB, 6 threads):

| job | CPU-s | peak anon | wall |
|---|---|---|---|
| 32 arm fits (27 on omni-kin2, 5 on kin2ch), terms, fusions, read5 | 26,927 (7.5 CPU-h) | 5.24 GB (A6) | about 2.6 h of run time; one host suspend of about 10 h falls inside A1-pmi*c2p |
| roster reads read6 + read6_kin2ch | not sampled | under 5 GB cap | a few min |
| chain5_pairs (20 pairs) | 43 | 0.79 GB | 69 s, 0.66 GB read |

Per-arm usage, sampled every 0.5 s from the scope's cgroup, is in each arm's `readout/<net>/<arm>.json`. Read and write bytes of the fits were not sampled. They write 398 MB of out-of-fold scores in total.

