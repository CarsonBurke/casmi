---
date: 2026-11-21
line: omni-full
arm: how-much-of-np-c2-s-89-to-believe-nested-channel
status: legacy
result: pre-registration only: nested channel arms N1-N4 (INV+FORM to S2o-lm) on bench v3 dev to discount NP C2 .891 for prior and c2; predicts discounted share .05-.18; results in nested-channel-2 record
topics: omni, np-chemistry, decision-layer-2q
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25761 at b2b89c7b
---
### 2026-11-21 · omni-full: how much of NP C2's .89 to believe · nested channel groups · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, readout recipe (LightGBM lambdarank, np + pub training, formula folds, out of fold). The lead's question: the full stack reads NP C2 .891 against bench's clean inverse .51 (Enveda .84), and the board implies about .53-.56. How much of the stack's NP gain comes from channels that saw dev molecules?

**Arms** (nested, each read with and without the served +2q c2 fusion):
- N1: INV + FORM;
- N2: N1 + FWD, FWDR, OMNI;
- N3: N2 + ANA, LM;
- N4: N3 + PRIOR (= S2o-lm).

**Guard status on dev C2 truths** (ABLATIONS, "Leakage by input"; runs/inverse configs):
- INV, FWD and c2's PMI/q: dev C2/C3 query spectra withheld from training. Spectrum-clean, but their structures may sit elsewhere in training.
- OMNI: clean (train_excluded_mols, series guard).
- FWDR: fitted on dev labels out of fold.
- ANA/LM: a C2 truth has no reference by definition, and analogues are other structures. LM's calibration set is not yet verified.
- PRIOR: not a training leak but a bench selection shortcut on np (249/250 NP truths are in COCONUT).
- c2's prior (inside +2q): structure-trained, with eligible sets covering 1,423 dev keys. A possible structure leak.

**Predictions** (RR):

| arm | NP C2 | e180 C2 |
|---|---|---|
| N1 | .55-.70 | .70-.82 |
| N2 - N1 | +.05 to +.15 | +.03 to +.08 |
| N3 - N2 | .00 to +.05 | .00 to +.03 |
| N4 - N3 | +.05 to +.15 | .00 to +.02 |
| +2q | .00 to +.03 | .00 to +.02 |

- NP's gain over N1 splits mostly into forward (clean or spectrum-clean) and PRIOR (the selection shortcut).
- The part I would discount for the board is PRIOR's NP share plus c2's (+2q). Together I expect .05-.18 of NP C2's .89.

