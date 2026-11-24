---
date: 2026-11-21
line: omni-full
arm: c2-s-q-and-familiarity-on-base-failed-queries-pre
status: legacy
result: pre-registration only: does c2_q prefer exposed or library rivals on S2o-nbL base-failed queries; predicts pub C2 failed exposed .85-.95 vs unexposed .60-.75, M4 offset +.3 to +.8 SD; read in c2-s-q-and-familiarity results
topics: decision-layer-2q, shortcut-leakage
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26293 at b2b89c7b
---
### 2026-11-21 · omni-full: c2's q and familiarity on base-failed queries · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, stage 2's shortlist. Base: S2o-nbL out of fold (`ship/parity_nbl_dev.parquet`, `score_oof`), which reads no c2; served, it gets + 2q (`score_oof_2q`). The lead asked for this before any design: c2 is not guard-clean, so first measure its library-rival preference on base-failed queries.

**Known going in** (checked before any preference was computed):
- Exposure, from c2's training store (`data/aligned/wpack2/molecules.parquet`, `train`): 93.5% of non-truth shortlist rows with a library reference are c2 training molecules, against 0.006% of the rest. No truth is one, C1 included (2,926 truth rows): the pack holds out every query key.
- So on bench, c2 exposure marks a rival and never the truth. On the board it need not: a hidden C1 truth with library spectra was not held out of c2's training.
  - Consequence: anything that learns on bench to discount exposed rows learns a bench artifact. Whether that discount is right on the board depends on the board's C1 share (kaggle's a, .27 untied / .20 tied).
  - So what is measured here is c2's familiarity on C2, where bench and board agree: the truth is unexposed on both.
- From the S2o-nb read: on pub C2 failures with a library rival, c2_q prefers the rival in 92%, against 70% for other rivals.

**Measures** (C2 per pool, pub first; np and e180 alongside; C1 for reference). Population: queries with the truth on the shortlist. Rows are collapsed to keys by each channel's best row.
- M1. Preference. On base-failed queries, how often c2_q scores base's top non-truth key above the truth's best row, by that rival's kind: c2-exposed, catalogued but unexposed, generated. Base-solved queries' runner-up is the unconditioned control.
- M2. Specificity. omni_total's preference on the same rows. omni-kin2 is guard-clean, and the anatomy found the forward models free of familiarity bias. The excess = c2_q's gap (exposed - unexposed) minus omni's.
- M3. Decomposition. The same preference read by c2_prior and c2_pmi on the rows that carry them (the predicted formula's), to say whether the familiarity sits in c2's formula-only prior or in its spectrum-conditioned read.
- M4. Size, per row. Over every non-truth shortlist key of C2 queries: within-query z of c2_q regressed on within-query z of omni_total, of fwd_ll and of Tanimoto to the truth, plus an exposed indicator. The indicator's coefficient is the familiarity offset in c2_q SD units.
- M5. What + 2q does to base-failed queries: mean RR change from fusing, by top-rival kind.

**Predictions:**
- M1, pub C2 failed: exposed .85-.95, unexposed .60-.75, a gap of at least +.15. np C2 has a gap of at least +.15 too. e180 C2's is smaller (≤ +.10).
- M1 control: the gap on base-solved runner-ups is at least +.10. That would make it familiarity, not a selection effect of failing.
- M2: omni's gap on the same rows is within ±.05, so the c2-specific excess is at least +.10.
- M3: the gap sits mostly in the spectrum-conditioned read: c2_pmi's gap at least half of c2_q's. My lean: c2 learned to write the molecules it trained on under spectra like theirs, so its q for an exposed rival is high under any similar spectrum. That is the writer's version of the analogue self-match.
- M4: exposed offset of +.3 to +.8 SD on pub and np C2, smaller on e180.
- M5: + 2q helps base-failed queries with an unexposed rival (mean ΔRR at least +.05) and does at most +.02 where the rival is exposed.
- Reading rule:
  - If M2's excess is at least +.10 and M4's offset at least +.3, c2's familiarity is real and specific. The design then has to be exposure-aware without learning the bench artifact. For example:
    - a q read against c2's own reconstruction of exposed molecules;
    - or a discount fitted on C2 only and applied with the board's C1 share.
  - If the excess is below +.05, the 92% is the spectral evidence of near rivals, and c2 needs no familiarity fix.

**Price.** One script, CPU only, about 2 GB: the 1.37M-row table and the parity file; Tanimoto from `c2tables/v1/eval/tanimoto.parquet` where it covers rows, else Morgan fingerprints for the top rivals only.

