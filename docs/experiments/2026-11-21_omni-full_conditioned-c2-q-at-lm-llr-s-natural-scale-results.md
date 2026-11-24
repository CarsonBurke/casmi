---
date: 2026-11-21
line: omni-full
arm: conditioned-c2-q-at-lm-llr-s-natural-scale-results
status: completed
result: conditioned c2_q null: every fold picks the served weights (2,2,2), no grid point beats it (.7605 vs .7605), w_lo < w_hi in 0/5 folds; fix for library-rival losses belongs in the ranker, not 2q
topics: decision-layer-2q, library-matching
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26875 at b2b89c7b
---
### 2026-11-21 · omni-full: conditioned c2_q at lm_llr's natural scale · results

Regime: strict HELD_EXCLUDE, bench v3 dev, OOF, guarded S2o-nbL; `data/tmp/omnifull_20261120/cq_llr.py`, 246 CPU-s.
- **Null, and the mechanism is refuted.** Every fold picks w (2, 2, 2): the served fusion. No grid point beats it even in-sample (.7605 against .7605).
- Direction w_lo < w_hi: 0/5 folds. The decision rule fails, + 2q stays, and nothing passes to librival as a fusion conditioner.

**Diagnosis** (`cq_diag.py`, guarded). The registered mechanism was that + 2q credits library rivals for having a reference. That is not where the harm comes from:
- Of the library rivals ranked above the truth after + 2q, 73% (pub C2, np C2) and 97-99% (pub C3, np C3) are already above it on the ranker's raw score.
- + 2q pulls some of them back down. Of library rivals above the truth on raw s, it keeps 79% (pub C2), 94% (pub C3), 75% (np C2), 70% (np C3) above.
- So discounting q on low-lm_llr library rows removes a demotion rather than a credit. That is why the fit never takes w_lo < w_hi.
- Library rivals above the truth occur in 18% of pub C2 queries and 45% of pub C3 queries.
- The fix for library-rival losses therefore belongs where the ranker scores them, not in c2_q's fusion weight. That is librival's LR channel entering the ranker as a feature, or S2o-nbL refit with it.
- S2o-nbLq's C3 gain (c2_q inside the ranker) is consistent with this: it worked on the ranker side. Its C1/C2 cost is not explained by library rows, and this read leaves it open.

