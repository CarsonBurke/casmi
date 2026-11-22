---
date: 2026-11-20
line: omni-scale
arm: phase-2-training-on-the-served-decision-planned
status: legacy
result: pre-registration only: omni trained on importance-weighted whole-pool lists re-mined each round (m1 vs omni-kin2); predicts W1 same-formula top1 +.015 (-.005 to +.04), gate +.010
topics: omni, training-recipe, shortcut-leakage
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22385 at b2b89c7b
---
### 2026-11-20 · omni-scale phase 2: training on the served decision (importance-weighted whole-pool lists, re-mined each round) · planned

**What changes.** kgroups' lists are a group's truths and at most 64
rows. On them omni's train top1 is .87-.90 and the CE barely moves. The
served decision ranks the truth against its formula's whole pool, a
median of thousands of rows. `casmi.omni.mine` builds lists shaped like
that decision. Each is the group's truths, then H hard rows at weight 1,
then m uniform pool rows at log-weight log(N_rest / m). The list CE is
then an importance-sampled estimate of the CE over the whole pool
(`objective.matching` adds `q_logw` after donor centring). The hard rows
are the previous round's network's highest-margin rivals over the
members' own truths, so each round trains on its predecessor's
mistakes.

**The pool** is the shared served roster (`data/roster/v1`, read, not
copied).
- Catalogue rows: under its `TRAIN_EXCLUDE`, plus kgroups' masks and
  blocked-skeleton rule. The skeleton rule covers every evaluation
  shortlist structure, including the 12% of W1 rows whose stored ik14
  differs from their metric key.
- Writes: c2-served's writes for the members' training bags (8.6k on 295
  list groups).
- Excluded keys: held structures, S2 truths, S1's lists, the A3 and W1
  shortlists, and the external panel's keys. Its formulas are embargoed
  whole.
- Per group, the sample is 32 nearest isomers, 64 uniform rows, up to 16
  writes and kgroups' own rows.
- The negative budget per group equals kgroups' list (half hard, half
  uniform), so the step count matches the control's.

**Cost reductions (committed).**
- `prepare --count-scope plan` counts only the instances the run's unit
  epochs draw, about a third of the universe.
- Scoring tables take known edges from a base count, so only sampled
  rows are counted.
- The mining table scores 2 queries x 1 spectrum per group.

**Round 1 (A, proposed to the lead).**
- Round 0 scorer: omni-kin2 (`ema_2822`).
- Lists r0, then m1 = omni-kin2's recipe and one unit epoch from kin2,
  with `--mined lists_r0` and `--no-cull`, at 128 peaks.
- m1 differs from omni-kin2 only in its lists.
- Price ~23 GPU-min against a floor of ~16, with the count of the 1.6M
  new records' instances the largest item.

**Prediction (m1 against omni-kin2).**
- W1 same-formula top1: +.015, range -.005 to +.04. Falsified if below
  +.005.
- S1 held-free sel: +.005, range -.010 to +.020 (S1's lists are cut to
  top-64 retrieval, closer to kgroups' shape, so S1 should gain less than
  W1).
- The panels (guard-clean, whole served roster as candidates): same sign
  as W1.
- The training CE rises (the whole-pool estimate is harder than
  kgroups' lists) and train top1 falls from .87-.90.

**Gate.** Round 2 (re-mined from m1) only if m1 gains at least +.010 on
W1 or the panels. At 512 peaks only after omni-p512 (omni2) has shown its
own gain.

