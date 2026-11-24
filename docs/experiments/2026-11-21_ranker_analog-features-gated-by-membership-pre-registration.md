---
date: 2026-11-21
line: ranker
arm: analog-features-gated-by-membership-pre-registration
status: legacy
result: pre-registration only: drop (m1-noana) or membership-gate (m1-anagate) the 25 anb_* analog features of S2o-nbL; no read found in docs/experiments
topics: ranker-gbdt, analogs, np-chemistry
moved_from: ABLATIONS.md line 28740 at b2b89c7b
---
### 2026-11-21 · ranker: analog features gated by membership (lead's arm) · pre-registration

Source: kaggle's stratified ablation of .510's stage 2 (`data/tmp/kaggle_20261121/ablation_power/strata.csv`).
Dropping the analog features helps NP-member truths and hurts non-members. The membership flags are already features,
yet the trees don't learn the interaction. S2o-nbL's analog features are the 25 `anb_*`.

Arms, at mean 1, family folds, 1,500 rounds, read against `fam-m1` and `inc`@600 per population:
- `m1-noana`: the 25 dropped. This is the control, kaggle's ablation on this model.
- `m1-anagate`: each analog feature replaced by `<f>@np` and `<f>@non`. Each holds the value only where the candidate
  is (is not) a COCONUT/LOTUS member; the other side is missing. Cleared copies read as non-members.

The lead's option (ii) is not run. Monotone constraints can't express a sign that flips with membership. Interaction
constraints can only forbid splits, not force membership × analog. Explicit gating is the clean form.

Predictions:
- (a) `m1-noana` vs `fam-m1`, both at their peaks: np·member and pub·member +.000 to +.015; np·non and pub·non
  −.02 to −.10, largest on np·non; e180 within ±.01. That reproduces kaggle's signs. I expect it smaller here: S2o-nbL
  withholds the own-structure analogue, and at mean 1 the trees fit interactions more easily.
- (b) `m1-anagate` vs `fam-m1`: the member gain from (a) without the non-member loss. Every np/pub population is
  ≥ −.005, and at least one member population is ≥ +.005.
- (c) If (b) fails while (a) reproduces, the interaction isn't the mechanism: member truths are hurt by their
  rivals' analog evidence, not their own. The next arm then gates by the truth-vs-rival pair, a list-level feature,
  not a row-level gate.

