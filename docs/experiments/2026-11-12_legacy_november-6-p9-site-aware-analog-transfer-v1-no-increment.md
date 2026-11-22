---
date: 2026-11-12
line: legacy
arm: november-6-p9-site-aware-analog-transfer-v1-no-increment
status: legacy
result: P9 site-aware analog transfer: same-formula RR .242 vs fwd_ll .446; ties with strongest rival in 76% of groups; in P6 -.0038 [-.0081,+.0001] headline, no increment
topics: analogs, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6985 at b2b89c7b
---
### November 6: P9 site-aware analog transfer v1: no increment

`src/casmi/studies/transfer.py`, `data/tmp/transfer_20261106/` (CPU, 18 s for 2,749 queries × top 50). For up
to 4 spectral analogs (similarity ≥ .5, non-isomeric), each of the analog's 30 strongest peaks is classed as
shifted or unshifted by the exact formula delta in the query. Each candidate predicts a shift where A's
explaining fragments (≤ 2 cuts, ±2 H) contain its change site, taken as the analog atoms whose radius-1
environment the candidate lacks; an MCS map takes seconds on large NPs. The score is intensity-weighted
agreement.

- Coverage: 121k of 137k top-50 rows scored, in 1,911 truth formula groups.
- Same-formula RR on those groups: `ts_mean` .242, against `fwd_ll` .446, `xe_mean` .427 and `ana_max` .367.
- Truth vs its strongest rival ties on `ts_top` in 76 % of groups, because few analog peaks fall in exactly
  one of the shifted/unshifted classes.
- In P6 vs base: −.0038 [−.0081, +.0001] headline, −.0031 [−.0069, +.0005] LB mix.
- An exploratory version on selected lost/won pairs (`/tmp/ideation_A/site.py`, MCS sites) broke 28–34 % of
  ties, and picked the truth in 75 % of those vs `fwd_ll`'s 67 %. That selected-population number did not
  carry over to the full lists.

Reading (revisable): shift transfer from one measured analog spectrum is too sparse to rank near-isomers;
a learned transfer (the analog's spectrum as forward-model input) is the untested strong form.

