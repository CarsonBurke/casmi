---
date: 2026-11-10
line: legacy
arm: result-e2s-peak-to-atom-membership-targets
status: completed
result: E2S membership targets: explain .464 of peaks and .819 of intensity but ranking signal at chance: np/pub C2/C3 macro .0115 (predicted .17), e180 .038; cross-fit with fwd_ll .2646/.7110 vs .2504/.6884; head demoted
topics: forward-model, architecture
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9979 at b2b89c7b
---
### Result: E2S peak-to-atom membership targets (2026-11-10)

Source: `data/tmp/e2s_20261109/membership/REPORT.md`; store `data/e2s/membership/corpus` (6.68 GB, 318 s build).
- Coverage: .464 of peaks and .819 of intensity explained; 7.5 matching fragments per explained peak; 17 % of
  explained peaks have a unique fragment. e180 intensity explained .91 (agent predicted .65).
- Discrimination, pre-registered primary (`expl_intensity`): np/pub C2/C3 macro .0115 (predicted .17), e180 .038
  (predicted .30). Chance is about .01; `fwd_ll` is .2504 / .6884. The other pre-registered statistics are at
  or below chance.
- Cross-fitted with forward likelihood: .2646 / .7110 against .2504 / .6884 (+.014 / +.023, no interval, pub
  C2/C3 flat). The readout adds +.071.
Reading: almost every same-formula candidate explains the same peaks by some fragment, so network-free
membership carries no ranking signal, and the targets are ambiguous (7.5 alternatives per peak). The
membership head is demoted from a default part of stage 1 to an optional arm, run only if the flow scorer
passes and only against a no-membership control. Whether it helps as a learned auxiliary is untested.

