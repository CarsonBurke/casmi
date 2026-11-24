---
date: 2026-11-10
line: legacy
arm: result-pconly-last-probe-on-w1-scored-426
status: completed
result: pconly-last probe on W1 scored public LB .426 (predicted .38, range .25-.45); hidden share of PubChem-only truths about (.496-.426)/.75 = .09 (read .05-.14), below the .2 bar for fix 1
topics: board-probes, popularity, prior-shift
parent: 2026-11-09: second lead takeover: orphaned results recorded, two pre-registrations (nothing new run yet)
moved_from: ABLATIONS.md line 9786 at b2b89c7b
---
### Result: `pconly-last` probe on W1 scored .426 (2026-11-10)

- Predicted .38, range .25 to .45: inside the range, .046 above the point. The point was too pessimistic
  about how many hidden truths are PubChem-only.
- Under the registered formula the hidden public share of PubChem-only truths is about (.496 - .426) / .75 =
  .09, roughly 12 of about 133 molecules. The formula assumes demoted truths fall to near zero and the others
  gain .012; neither is checked on the LB, and a .058 drop is about two noise widths, so read the share as .05
  to .14.
- Consequence: the population e180 C2 stands for is a minority of the public set. The pre-set bar for
  prioritising the PubChem-only fix (`e180n_fac`, fix 1) was a share of .2 or more; it is not met. Together
  with `known-first` (.474) this puts most of the public truths in NP databases or libraries and ranked from
  database rows; the room is in ranking those and in truths no system reaches (Z about .30).
- Route-free PoE (58169834) is still pending.

