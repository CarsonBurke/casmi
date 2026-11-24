---
date: 2026-11-10
line: legacy
arm: result-known-first-probe-on-w1-scored-474
status: completed
result: known-first probe on W1 scored public LB .474 vs prediction .469 (.455-.485) and W1 .484 (difference -.010, inside noise); W1's net MRR mass on generated truths about .01
topics: board-probes, kaggle-serving, c3-absent-truth
parent: 2026-11-09: second lead takeover: orphaned results recorded, two pre-registrations (nothing new run yet)
moved_from: ABLATIONS.md line 9771 at b2b89c7b
---
### Result: `known-first` probe on W1 scored .474 (2026-11-10)

Kaggle CLI auth was restored by the user. Submission 58180352 (`known-first`, W1 assets with database rows
ordered ahead of generated rows): public LB **.474** against the prediction .469 (.455 to .485) and W1 .484.

- The difference to W1 is −.010, inside the public board's noise (a single difference under about .025 is not
  resolved). The score is inside the predicted range, so the model that produced the prediction is not
  contradicted; it is also not sharply confirmed.
- Reading under the registered formula: W1's MRR mass on generated truths, net of the gain on database truths,
  is about .01, and anything from 0 to about .035 is compatible. It agrees with W0 (.074 novel-first) and with
  the forensics range for generator-reachable non-database truths (.04 to .17 share, 0 not excluded).
- What it does not say: how much a generator that reaches more truths would earn. It measures the present
  generator's ranked contribution only.
- `pconly-last` (58180353) and the route-free PoE (58169834) are still pending on Kaggle.

