---
date: 2026-11-10
line: legacy
arm: known-defect-isotope-labelled-truths-never-match-in-label
status: legacy
result: known defect, not fixed: label_truth keeps isotope labels while metric_key drops them, so one query (mol 78926, pub C3 deuterated diacylglycerol) scores 0 in every arm; paired comparisons unaffected
topics: metric-key, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9919 at b2b89c7b
---
### Known defect: isotope-labelled truths never match in `label_truth` (2026-11-10, not fixed)

`casmi.eval.candidates._skeletons` keeps isotope labels while `metric_key` drops them, so a labelled truth never
matches its unlabelled candidate. One real query is affected (mol 78926, pub C3, a deuterated diacylglycerol;
the only labelled structure among the 3,474 `train_excluded` molecules). It scores 0 in every offline arm, so
paired comparisons are unaffected; left unfixed while the perf integration replays bind this file.

