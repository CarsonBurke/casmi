---
date: 2026-10-22
line: legacy
arm: october22-library-presence-explained-away-check-on-w1
status: completed
result: W1 library check: 919 of 2,235 truth-present queries lose rank 1; 273 have a library-backed wrong top (lib_sim_max median .79 vs .82 truths), ~26 below truths' 10th pct; explained-away feature reaches ~26 queries, not pursued
topics: library-matching, ranker-gbdt
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 5877 at b2b89c7b
---
### October22: library-presence explained-away check on W1 (CPU, saved outputs)

W1 single stage-2 fit, guided pool, unweighted: 2,235 truth-present queries, 919 lose the truth from
rank 1. In 273 the top wrong candidate has library spectra and the truth does not. Those rivals'
`lib_sim_max` median 0.79 (IQR 0.64–0.90) against 0.82 for library-present truths; 26 fall below the
truths' 10th percentile (0.47). The rivals' library spectra genuinely resemble the query, so an
"explained-away" library feature can reach about 26 queries. Not pursued. Script and pairs:
`data/tmp/p4_library_20261022/`. [Plan](docs/history/integrated-plan-2026-10-22.md#p4-library-presence-explained-away-evidence-tested-mostly-refuted).

