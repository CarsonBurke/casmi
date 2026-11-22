---
date: 2026-11-20
line: legacy
arm: gems-species-tags-applied-to-actual-510-top-two-decisions
status: legacy
result: GeMS species-match swap on top two, 2,750 queries: 8 improved, 1 lost, judge RR +.002832 [+.000741,+.005498] vs sham +.001786; 91.1% of excess from two NP-example queries; narrow same-dataset result
topics: decision-layer-2q, data-sources
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18370 at b2b89c7b
---
### GeMS species tags applied to actual .510 top-two decisions (2026-11-20, CPU)

On all 2,750 queries a frozen species-match swap gave 8 improvements, 1 loss and 2 neutral changes, all on W1-side candidates. Historical judge RR changed by +.002832 [+.000741,+.005498]. The average of 999 matched dataset-tag permutations was +.001786. Two NP-example queries assigned to simulated C3 account for 91.1% of the excess over that sham. The three changes on C2 contributed only +.000018 headline. No separately inserted writer candidate matched a retained species tag. This is a narrow same-dataset result subject to cross-collection transport and unresolved metadata overlap. [Registered rule](data/tmp/toys_20261119/astra/challenge_gems/PREDICTIONS.md) · [Observed and permutation results](data/tmp/toys_20261119/astra/challenge_gems/result.json)

