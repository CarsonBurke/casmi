---
date: 2026-11-20
line: legacy
arm: morgan-distance-across-verified-one-move-graph-edits
status: legacy
result: 5 of 11 verified one-move edit pairs (2 of 6 database, 3 of 5 writer starts) have Morgan-2/2048 Tanimoto below .7: .7 is not a necessary per-pair condition for editing
topics: editsearch-guided, analogs
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18390 at b2b89c7b
---
### Morgan distance across verified one-move graph edits (2026-11-20, CPU)

The 11 previously verified single Type-A moves link blind start structures to exact targets. Five pairs have Morgan-2/2,048 bit Tanimoto below .7: two of six database starts and three of five writer starts. This disproves treating .7 as a necessary per-pair condition for editing, without estimating reach on a different query population or ruling out closer alternative seeds. The pass used the indexed physical graph rows and shared fingerprint cache. [Numeric intersections and unions](data/tmp/toys_20261119/astra/challenge_switch/similarity.json)

