---
date: 2026-11-20
line: legacy
arm: candidate-breadth-and-placement-on-the-first-1-024
status: legacy
result: descriptive, 1,024 TRAIN bags with true formula: 512 draws recover 935 truths vs 891 at 128 (wrong keys 42,261 -> 133,008); sum-prob places 569 first, 915 in 25; MRR .66704
topics: generation, retrieval-recall
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18362 at b2b89c7b
---
### Candidate breadth and placement on the first 1,024 production c2 TRAIN bags (2026-11-20)

The fixed writer used the true formula and completed 512 raw trajectories per bag. The first 128 trajectories recovered 891 true competition identities, and the full 512 recovered 935. Distinct wrong (bag, key) pairs rose from 42,261 to 133,008. Native summed sequence probability placed 569 truths first, 915 in 25, and 928 in 50. Deduplicating aliases by competition identity gave unconditional MRR .66704. This descriptive replay of the training archive adds no new decoding and does not measure transfer to independent molecules or the net effect of inserting these writes into the release. [Signed inputs, all prefix counts, placement definitions and reproduction](data/aligned/hardneg/c2_own/v1/fit1024_diagnostics/result.json)

