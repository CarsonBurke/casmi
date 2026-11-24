---
date: 2026-11-20
line: legacy
arm: one-gems-heavy-bond-switch-from-blind-real-spectrum-starts
status: legacy
result: on 564 missed clean-z queries, 11 verified one-move Type-A bond switches; upper bound on one-step reach 41; NP-like reach 3-20 of 157; blocker audit: missing NP rivals move c2 .6097 -> .6441 (25 molecules)
topics: editsearch-guided, generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11966 at b2b89c7b
---
### One GEMS heavy-bond switch from blind real-spectrum starts (2026-11-20, CPU)

On all 564 missed clean-z queries, five original writer starts and five real F + .1 PMI catalogue starts give 11 verified literal Type-A bond-order switches. An independent four-endpoint coloured-graph test bounds all one-step reach at 41 including every unresolved graph. NP-like reach lies between 3 and 20 of 157. Across all starts 4–9 truths can both be Type-A reachable and fail the generous single-heavy-adjacency relocation screen, including 0–1 NP-like. One of the four proven switches also has an earlier single-bond two-writer splice witness. Neither the upper bound nor the witnesses measure blind candidate ranking, hidden composition or incremental coverage over every existing generator. [Frozen starts and exact witnesses](data/tmp/toys_20261119/astra/challenge_switch/witnesses.json) · [Four-endpoint bounds](data/tmp/toys_20261119/astra/challenge_switch/tagged.json)

On the newly frozen T-B outer folds, the archived c2 baseline again tied unscored rivals to a finite truth. Seven missing NP rivals on 25 comparable molecules change c2 from .6097 to .6441; fragments score .4547, with five gains and fourteen losses. For nine public molecules six missing rivals change c2 from .4066 to .4787. [Paired outcomes and formula bootstrap](data/tmp/toys_20261119/astra/challenge_blockers/outer.json)

On the C2 queries where both W1 and c2 first choose a wrong same-formula rival, the archived pair table supplies a reference comparison to both leaders on four of 19 NP examples and twenty of 212 public examples. This covers 16.1% and 1.42% of judge-weighted W1 lost RR within the corresponding both-wrong cells. Truth replicates beat both supported leaders on three and fifteen queries, respectively. Other leaders and unobserved references still affect the attainable score. [Targeted support audit](data/tmp/toys_20261119/astra/challenge_blockers/arbiter.json)

