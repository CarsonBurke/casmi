---
date: 2026-11-28
line: ideate-system
arm: batch-key-exclusion
status: completed
result: 'The W1 weighted 400-query perfect key exclusion oracle yields +.000207 [.000026,.000434], vs +.000948 full-panel; correct-first anchors retain .280 of full ceiling. H1 all 154 +.000758 [0,.002125]. No repeated truth keys in either roster.'
topics: eval-protocol, shortcut-leakage, decision-layer-2q
---

## 2026-11-28 · Prediction before scoring the oracle

Suppose each hidden query has a distinct exact metric key. A reliable identification in one query can exclude that key in other queries, even when the queries share neither a series nor an analog. Use the signed W1 disjoint and H1 K128 replay ledgers to count truly duplicated keys and to price deletion of strictly higher rivals that match another owner. Compare omniscient anchors (every distinct true key) against anchors restricted to true unique-first calls. Condition on the evaluated query being in a uniform 400-member subbatch, using the hypergeometric count of the eligible other anchors. No need to materialize thousands of batches. Use W1 class weights .16/.45/.39. H1 native mean gives a sentinel for direction and concentration. Retain all truth ties and every original candidate outside the deleted set. Compare to full-panel availability and keep the contrast distinct from [collaborative series retrieval](2026-11-09_legacy_transductive-rerank-across-queries-first-test.md).

Predict the W1 all-truth 400-owner headroom is below +.005 (P=.85), the H1 all-truth full-panel headroom is below +.010 (P=.80), and restricting W1 to correct-first anchors retains at least one third of the full-panel ceiling (P=.60, nonzero total required). Kill if the 95% W1 upper endpoint for the 400-owner oracle is below +.01. Repeated truth keys on the panel weaken the assumption. Cohort selection plus unique label constraints may be competition-specific. Label leakage is deliberate in the oracle and forbidden for policy issuance.

Work minimum is two bound query reads, two narrow rival projections and one per-query combinatorial expectation. Forecast <3 CPU-s and <.4 GiB RSS. No model fitting, scoring, GPU, hidden inputs or H2.

## 2026-11-28 · Headroom from exact query identities

| Panel | Distinct truth anchors | Slots | Remove every key known true elsewhere | Use only true-first anchor keys |
| --- | ---: | ---: | ---: | ---: |
| W1 weighted C1/C2/C3 | 1,713 | Uniform 400 | +.000207 [.000026,.000434] | +.000062 [.000000,.000183] |
| W1 weighted C1/C2/C3 | 1,713 | All 1,713 | +.000948 [.000112,.002012] | +.000265 [.000001,.000787] |
| H1 K128 native | 154 | All 154 | +.000758 [.000000,.002125] | +.000541 [.000000,.001689] |

There are 16 exact rival matches in W1 and three in H1. All are within the true formula, so the support also caps exact exclusions restricted to formula-repeat groups. Twelve W1 recipients gain under full visibility and four gain from true-first anchors. The uniform 400-member expectation is conditional on each recipient being included, with hypergeometric sampling of its distinct eligible anchors. Sampling uncertainty is a separate class-wise family bootstrap on the observed recipient improvements, conditional on the full vintage anchors. The rival tape includes all strictly higher competitors and the ties for queries tied for first. The oracle preserves lower truth ties and its values are ceilings for that captured rival scope.

The two absolute headroom calls held. Restricting full W1 to correct-first anchors retains .280, missing the predicted third. Brier .141 on three calls. Kill uniqueness-only batch deletion as a candidate for +.01. A purpose-sampled exact-isomer collection could change the overlap, so do not apply the W1 result to deployment environments that enforce such sampling. No hidden keys or conditions were used. Measured .67 CPU-s and .420 GiB RSS, .020 GiB above the forecast. [Code](../../data/tmp/ideate_system_20261128/batch_key_exclusion.py) · [Bound results](../../data/tmp/ideate_system_20261128/batch_key_exclusion.json)

Failure locus: data. Perfect peer identities rarely name an eligible competitor higher than truth on the held issuance. Even certainty that every query is unique leaves a much smaller gain than the board gate.
