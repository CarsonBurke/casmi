---
date: 2026-12-11
line: discovery
arm: site-choice
status: completed
result: At 24 novel slots on masked W1, parent centrality keeps 3/5 missing witnesses vs chemistry 1. Predicted bits retain 41/45 reachable first errors vs chemistry 30.16. Direct promotion loses 94 correct V5 firsts at K4.
topics: generation, writer, c3-absent-truth, inverse
---

## 2026-12-11: site-choice (discovery)


### Before measurement

Can a one-end [repair policy](../ideas/proposal-conditioned-graph-repair.md) convert the five missing and 45 reachable [blind graph witnesses](2026-12-11_discovery_frontier-attach.md) into a shortlist? Records search found [the earlier site audit](2026-11-24_edit-proposer_site-supervision.md) where 46 witnessed parent queries yielded two edits after preselection, and [switch-guided search](2026-11-24_c3-search_switch-guided-beam.md) where added competition lost score. [Choice](2026-12-11_discovery_choice.md) recovered the frozen Spec2FP scorer from the acquisition cache. Here the proposer itself sees direct candidate-specific evidence, with no correct formula or hole supplied.

On all 238 masked W1 development queries freeze the same unique v32 primary and blind V5 starts. Use the pooled firsts and pooled four from each arm as before. Generate only single-bridge edits where one endpoint stays fixed, without a payload size cutoff. Retain all original parents unchanged, remove exact duplicates of those parents and pool the alternative drawings. Keep the action (parent and moved endpoint) for reconstructing a complete product. Compare expected exact drawn-graph coverage at 1, 8, 24 and 128 novel slots using uniform ties. Grade absences at K4, reachable both-first errors at K1 and also K4 in the subset where neither arm includes the target at four. Reproduce 5 + 45. Include a separate operational read with a fixed total of 24 slots shared by starts and edits. Compare support and local chemistry from the previous record on this smaller search. No release, leaderboard, official RR or held confirmation read.

Primary proposal uses the archived Spec2FP query representation and both heads exactly as in Choice. The product's radius-two fingerprint is calculated directly from the edited graph with the registered Morgan hash and deduplication rules. Check bit parity on cached parents and unchanged exact products. No candidate score sees a cache-hit flag. Use the native combined score. Controls are the embedding-only and predicted-bit terms, and the same direct scorer with the next query in nearest predicted-parent mass order substituted. Independent structural control uses mean fingerprint Tanimoto to the starts. As a second allocation policy, sort products by best rank within any supporting parent, then by absolute measured score. This avoids spending an entire budget around one high-scoring misplaced parent.

Report gains and damage to correct first choices under a direct keep-versus-edit intervention anchored to the first V5 drawing. Compare any positive direct-score gain with a margin of two native units. Give all 238 queries and the unchanged score of the keep option. Grade the native parent by its canonical key and the genuinely new proposal by equality to the full target drawing. The protected placement policy leaves the native top unchanged. Neither retrospective event selection nor the grade is an input. These reused data decide which mechanism to test on independent acquisitions.

I predict the smaller chemistry search keeps at most two missing structures in 24, direct at least three and at least 30 of 45 reachable witnesses. I expect the mass-matched foreign and structural alternatives to trail on reachable errors and ordinary substitution for V5's first to lose more correct firsts than it adds. If the score is good for proposal but poor at stopping, test separate learning of the keep action.

Run `python -m scripts.discovery.site_choice_eval` under cpujob with two CPUs, 4 GiB cap and 0 GPU-s. Fewer than the earlier 691,780 actions, expected 150–300k generated moves. Use sparse additions into a 256-wide embedding and deduplicate before scoring. Floor ~4 CPU-s and ~.35 GiB RSS for exact graph certificates, sparse neighbor hashes and numeric imports. Expect 15–55 CPU-s (.004–.015 CPU-h) and 1.4 GiB RSS including JIT and mapped fingerprint pages. Unit fixtures ~6 CPU-s, .5 GiB including a ~3 CPU-s, .3 GiB import and JIT floor. Aggregate logs only.

### 2026-12-11 · Frozen comparison

[Selector](../../scripts/discovery/site_choice.py) and [external judge](../../scripts/discovery/site_choice_eval.py), job 36287. There were 245,760 raw moves on 1,707 distinct parents and 191,783 owner-unique novel drawings after excluding K4 parents. All 1,690 parent checks on the 1,678 cached structures agreed bit-for-bit. Largest direct projection error was 1.91e−5. The foreign control substitutes the closest different owner in first-V5 mass. Columns are expected retained correct drawings at 1 / 8 / 24 / 128 novel slots, and then at 24 total slots after reserving space for the unique parent drawings.

| Score | 13 absent, 5 reachable at K4 | 73 both-first wrong, 45 reachable at K1 | 22 both-four wrong, 17 reachable at K4 |
|---|---|---|---|
| Support + local | .5 / 1 / 1 / 1 · 1 | 3.97 / 17.59 / 30.16 / 41.60 · 29.42 | .57 / 6.14 / 9 / 12 · 8.45 |
| Mean parent Tanimoto | 0 / 2 / 3 / 4 · 2 | 9 / 24.5 / 33.5 / 44 · 33.25 | 5 / 12 / 13 / 17 · 12 |
| Embedding | 0 / 0 / 0 / 1 · 0 | 1 / 10 / 13 / 34 · 13 | 0 / 1 / 3 / 7 · 2 |
| Bit logits | 0 / 0 / 2 / 3 · 1 | 13.5 / 32 / 41 / 45 · 41 | 2 / 6 / 7 / 15 · 6 |
| Direct, primary | 0 / 0 / 1 / 2 · 1 | 9 / 26 / 34 / 39 · 34 | 1 / 4 / 6 / 12 · 6 |
| Foreign direct | 0 / 0 / 0 / 0 · 0 | 0 / 3 / 10 / 35 · 10 | 0 / 0 / 0 / 6 · 0 |
| Per-parent direct | 0 / 0 / 1 / 3 · 1 | 9 / 24 / 32 / 40 · 32 | 1 / 2 / 9 / 12 · 6 |

The primary direct score fell short on missing targets. Parent centrality exceeded it at K4 and independent predicted-bit evidence was stronger at K1. Whereas the predicted bits directly price sites that alter specific groups, an embedding optimized for broad retrieval may tolerate nearby placements. The foreign loss argues for some query dependence. The starts themselves already incorporate native spectrum evidence.

Keeping the first V5 choice gives 125/238. At K1 unrestricted substitution moves 189, gains 5, loses 91, leaving 39. A margin of two moves 57, gains 1 and loses 14, leaving 112. Corresponding K4 counts are 193 / 1 / 94 / 32 and 75 / 1 / 22 / 104. Separating proposal and placement is critical. Test protected competition for tail slots. These counts use exact drawn products, prior key status for the original choice and the existing W1 archive as supplied. No new purity audit of its pretrained encoder or evidence of transfer follows.

[Seven fixtures](../../tests/test_discovery_site_choice.py) passed in 36281. Job 36287 took 21.63 CPU-s, .71 GiB RSS and .30 GB anonymous. The sparse projections avoid a dense product-by-bit matrix.
