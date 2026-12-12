---
date: 2026-12-11
line: discovery
arm: site-choice-issue
status: completed
result: On masked W1 the protected complementary queue adds two genuinely missing keys and reaches 223/238 vs search 221, MRR@25 +.000442 [−.000320,+.001303]. All 5,929 distinct shortlisted products validate.
topics: generation, writer, c3-absent-truth, inverse, metric-key
---

## 2026-12-11: site-choice-issue (discovery)


### Before measurement

Can [one-end repair](../ideas/proposal-conditioned-graph-repair.md) add keys to a full native issue while protecting every parent? [Site choice](2026-12-11_discovery_site-choice.md) favored mean start Tanimoto at four parents per system and the predicted bit sum at one. [The anchored writer](2026-12-11_discovery_anchored-writer.md) saw severe leave-library shift. Direct substitution lost correct firsts. I will use no learned placement thresholds and explicitly account for search options already available.

Keep the same 238 masked development questions, all raw V5 K16 parents and all v32 primary top four parents. Use the frozen encoder, drawn arrays and original top-four site menu. Withhold all K4 start drawings from the new proposals. Compare the previous local chemistry rule to four alternatives.

1. Mean Tanimoto across distinct parent drawings at K4.
2. Sum of predicted bit logits on the K4 menu.
3. Geometric combination of the respective ranks after adding four to each rank.
4. Primary complementary queue. Rank using the sum of reciprocal (4 + rank) from K4 centrality and K1 bit logits. The latter contributes only for edits actually available at K1. Keep K1 alternatives ranked after K4 start exclusion.

Grade expected drawn coverage among 1, 8, 24 and 128 novel slots on the 13 absent and the 22 reachable both-four wrong. For actual placement, commit each ordered proposal's first nine action IDs before key resolution, breaking exact ties by certificate. Convert only distinct shortlisted graphs to sanitized SMILES and use the shared metric-key store. Drop invalid and duplicate keys, with no search past the nine-slot edit budget. Score via `grouped_rr(keys=...)` on all 238 with misses zero and paired family bootstrap. No change to query acquisition, catalogue or confirmation.

Control is V5 K16 followed by v32 primary top four, preserving source order. Compare filling the remaining positions to 25 with the next unique v32 parents through K16 versus each action queue followed by those same search alternatives. Also isolate what a repair brings if we exclude every already available V5 and full primary v32 key from action slots before falling back to search. Report wins, losses, distinct new-key hits and coverage. The aim is actual issueable discovery, with honest opportunity cost if lost search alternatives outweigh it. I predict at least one new metric key in the first nine primary nominations and a positive increment over leaving empty slots, uncertain against search. This reused four-parent development population cannot validate a learned policy or generalization.

`python -m scripts.discovery.site_choice_issue`, cpujob with 2 CPUs and 4 GiB cap, 0 GPU-s. Up to 10,710 nominations before deduplication, likely ~5k unique, using cached keys first. Floor ~8 CPU-s for sparse graph projections plus ~10 ms per uncached canonicalization. Estimate 30–150 CPU-s (.008–.042 CPU-h), 1–2 GiB peak RSS including mapped index, import and mapped data floor ~.5 GiB. Array tests under cpujob with ~5 CPU-s, .5 GiB RSS against ~3 CPU-s and .3 GiB JIT and import floor. Only summary receipts persist here.

### 2026-12-11 · Finite, protected issue

Job 36322 [ranked](../../scripts/discovery/site_choice.py) and [resolved](../../scripts/discovery/site_choice_issue.py) the first nine nominated edits per queue, action receipt SHA-256 `fa587ccccfb5bcdb9209fbce7e20bc07a5f3ccbcd3c30923870d9d094e366fcd`. All 5,929 distinct shortlisted products yielded sanitized SMILES and valid metric keys. The existing metric-key store supplied 3,258 and computed the remaining 2,671. The local, central and bit controls reproduced the prior K4 drawn-read results.

| Nomination | Absent 13 at 1 / 8 / 24 / 128 novel slots | Reachable 22, neither in first four at 1 / 8 / 24 / 128 |
|---|---|---|
| Local chemistry | .50 / 1 / 1 / 1 | .57 / 6.14 / 9 / 12 |
| Parent centrality | 0 / 2 / 3 / 4 | 5 / 12 / 13 / 17 |
| Predicted bits | 0 / 0 / 2 / 3 | 2 / 6 / 7 / 15 |
| Geometric | 0 / 2 / 2 / 5 | 1.5 / 12 / 14 / 16 |
| Complementary, primary | 1 / 2 / 2 / 4 | 4 / 11.5 / 15 / 16 |

Every issued list starts with all V5 K16 keys, then v32 top-four keys still absent. Search alone fills remaining slots through v32 K16. Edit variants take up to nine nominations followed by unused search options until 25 keys. New counts are hits among 13 absent from V5 and the full v32 primary. Paired intervals use 8,192 family resamples, descriptive per comparison across 238 masked owners.

| Placement | Hits | New | MRR@25 | Wins / losses vs search | Difference [95%] |
|---|---:|---:|---:|---:|---|
| Protected, no fill | 219 | 0 | .6327440 | 0 / 2 | −.0003828 [−.0009821, 0] |
| Search fill | 221 | 0 | .6331268 | 0 / 0 | 0 |
| Local chemistry | 223 | 1 | .6335381 | 3 / 2 | +.0004113 [−.0003361, +.0012255] |
| Parent centrality | 224 | 2 | .6337165 | 4 / 2 | +.0005897 [−.0001902, +.0015049] |
| Predicted bits | 220 | 0 | .6329541 | 1 / 2 | −.0001727 [−.0008757, +.0004490] |
| Geometric | 223 | 2 | .6335196 | 3 / 2 | +.0003928 [−.0003397, +.0011907] |
| Complementary, primary | 223 | 2 | .6335691 | 3 / 2 | +.0004423 [−.0003198, +.0013031] |

Filtering all v32 and V5 keys out of the existing nine nominations before filling gives 222 hits with two new for complementary, +.0002508 [−.0003700, +.0009785] against search. Parent centrality gives 222 and +.0002334, geometric 222 and +.0002211, predicted bits 220 and −.0001827, local chemistry 221 and +.0000417. This holds the action budget fixed. An adaptive search could spend more to refill filtered slots.

Two new structures were issued while protecting every parent. The 24-slot shortlist and the nine-nomination tail have different bottlenecks. A wider geometric list gets all five missing witnesses into 128 proposals, suggesting a place for a strong verifier. Two lost search outcomes absorb part of the gain, and the narrow margin over the previous chemistry policy does not establish a general improvement. The reused masked set and small number of discoveries call for a new family-disjoint comparison before model selection.

Job 36321 passed nine fixtures. Job 36322 ran 29 s on two CPUs, peak .57 GB anonymous, 1.34 GiB parent process RSS including mapped pages. Parent CPU was 17.66 s, including 14.00 s to nominations. The metric-key pool ran under the same two-CPU cap. The parent process reading excludes worker CPU.

### 2026-12-11 · Policy API checks

The public shortlist now uses the same score and certificate tie ordering as the measured issuer. Isolated the optional embedding controls from the required bit scores and passed only starting graphs to the proposer. Job 36343 passed all eleven fixtures including reversed-parent tied nominations, action reconstruction after sanitization, strict keep on a tie, exposed parent preservation, duplicate canonical key removal and exact budget-boundary probabilities. No new model choice or score read.
