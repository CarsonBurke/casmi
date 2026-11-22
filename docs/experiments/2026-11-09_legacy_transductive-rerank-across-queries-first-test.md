---
date: 2026-11-09
line: legacy
arm: transductive-rerank-across-queries-first-test
status: completed
result: transductive rerank across queries (negative): np C3 W1 .449 -> .471 with neighbours' top candidates, oracle neighbours' truths .479 (lambda tuned on same 97 queries); everything else zero; spectral neighbours mostly not close analogs
topics: analogs, ranker-gbdt
moved_from: ABLATIONS.md line 9592 at b2b89c7b
---
## 2026-11-09: transductive rerank across queries, first test (completed, CPU only; negative)

Script: `data/tmp/lead_20261109/transduct/v0.py` (job 19260). Idea: hidden natural products may come in analog families (250 enveda-np-examples: .44 have another example at Morgan Tanimoto >= .5, .19 at >= .7; random 250 GNPS .17 / .01; random 250 enveda-180 .01 / .00), so a query's candidates could borrow support from spectrally similar queries.

- Neighbours: top 5 same-pool queries by merged-spectrum cosine plus neutral-loss cosine, >= .5. .55 to .78 of queries have one.
- Truth Tanimoto of neighbour pairs by spectral similarity (random same-pool pair .12): np .21 at .5-.6, .30 at .8-.9, .55 at .9-1 (26 pairs); pub .22 rising to .56; e180 .17 rising to .27. Spectral neighbours are mostly not close analogs.
- Rerank within W1's top 100: score = -log(rank) + lambda x sum over neighbours of w x Tanimoto(candidate, neighbour's top-10 candidates, discounted by rank), and an oracle that uses the neighbours' truths.

| pool, class | n | W1 | neighbours' top candidates, best lambda | neighbours' truths (oracle), best lambda |
|---|---|---|---|---|
| np C3 | 97 | .449 | .471 | .479 |
| np C2 | 113 | .822 | .825 | .825 |
| pub C3 | 585 | .317 | .319 | .320 |
| e180 C2 / C3 | 536 / 464 | .840 / .165 | .840 / .165 | .841 / .165 |

- Predicted before the run: oracle +.05 to +.10 on np C3, realistic +.01 to +.03 on np, zero on e180. The oracle came in at +.03 with lambda chosen on the same 97 queries; everything else is zero. Reranking by similarity to neighbours does not order same-formula isomers, even with the neighbours' answers known.
- Not tested: using a neighbour's answer as a generation seed for truths the pool does not contain.

