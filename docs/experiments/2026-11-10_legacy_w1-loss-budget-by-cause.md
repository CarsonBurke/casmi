---
date: 2026-11-10
line: legacy
arm: w1-loss-budget-by-cause
status: legacy
result: W1 loss .4585 (headline .5415): truth absent from pool .107, cut .016, outranked .336; .323 of it to same-formula rivals, half to structures unlike the truth (Tanimoto under .6)
topics: shortlist, ranker-gbdt
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10037 at b2b89c7b
---
### W1 loss budget by cause (2026-11-10, diagnostic, no model change)

`casmi.studies.loss_budget errors` on the served table `data/eval_v2g/ranked_v3frag_g_s2.parquet`
(output `data/tmp/diag_20261110/w1_errors.txt`; headline .5415 under the study's weights, loss .4585).
Truth absent from the pool .107 (pub C3 .102), cut before the final list .016, outranked .336. Of the
outranked loss .323 is to a same-formula candidate and .013 to another formula. By the winner's Tanimoto to
the truth: under .4 .164, .4-.6 .065, .6-.8 .073, .8 and over .021. By rank of the truth: rank 2 .046,
3-5 .093, 6-20 .077, over 20 .120. Largest cells: pub C2 loses .134 of its .430 weight to ranking; np C3
.097 of .145; pub C3 .079 to ranking and .102 to absence.

Reading: the served rankers' loss is same-formula isomer ranking, and half of it is to structures unlike the
truth, not to near-twins. That is the case a spectrum-by-structure cross-encoder (the E2S judge) is built
for; whether it wins there is what the shortlist scoring measures.

