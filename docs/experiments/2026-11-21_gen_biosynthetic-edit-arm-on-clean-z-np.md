---
date: 2026-11-21
line: gen
arm: biosynthetic-edit-arm-on-clean-z-np
status: completed
result: "biosynthetic edit arm on clean z_np: union within 2 edits reaches .140 (registered .17), the extended groups add 0 truths; median 19,571 formula-filtered hypotheses per query (65x predicted)"
topics: generation, editsearch-guided, np-chemistry, c3-absent-truth
---
## 2026-11-21: gen, biosynthetic edit arm on clean z_np (agent gen; design `docs/gen-design-2026-11-21.md` §3.6, predictions §5 registered 20:20 before the output was read; scripts `data/tmp/gen_20261121/ext_edits.py`, `ext_read.py`; output `ext_znp_seeds/`, `ext_read_znp.txt`)

Scope: clean z_np (171 truths), seeds = writer A's top-10 distinct draws (`az`) and the top-8 library analogues
with held structures withheld (`lib`); formula taken as known; reach = the truth's ik14 among the hypotheses, before
any ranking. One run, 3,078 (query, seed) tasks, 224 seeds capped at 400 intermediates.

| read | registered | measured |
|---|---|---|
| served, union within 2 edits (validation) | reach_novel ±.01: az .135, lib .035, union .146 | az .129, lib .035, union .140: passes |
| extended, union within 2 edits | .17 (.15, .22) | .140: the extended groups add 0 |
| truths reached only by the new groups | 3-9 of 171 | 0 |
| formula-filtered hypotheses per query, median | 300 (50, 2,000); log h 5.7 | 19,571; log h 9.9 (p90 11.7) |
| reached truths: log h of their query's set | 6 (4, 8); within 4,096 for at least 75% | 8.7; 8 of 23 under 4,096, 3 under 512 |

Diagnosis, not verdict:
- The new groups apply: 61,230 extra one-edit products over 1,803 seeds, and 165 of 171 truth neighbourhoods grow.
  Almost none are at the query's formula (19 one-edit and 2,975 two-edit hypotheses over all seeds), so on clean
  z_np the seed-truth formula gap is rarely one acyl or C/N-glycoside delta. The missing groups matter where a seed
  is the aglycone or the de-acylated core; A's draws and the analogues seldom are. That is a property of these seeds,
  not of the vocabulary; a seed source built for it (a core search, or analogues retrieved by delta formula) is the
  untested version.
- The hypothesis count is 65x the prediction: two-step paths under the formula filter are dominated by
  attach/detach pairs and moves that return to the query formula by many routes. Uniform choice among them costs
  8.7 nats for the reached truths, so the arm writes about 8 of 171 (.05) within D = 4,096 before any ranker, and its
  value depends on a scorer that resolves 1-2 switch neighbours (§5 conversion: P(top 25) .30 (.12, .55)).
- Consequence for G1: the edit arm is not a cheaper substitute for the region head on z_np; its reach ceiling (.14)
  is A's az seeds plus two edits, and the products need G1-grade pricing to be worth slots.

Addendum (lead check of the parts, 2026-11-21): the arm's two seed sources are different populations; the pooled
hypothesis counts above are az's. By source (clean z_np, 171 truths, extended vocabulary):

| source | seeds (capped) | median one-edit products per seed | median hypotheses per query | truths reached | median log h of reached | reached with h < 4,096 |
|---|---|---|---|---|---|---|
| az (A's top-10 draws) | 1,710 (222) | 216 | 19,232 | 21 | 8.6 | 7 |
| lib (top-8 analogues) | 1,368 (2) | 0 | 1 | 5 | 3.4 | 4 |

Most library analogues are not one or two group deltas from the query formula, so the formula-pruned search gives them
nothing; where one is, the set is a few dozen hypotheses and holds the truth for 5 queries. That is the lead's
delta-filtered analogue edit, with low coverage (.03) and high precision; a pooled uniform choice buries it under az's
19k. Serve the arm per source: lib products as their own small set, az products only behind a scorer. The extended
groups add about 15% to the one-edit neighbourhood and almost nothing at the query formula, from either source.

Addendum (lead's three questions; `data/tmp/gen_20261121/edit_diag.py`, log `edit_diag.log`, hits `edit_diag_hits.parquet`):
- Reach in n_diff (`couple_across`, 32 rounds, least of both directions, seed to truth, every hit): az 43 hits on
  22 truths, n_diff median 4, max 8, 18 at 6 or more; lib 6 hits on 6 truths, median 4.5, max 7. Two edits span
  n_diff 6-8, so a seed at n_diff 6-8 from a held truth is reachable.
- Formula distance, seed to truth: az 1,710 of 1,710 seeds are at the query formula (writer A writes at it); lib
  1,356 of 1,368 are off it, 88% by more than 2 heavy atoms (heavy-atom L1 median 10, p90 26; with H, median 18).
- Where 19,571 comes from: az seeds only (union 19,224 per query; lib 1). Per az seed, n1 median 182 one-edit
  products and h2 median 1,780 (10.5 per n1; 13% of seeds capped at 400 intermediates, so this undercounts). The
  prediction of 300 treated the formula filter as selective, as if seeds were off-formula and a second edit had to
  match one residual delta. At D = 0 the filter is not selective: every net-zero pair passes, each group detached
  at one site and reattached at another, each redox pair, and each move pair. Their count is about one-edit
  products x host sites. The factor that was wrong is the filter's selectivity, not the vocabulary.
- Consequence: the extended vocabulary added nothing because lib seeds are 10 heavy atoms off and az seeds are already
  at the formula, where more groups add more net-zero pairs, not reach. Generation constrained to the query
  formula from the start (G1's region inpainting) is the frame for lib-like seeds. For az seeds the problem is
  choice cost (log h 9.9), which needs a scorer, not reach.
