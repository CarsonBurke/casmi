---
date: 2026-11-12
line: legacy
arm: pre-registration-a-sf-lists-a-through-w1-s-chain
status: legacy
result: pre-registration only: sf_lists_a inverse scores through W1's chain; predicts np +.02 to +.05, pub -.005 to +.010, LB .490-.510 vs W1 .484
topics: inverse, ranker-gbdt
parent: 2026-11-09: second lead takeover: orphaned results recorded, two pre-registrations (nothing new run yet)
moved_from: ABLATIONS.md line 9732 at b2b89c7b
---
### Pre-registration A: `sf_lists_a` through W1's chain (GPU ≤ 45 min in ≤15-min jobs; before any pool score)

- Treatment: inverse scores of the full guided pool (`data/eval_v2g/pool.parquet`) from `sf_lists_a` under its
  `serve_domain`, then W1's recipe unchanged: Stage 1 refit, shortlist 500, fwd-v2 on rows new to W1's union,
  readout refit, Stage 2 single fit. Control: W1's stored chain (`ranked_v3_frag_hn_nosid`,
  `ranked_v3frag_g_s2`). No env prior, no PoE. The generated pool is W1's (seeded from v3_frag's Stage 1), so a
  served run would differ in which rows are generated.
- GPU estimate: inverse 41.5M rows about 1,300 s; forward on new shortlist rows ≤ 600 s; readout ≤ 600 s.
- Predictions, Stage 2 arm minus control: np +.02 to +.05; pub −.005 to +.010; e180 −.010 to +.010; np/C2
  and np/C3 both positive. Stage 1: np +.04 to +.08.
- Rule: release candidate if the np 90 % interval excludes 0, pub ≥ −.005 and e180 ≥ −.010. LB forecast if
  released: .490 to .510 against W1 .484; the public board resolves about ±.03, so a result inside that band
  neither confirms nor refutes.
- Second arm, only after the first is read: add fgate (`fg_ll`, rival5 readout) to the same shortlist.

