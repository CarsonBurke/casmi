---
date: 2026-10-05
line: legacy
arm: missed-c3-truths-are-one-edit-from-pubchem-only-structures
status: completed
result: missed C3 truths (np 13, pub 220) are mostly one edit from PubChem-only seeds (np 12, pub 103); best true seed in top 20 for 72% of reachable; spectrum-guided PubChem seeding est. ~+0.015 headline (count-based, later bounded)
topics: generation, c3-absent-truth, catalogue-prior
moved_from: ABLATIONS.md line 1891 at b2b89c7b
---
### Missed C3 truths are one edit from PubChem-only structures (2026-10-05, analysis)

`casmi.studies.c3_reach` runs the generator's edits backwards from every C3 truth missing from the
eval_v2 pool (one and two steps; never through attach-to-truth, whose seeds are the truth's derivatives
that `c3_seed_exclusions` drops), looks the predecessors up in the structure database, and verifies each
one-step seed forwards (its edit must regenerate the truth's ik14: 663 of 731 do).

| pool | missed | 1-step NP seed | 1-step PubChem-only seed | 2-step only | none |
|---|---|---|---|---|---|
| np | 13 | 0 | 12 | 0 | 1 |
| pub | 220 | 1 | 103 | 44 | 72 |
| e180 (not in the headline) | 464 | 0 | 137 | 63 | 264 |

- The generator seeds only COCONUT/LOTUS; the seeds that would regenerate the missed truths are
  PubChem-only (115 of 233 headline truths). Edits: attach methyl (144 truths over all pools), move methyl
  (107), attach hydroxyl (52), attach methoxy (40), reduce C=C (35), then the other moves and redox.
- A whole PubChem window is a haystack (median 7,009 structures a (truth, edit) window, 90th percentile
  17,024). `casmi.studies.c3_seed_rank` ranks the window by Morgan Tanimoto to the query's top stage-1
  candidates (`ranked_v3_frag_hn_nosid`): the best true seed ranks within 5 / 10 / 20 / 100 for
  55 / 64 / 72 / 84 % of reachable truths (reference: the top 5 candidates; top 1 and top 20 similar).
- So a spectrum-guided PubChem seed set (top ~20 seeds per edit and query) would put about 83 of the 233
  missed np/pub C3 truths in the pool. At the found-C3 RR of about 0.29 that is roughly +0.015 headline
  before the haystack cost on every class; the C3 truths among PubChem-seeded products lack the NP-seed
  provenance features, so their RR may be lower. Realism: the eval's C3 truths are known compounds whose
  PubChem relatives remain; a novel test compound's relatives in PubChem are what this needs, the same
  assumption the NP-seeded generator makes.

