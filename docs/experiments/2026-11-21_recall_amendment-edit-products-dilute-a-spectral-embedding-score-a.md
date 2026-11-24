---
date: 2026-11-21
line: recall
arm: amendment-edit-products-dilute-a-spectral-embedding-score-a
status: legacy
result: edit products dilute spectral scores: np A0@500 .95 among catalogue rows vs .70 all rows (20-bag sample); W1 inv_mean np C2 @500 .965 -> .761; W1 ranker with non-spectral features undoes it to <= .025 at @25
topics: retrieval-recall, generation, shortlist
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27944 at b2b89c7b
---
### Amendment 2026-11-21 (4): edit products dilute a spectral embedding score; a ranker with non-spectral features doesn't

The roster v2 provenance was rebuilt today with the edits stage (manifest sha256 b6612a58, edits d3bcd99ef80a; its
`is_truth` is interim, as the metric-key fix is still being built). B0's rosters predate it: catalogue and library
rows only (no written rows in either read, no edit products in B0's). On np bag 301930 the truth ranked 8th among
catalogue rows and 7,078th among all rows. So, on the lead's approval, a seeded CPU sample. Regime: **strict,
HELD_EXCLUDE, series-guard v2**, B0's checkpoint (f844f216), 20 enveda + 20 np bags drawn with seed 0, embedded and
read on the CPU with the served path (`scripts/recall/edits_sample.py`; `edits_routes.py`, run on the roster branch,
marks each product's seeds). Artefacts: `data/tmp/recall_20261121/edits_sample/` (`edits_per_bag.parquet`,
`read_outrankers.parquet`, `routes.parquet`). The read now also counts rows of one origin only (`*_above_only_*`;
rows can carry several origins, so per-origin counts overlap).

| A0@K, mean score | @1 | @25 | @100 | @500 | @1k | @3k |
|---|---|---|---|---|---|---|
| enveda (20), catalogue rows / all rows | .70 / .70 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| np (20), catalogue rows / all rows | .30 / .05 | .65 / .40 | .90 / .45 | .95 / .70 | .95 / .80 | .95 / .90 |

- np: the median roster is 6,072 rows, of which 2,295 are catalogue rows and 2,958 are edit products only. In 14 of
  19 served bags edit rows outrank the truth, and they push it out of the top K in 5 / 9 / 5 / 3 bags at K = 25 /
  100 / 500 / 1k. Pooled, .962 of the rows outranking the truth are edit products (.954 edit-only). Three bags
  (302849, 302694, 303919) hold .74 of them.
- Who the outrankers are: mostly generic NP-seeded products. In 15 of 16 bags with outrankers, their median Morgan
  Tanimoto to the truth is .13-.47 (from the review). Pooled, .040 come from the truth as a seed and .050 from a seed
  that also yields the truth. But siblings are ≥ .3 of outrankers in 4 bags (303155 .82, 303262 .43, 301946 .37,
  302767 .33).
- The loss sits with truths that are themselves edit products of another seed (11 of 19). All rows / catalogue rows:
  @25 .18 / .64, @100 .27 / 1, @500 .64 / 1. Their rosters also hold more edit-only rows (median 4,259). For
  catalogue-only truths (8): @25 .75 / .75, @100 .75 / .875, @500 .875 / 1.
- Not artefacts: no outranker carries the truth's metric key; ties are zero in every bag; export and SMILES-path
  records are byte-identical on all 439 catalogue rows checked, truths included (from the review).
- enveda: no truth below rank 6, and edit rows are 1 of its 13 outrankers.
- Same generator in W1's served pools: bench v3 dev C1/C2, 1,580 queries with a scored truth; pools of median 12-14k
  rows, of which 2.4k (e180 C2) to 6.0k (pub C2) are novel; the same 38-edit vocabulary as the roster. Truth's rank
  among known rows (in PubChem, COCONUT, LOTUS or the library) against all rows, under W1's inverse score alone
  (`inv_mean`, a spectral embedding score like A0's) and under W1's stage-1 ranker (`rank_score`). Regime exposed,
  v3_frag. Script `scripts/recall/w1_gen_dilution.py`, output `data/tmp/recall_20261121/w1_gen_dilution.parquet`.

| known / all rows | inv_mean @25 | inv_mean @100 | inv_mean @500 | ranker @1 | ranker @25 | ranker @100 |
|---|---|---|---|---|---|---|
| np C1 (40) | .55 / .225 | .775 / .50 | .95 / .775 | .85 / .85 | 1 / .975 | 1 / 1 |
| np C2 (113) | .619 / .239 | .876 / .469 | .965 / .761 | .726 / .717 | .991 / .982 | 1 / 1 |
| pub C1 (136) | .868 / .544 | .956 / .676 | 1 / .875 | .662 / .662 | .963 / .963 | .993 / .993 |
| pub C2 (770) | .817 / .481 | .935 / .687 | .986 / .861 | .608 / .597 | .977 / .970 | .996 / .996 |
| e180 C2 (521) | .95 / .829 | .988 / .952 | .996 / .992 | .71 / .656 | .973 / .962 | .987 / .983 |

- So the dilution isn't A0's: W1's own spectral score loses as much on the same generator's rows (np C2 @500 .965 to
  .761, against A0's .95 to .70 on np panel bags). W1's ranker brings it down to at most .025 at @25 and .054 at @1,
  and at most .004 from @100 on. The ranker carries non-spectral features: membership (`rank.MEMBERSHIP`:
  in_pubchem, in_coconut, in_lotus, in_library, generated), database prior counts (zero for novel rows), formula
  aggregates, route and seed features. No ablation here separates which of them does the work.
- Design answer (the lead's question). Generated rows can share a first-stage ranking with catalogue rows only behind
  a ranker with non-spectral features. W1's ranker over a spectral score that dilutes like A0's is the direct evidence
  that this works. A0 alone can't merge them on NP-like queries. Options:
  - (i) A0 scores into a W1-style ranker with priors. Evidence above: a cost of about .01-.025 at @25.
  - (ii) A separate, budgeted channel: today's K of catalogue rows by A0, plus K_gen generated rows ranked among
    themselves. Safe by construction for catalogue truths, at the cost of generated reach. Its K_gen depends on
    generated truths' rank among generated rows, which this line didn't measure.
  Size: the 20-bag sample's np drop is .25 at @500 (all-rows 90% interval .55-.85, read.json), not board-weighted. It
  lands on truths that are themselves edit products, which most bench C1/C2 truths are too. Generated reach's board
  value (~.002, amendment 3) is a different unit: board score at an assumed RR.
- The familiarity band (lead's question 224b3a5c), from B0's exact read, in-window np bags: far (train_nn < .4, n =
  305) A0@1k .957 against near (n = 1,623) .992; @3k .987 against .998. The far band doesn't hold .99 at @1k, so
  that's catalogue recall's residual: about .035 on 16% of np bags. Enveda has 3 far bags, all hits.

