---
date: 2026-11-21
line: recall
arm: amendment-c3-reach-traced-on-w1-s-pipeline-roster-v2-s-edits
status: legacy
result: C3 reach: stage-1 gap is writer-only truths (pub C3 shortlist .744, cut .024, written-only .109, nowhere .126); np panel mass cap is 2-decimal library precursors (np @1k .951, in-window .9865); unreached C3 worth ~.002 board
topics: retrieval-recall, c3-absent-truth, generation
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 27906 at b2b89c7b
---
### Amendment 2026-11-21 (3): C3 reach traced on W1's pipeline; roster v2's edits against it; the np panel's mass cap

Asked by the lead (omni-full's `recall_by_pool`: pub C3 .85 in pool against .74 scored by stage 1, e180 .89 against
.24). Regime: bench v3 dev (2,750 eval queries), W1's served stage 1 (`data/eval_v2g/pool.parquet`, full stage-1 table
`ranked_v3_frag_hn_nosid`, shortlist top 500); roster v2 eval C3 bags (bench qid = roster `local`); all CPU.
Scripts `scripts/recall/c3_trace.py`, `scripts/recall/c3_edit_reach.py`; per-query outputs
`data/tmp/recall_20261121/c3_trace_bench_v3.parquet`, `c3_edit_reach.parquet`.

- `recall_by_pool`'s in_pool is the truth key among bench rows, which are W1's shortlist plus c2's written rows
  (pool_row -1, no stage-1 score by construction; the two sets are disjoint). The gap is writer-only truths, not a
  stage-1 drop.

| cell | n | W1 shortlist | in W1 pool, cut at 500 | c2-written only | nowhere |
|---|---|---|---|---|---|
| pub C3 | 585 | 435 (.744) | 14 (.024) | 64 (.109; 2 also in the pool) | 74 (.126) |
| e180 C3 | 464 | 111 (.239) | 0 | 302 (.651) | 51 (.110) |
| np C3 | 97 | 95 | 1 | 1 | 0 |

- The 14 cut pub truths are NP-seeded edit products from weak seeds (median 2.5 organisms), stage-1 ranks 510 to
  10,597 in pools of 6k-64k rows; a 1,000 / 2,000 shortlist would hold 4 / 9 of them.
- Roster v2's served edits, truth judged by the served rule (metric key; `label_truth`): pub 366/585, np 84/97, e180
  0/464, query for query the set W1's NP-seeded generator reaches. W1's guided generation (database seeds by Tanimoto
  to the top stage-1 candidates; not in roster v2) adds pub 83, np 12, e180 111.
- Roster v2's `is_truth` (catalogue row, or InChIKey14 if uncatalogued) misses 3 of 585 pub C3 regenerated truths:
  tautomers under another InChIKey14 (2), and a product whose InChIKey14 is the truth key but is absent from
  `db/structures.parquet` (1). No disagreement otherwise. A stereo-free element-graph hash prefilters the metric-key
  check exactly on W1's pool (913 of 913 truth rows under another InChIKey14 share the truth's).
- np panel cap (B0: 72 of 2,000 truths outside the window): precursor precision. Their bags' scans are 87% at most
  2-decimal precursors (in-window bags 38%): high-res library records (riken, gnps, mona, massbank) rounded to 0.01,
  i.e. 10-25 ppm below 500 Da against the 10 ppm window; the bag median ignores a precise scan where one exists. The
  Kaggle test input is timsTOF with 4-decimal precursors (379 of 400 molecules; 20 at 3 decimals; 1 at 2), so the
  board lacks this cap; the np panel's absolute recall is understated by ~3.6 points at the mass step.
  B0 served A0 on np, all 2,000 bags / the 1,928 with the truth in the window (the board-transferable read):
  @1 .196 / .203, @25 .7085 / .735, @100 .866 / .898, @500 .938 / .973, @1k .951 / .9865, @3k .9605 / .9964.
  (enveda: every truth in its window, unchanged.)
- Value for the board: C3-like truths are ~.063 of it; the pub reach gap reachable by nothing is .126 of C3, worth
  ~.002 at an assumed C3 RR of .3. No further generated-reach work proposed in this line.

