---
date: 2026-10-07
line: legacy
arm: spectrum-guided-c3-generation-through-stage-2
status: completed
result: spectrum-guided C3 generation (top 20 PubChem seeds/edit): C3 recall np .866 -> .990, pub .624 -> .766; stage 2 0.5225 -> 0.5406 (+0.018, 90% +.000..+.034, p .95), all C3 (np C3 .207 -> .296) at some C2 cost; kernel +~60 min
topics: generation, editsearch-guided, c3-absent-truth
moved_from: ABLATIONS.md line 1463 at b2b89c7b
---
### Spectrum-guided C3 generation through stage 2 (2026-10-07)

`casmi.generate.guided` (rankfold worktree): per query and guided edit, the 20 database structures of the
edit's mass window (any source, PubChem included) most similar to the query's top stage-1 candidates are
seeded, and their products enter the pool (`data/eval_v2g/pool.parquet`). The chain `data/tmp/guided/chain.sh`
rescores the new rows, then refits stage 1, the shortlist, fwd-v2 dump, readout and 8 jittered stage-2 fits.
C3 eval queries drop seeds that exist only because the truth is known (`c3_seed_exclusions`), as the
NP-seeded generator does. The references are the query's own stage-1 candidates, not the truth.

| | readout chain (`data/eval_v2`) | guided pool (`data/eval_v2g`) |
|---|---|---|
| C3 candidate recall, np / pub | 0.866 / 0.624 | 0.990 / 0.766 |
| stage 1 headline | 0.4705 | 0.4888 |
| stage 2, mean of 8 jittered fits (sd) | 0.5217 | 0.5404 (0.0017) |
| stage 2 bag of 8, paired (`val2_pool.log`) | 0.5225 | 0.5406, **+0.018** (90 % +0.000..+0.034, p 0.95) |

- The gain is all C3. np C3 weighted MRR goes from 0.207 to 0.296, and pub C3 from 0.130 to 0.195. The
  extra candidates cost np C2 0.879 -> 0.852 and pub C2 0.681 -> 0.667.
- The earlier `val1.log`/`val2.log` in `data/tmp/guided` are invalid. They joined against the default pool,
  which drops the guided rows, and showed a tie. `val2_pool.log` passes `--pool data/eval_v2g/pool.parquet`;
  the baseline's missing rows count as unranked.
- It is the largest offline stage-2 gain since the readout. It is still not on the LB, and three offline
  gains in a row have failed to reach it. The kernel would need guided generation after stage 1, then
  rescoring and a second stage-1 pass; its kernel time is not measured yet.

Decision: adopt into the v8 system, and submit when it is assembled.

**Kernel integration (2026-10-07, engineering, CPU).** `casmi.submit.ranker_scores` runs the guided pass
between stage 1 and stage 2 when guided stage-1 boosters are staged (`data/models/ranker_g`,
`build_assets.py --ranker-guided`). It picks references from stage 1, generates products, merges them as
`casmi.eval.pool --guided` does, scores only the new rows and reruns the guided stage-1 ranker on the
grown pool. CPU tests: 265 passed. On the 400-query placeholder test (5.6M pool rows, 4 loaded cores),
guided generation took 698 s and gave 362k new rows (+6.5%). Seed selection was 670 s of that, almost all
fingerprinting; ordering queries by mass cut it from 948 s with identical products. Estimated Kaggle cost
is about +60 min, about 175 min in total. k and refs barely change it: every structure in the window is
fingerprinted whatever their values. Before a submission: fit the stage-2 boosters on the guided pool
(one model; the +0.018 headline is a bag of 8 jittered fits, and a single fit gave 0.5415) and a
`run.sh` rehearsal. Logs: `data/tmp/guided_kernel/`.

