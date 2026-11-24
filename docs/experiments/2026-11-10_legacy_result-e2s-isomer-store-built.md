---
date: 2026-11-10
line: legacy
arm: result-e2s-isomer-store-built
status: completed
result: E2S isomer store built: 90,821,723 of 91,048,415 DB rows in 2,925,791 formulas; 87.6% of truth-present eval truths have >=64 isomers; stored-kNN hard draws 23.7M/s on one thread; 0 blocked rows in 319,569 draws
topics: generation, compute-infra
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9963 at b2b89c7b
---
### Result: E2S isomer store built (2026-11-10)

Source: `data/tmp/e2s_20261109/isomers/REPORT.md`; store `data/e2s/isomers` (32 GB, memory-mapped).
- 90,821,723 of 91,048,415 DB rows in 2,925,791 formulas (agent predicted 1.0 to 1.5M); .41 % tautomeric
  duplicates (predicted 2 to 4 %). A structure's formula holds a median 1,063 others.
- Coverage: 93.7 % of corpus structures and 87.6 % of truth-present eval truths have 64 or more DB isomers.
- Hardness (median anchor-to-row Tanimoto): uniform .16, `mined` .219, `hard` .289, stored-kNN hard draws
  .347, exact 8 nearest .44 (.51 on eval truths).
- Throughput, one thread: random 4.2M draws/s, stored-kNN hard draws 23.7M; on-demand hard scans 40 to 70k and
  `draw_multi` 31k miss the 200k target (measured on a partly cold cache).
- Masks block 1,019,536 rows (held-out identities, served-shortlist rows, 64 nearest isomers of each held-out
  structure); 0 blocked rows in 319,569 distinct draws. 26 % of training anchors lose at least one of their 16
  nearest isomers to the mask.
- Not re-reviewed after the nine review fixes (tests only). Scratch `data/tmp/e2s_20261109/isomers/map` (26 GB)
  is needed only to rebuild.

