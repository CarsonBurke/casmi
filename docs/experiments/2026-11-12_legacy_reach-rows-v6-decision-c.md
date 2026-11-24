---
date: 2026-11-12
line: legacy
arm: reach-rows-v6-decision-c
status: legacy
result: reach rows v6 vs v5 on 44,465 owners: truth generated .852 (v5 .851), database matches missed .54% (kill line 5%), 0 lists cut short (v5 591); 6.4 min wall at 8 workers; serving 0.057 CPU-s/query
topics: generation, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10934 at b2b89c7b
---
### Reach rows v6, decision C (2026-11-12, agent e2s-reach; job 19878; `data/tmp/reach_20261111/{predictions.md,compare_parts_c.txt}`)

Reach rows v6 (deterministic work budget of 16 exchanges per product instead of a clock, exact masks via the
skeleton certificate, database rows matched by graph equality as drawn or as canonical tautomer, tautomer
pairs kept), parts 0-10 vs v5 `wide_cond_lift`, 44,465 owners: database matches missed 0.54 % main / 0.47 %
wrong-formula (kill line 5 %); truth generated for .852 of owners (v5 .851); 0 lists cut short (v5 591); 2.5
extra tautomer rows per owner (2 owners lose the truth past place 300 to them); 0 rows claimed twice, 1 of
12.36M old rows missing. Cost <= 0.38 CPU-h, 6.4 min wall at 8 workers (pred 5-9 min); RDKit products 1.28
per owner. Serving 0.057 CPU-s per query with stored seeds (was ~0.4 locally / 1.2 on Kaggle). Full build
(~1.75 CPU-h vs ~1.4 minimum) waits for the skeleton-definition switch so it is built once.

