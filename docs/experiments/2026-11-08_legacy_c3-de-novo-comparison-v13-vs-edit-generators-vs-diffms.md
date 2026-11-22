---
date: 2026-11-08
line: legacy
arm: c3-de-novo-comparison-v13-vs-edit-generators-vs-diffms
status: legacy
result: unknown
moved_from: ABLATIONS.md line 8939 at b2b89c7b
---
## 2026-11-08: C3 de novo comparison: v13 vs edit generators vs DiffMS (completed)

Oracle formula; hit = metric-key match; T = best Morgan Tanimoto. Panel A is novelty-capped (n 77; nearest allowed
DB structure < .65), panel B is matched standard C3 (n 77). Hits @1000 A/B: edit_chim 23/25, edit_gen 16/32,
v13 9/20 (v13@100: 1/10). v13 adds novel truths neither edit arm reaches (112, 573, 1429, 1459; 428). DiffMS-MSG
@100 was capped to one 15-min GPU run: 15 ok queries, 5 hits, all truths in its MSG training set; 1000 draws gained
nothing (n 10); formula validity .35 vs v13 .58; ~27 GPU-s/100 draws vs v13 21.8 GPU-s/query. DiffMS-CANOPUS 0
hits. Decision: do not adopt DiffMS; add v13@1000 as an extra C3 candidate source next to edits, pending MRR@25
under the common scorer. Report `data/tmp/denovo_compare_20261108/REPORT.md`; scripts `scripts/denovo_compare/`.

