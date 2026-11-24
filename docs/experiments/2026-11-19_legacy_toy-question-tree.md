---
date: 2026-11-19
line: legacy
arm: toy-question-tree
status: completed
result: adaptive question tree fails its gate: distant binary top-1 .623 (forecast .80-.93), full-bucket top-1 .053, MRR@25 .103 at full scale vs writer PMI .656 and f0 .665 on 685 clean K1; not incorporated
topics: toy, likelihood-q
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11260 at b2b89c7b
---
### toy-question-tree (2026-11-19, completed)

Can adaptive questions about graph connectivity identify a spectrum's source? Train a direct ridge spectrum-to-Morgan predictor at 4,096/8,192/16,384/32,768 distinct labelled structures, including a held-back 20% calibration partition. Pick 512 bits on the smallest prefix. Split each same-formula candidate set by predictability times balance. Each branch uses a Gaussian likelihood ratio conditioned on the previous two answers and divides probability according to the remaining key counts. Data are wpack2 training roles, excluding v3 held-out structures and twins. Primary read is 685 clean K1 queries, 170 NP-like, with the exact writer and forward acquisition bags. Each full formula bucket includes the absent truth. Measure expected top-1 and tie-averaged MRR@25.

On the 284 queries with a mirror-filtered same-mode reference for the truth and a measured rival, a structurally distant binary contest had predicted tree top-1 .80–.93 and measured .623, reference .984, f0 .986 and holdout writer PMI .989. Nearest measured rivals reduced tree top-1 to .482, all measured rivals to .127 (median 28 keys), and the full bucket to .053 (685 queries, median 712 keys). Supplied exact answers identified 684/685 full-panel truths uniquely, tying one other key on the remaining query. Tree MRR@25 through the training prefixes was .072/.092/.098/.103 on the full buckets. At full scale it was .107 with no answer history, .071 for uniform keys, .506 for writer own, .656 for writer PMI and .665 for f0. f0 had five holdout-adjacent warm-up draws. Correct versus matched wrong bags gave +.120 binary top-1 on 183 swappable distant contests, +.000 when all measured rivals competed there. The late answers assigned the true branch less log probability on average than its prior key count. This tree fails its identification gate even where the measured information nearly separates the test set. No incorporation.

The original draw contained 101 empty fingerprint labels. Correcting eligibility also changed sample membership and question selection. Job 21483 is superseded. Preregistration, corrected reads and receipts are in `data/tmp/toys_20261119/astra/{NOTES.md,REPORT.md,question_*}`. Code is in `scripts/toys/question_{data,model,run,read}.py`.

