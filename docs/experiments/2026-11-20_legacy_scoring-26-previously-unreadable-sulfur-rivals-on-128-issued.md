---
date: 2026-11-20
line: legacy
arm: scoring-26-previously-unreadable-sulfur-rivals-on-128-issued
status: legacy
result: scoring 26 unreadable [SH] rivals on 128 TRAIN lists: frozen c2 q RR@25 .68635 -> .71022 (+.02387), TokenHead .67120 -> .68966; improves 11 bags, ties 117; oracle-formula cohort
topics: c3-absent-truth, writer, eval-protocol
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18394 at b2b89c7b
---
### Scoring 26 previously unreadable sulfur rivals on 128 issued TRAIN lists (2026-11-20)

The open-catalogue and C2 writer together issued 23,399 distinct (bag, key) pairs on 128 measured TRAIN bags with the true formula supplied. The target appeared in 123 lists. All 26 rivals with an unreadable canonical `[SH]` spelling had a recorded C2 trajectory, across 12 bags. The maintained respeller recovered one issued spelling. The remaining 25 used the earliest recorded raw traversal for the same identity. The original frozen reader scored only those 26 rows in 3.52 GPU-s. Independent replay reproduced all 1,132 conditional/prior token pairs and their offsets exactly. [Source and spelling policies](data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/lexical_fill_v1/manifest.json) · [Native file checksums](data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/lexical_fill_v1/publication.json)

Both comparisons retain all 128 bags, assign zero to each of the five unissued truths and tie unreadable rivals with the truth in the canonical baseline. Of the 26 rivals, 23 occur on hit bags. After scoring them, frozen C2 conditional log likelihood (q) improved from .68635 to .71022 RR@25 (+.02387). The existing formula-fold-matched TokenHead without provenance features improved from .67120 to .68966 (+.01846). Each scorer improved on 11 bags and tied on 117. The identities and search coverage were identical in both arms. On the canonical lists the head trailed q by .01515 (20 wins, 23 losses and 85 ties). The paired 95% formula-bootstrap interval for head minus q was [−.05379,+.02033]. These comparisons measure the effect of resolving tied rivals on this oracle-formula TRAIN cohort. Hidden-set ranking and discovery gains remain unmeasured. [Frozen q results](data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/lexical_fill_v1/readout/report.json) · [Frozen TokenHead and paired results](data/aligned/hardneg/v1/sides/c2rank_first128_r2_guarded/lexical_fill_v1/readout/learned_head.json)

