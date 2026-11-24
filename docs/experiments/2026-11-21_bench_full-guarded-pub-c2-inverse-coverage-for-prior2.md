---
date: 2026-11-21
line: bench
arm: full-guarded-pub-c2-inverse-coverage-for-prior2
status: unknown
result: unknown
parent: 2026-11-21 · Clean NP replay admission and channel retention
---
### 2026-11-21 — Full guarded pub C2 inverse coverage for prior2

The prior2 truth-formula roster has 779 bench-v3 pub C2 bags and
7,256,130 physical pool rows. The matched pub release accounts for
7,207,792 of these rows. The same guarded f844f216 checkpoint, EMA step
4805, needs only 48,338 additional drawings and 148,679 pairs across
four bags. Six of the 779 bags have no in-formula candidates and
three more have no labelled truth. Retain all nine as misses in
all-query rank summaries.

The fit's sealed split masks exclude every corpus owner of the 779
truth keys and every owner of the 1,763 ordered query scans. Exact
bench scan order has been verified, and no query scan or truth
owner enters checkpoint selection. The release is independent of
the overlapping W1 donor ranker. A subsequent fusion fit requires
its own donor exclusion or family cross-fitting.

Binding used 12.28 CPU-s and 1.16 GiB peak anon. Delta packing used
24.99 CPU-s at 1.62 GiB peak anon with one worker. Exclusive MLQ
job 22680 succeeded in 47.39 leased GPU-s, above the 15–35 s
prediction. Restoration took 12.70 s and the scorer took 26.46 s.
Publication used 8.78 CPU-s at 0.61 GiB peak anon. The five score
shards contain exactly the same physical ordinal set as prior2,
verified in both directions with no duplicate ordinals.
[Signed release](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub-full/result.json) ·
[Guard and roster census](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/pub-full/census.json)

