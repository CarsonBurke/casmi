---
date: 2026-11-20
line: legacy
arm: d14-independent-judge-edit-search-first-native-wave
status: legacy
result: edit search wave one on 64 qids: 892 keys outside full .510 order on 63/64 queries from 509 parents; no labels joined, no RR result; D13 rollout 21964 gave 38,912 draws, no head fitted
topics: editsearch-guided, generation
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16987 at b2b89c7b
---
### D14 · Independent-judge edit search, first native wave (2026-11-20)

Switched from F-distilled writer continuation to bounded, judge-verified
edits from the released catalogue and writer drawings. The trial freezes
64 qids by a fixed hash over the signed 2,750-query roster, before reading
any outcomes, and follows the W1 first formula. The first wave is common.
For the second wave, the exchange-rate control and the independent judge
each select up to two parents from it. The judge uses the fraction of
fixed native anchors beaten, with a penalty for disagreement across
eligible members. Each arm uses up to 768 construction checks, at most
24 shortlisted drawings and 16 distinct new competition keys per query
per wave. Menu enumeration precedes the cap and is counted separately.
Final issuance belongs to Astra's existing policy.

Wave one produced **892 keys outside the full .510 order on 63/64 queries**
from 509 parents, with 1,024 native scoring anchors. No labels were joined.
The generator ranked 91,065 exchanges, made 2,477 construction checks
with zero per-product RDKit fallback, and shortlisted 1,469 drawings before
exact-key filtering. The cold proposal pass used 29.71 scoped CPU-s,
1.611 GiB process RSS and .952 GiB anonymous; the sealed warm replay used
8.65 scoped CPU-s, 1.643 GiB RSS and .900 GiB anonymous, with zero GPU in
both cases. The cold pass included construction of 441 missing seed graphs
and additions to the shared metric-key cache. Warm RSS exceeded the 1.5 GiB
forecast. Scope file pages at the anonymous peak were 1.88 GiB while
sealing; the timings do not separate which mapped files were resident.

The scorer must cover new physical drawings and fixed anchors with an
exposure-valid writer-independent judge. The first native head and
hard-negative jobs (21864 and 21952) remained queued at this read. No
verified second-wave or paired RR result, list issuance or submission.
[Predictions](data/tmp/judge_search_20261120/PREDICTIONS.md) ·
[Sealed receipt](data/tmp/judge_search_20261120/prepare.json) ·
[Cold proposal measurement](data/tmp/judge_search_20261120/prepare_v0.json) ·
[Judge contract](docs/history/judge-search-2026-11-20.md).

D13's previously queued rollout 21964 finished before the pivot. It
collected 38,912 draws across 76 training bags, with 295 of 304 measured
prefixes visited and both alternatives visited at 260. It used 17.40 s of
generation wall, 19.18 scoped CPU-s, 1.876 GiB RSS, 1.533 GiB anonymous and
1.631 GiB peak device memory. No continuation head was fitted. Replay jobs
21839 (D6) and the dependent publisher were retired with zero new GPU
attempts for 21839. Physics owns its separately queued terminal teacher
job 21975 and held it when denovo dropped the dependency.
[D13 rollout receipt](data/tmp/denovo_value_20261120/rollout.json).

