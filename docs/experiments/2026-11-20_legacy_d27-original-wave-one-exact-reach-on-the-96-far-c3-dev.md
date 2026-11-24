---
date: 2026-11-20
line: legacy
arm: d27-original-wave-one-exact-reach-on-the-96-far-c3-dev
status: legacy
result: wave-one edit search on 96 far C3 misses reaches 10 exact truths at 16 novel keys (predicted 3-9), 13 at 32-64, 15 at 128 keys; D24 two-wave reached 21 at the 128 cap
topics: editsearch-guided, c3-absent-truth
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18456 at b2b89c7b
---
### D27 · Original wave-one exact reach on the 96 far C3 dev misses (2026-11-20)

Replayed D14's blind same-W1-formula selection of up to four listed and
four written .510 parents per query on the 96 D24 far C3 full-roster
misses. The one rate-ordered wave sees at most 768 exchanges per query.
Only the development cohort gate and the exact competition key match
use evaluation labels. No second wave, spectral analogue parents or
candidate scoring enter the pass.

| Materialized drawing cap | Novel key cap | Mean realized keys | Exact hits / 96 |
|---:|---:|---:|---:|
| 24 | 16 | 14.24 | 10 |
| 128 | 14 | 13.51 | 9 |
| 128 | 16 | 15.40 | 10 |
| 128 | 32 | 30.40 | 13 |
| 128 | 64 | 59.40 | 13 |
| 128 | 128 | 104.43 | 15 |

The original D14 budget reaches 10 truths, one above the predicted
3–9. The wider version reaches another five at 104.43 mean keys.
D24's broader two-wave search reached 21 under the same 128-key cap.
That comparison does not isolate the contributions of analogue parents,
cross-formula parents and the continuation wave.

The pass used 761 parents, inspected 14,742 constructions and
shortlisted 11,137 drawings with zero fallback products.
The registered caches left three chunks of new metric keys to
certify. The job used 47.94 scoped CPU-s, about 38 s wall, 1.64 GiB
main RSS and 1.36 GiB scoped anonymous. CPU use was below the
cold-work floor forecast because the proposed drawings largely
reused exact certificates. No sealed-panel access or GPU work.
[Predictions](data/tmp/denovo_wave1_reach_20261120/PREDICTIONS.md) ·
[Exact reach receipt](data/tmp/denovo_wave1_reach_20261120/result.json).
