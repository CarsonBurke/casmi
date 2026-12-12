---
date: 2026-12-11
line: discovery
arm: isomer-coverage
status: completed
result: "38078. 719,719/720,057 labelled isomer pairs ever share a batch. Only 155 pairs reach Morgan2 .80. The fixed sample covers 2,250,116 of 359,521,298 eligible non-fit query–rival pairs."
topics: inverse, retrieval-recall, eval-protocol, training-recipe
code: scripts/discovery/isomer_fit_coverage.py
scratch: data/tmp/discovery_isomer_coverage_20261211/
---

## 2026-12-11 · What same-composition labelled evidence can 38057 actually see?

[38050](2026-12-11_board_isomer-support.md) identified 16,049 fitting owners
whose composition occurs for more than 32 fitting targets. [38057](2026-12-11_discovery_isomer-fit.md)
preserves the 37936 shuffled chunk order. The separate hard support issuer
measures catalogue-negative proximity. Measure the other labelled positives
seen as rivals in a common batch, using only authenticated fit-role
fingerprints and the signed batch-order hash. Include singletons explicitly.
Assess both unique unordered positive pairs and conservation of the closest
R2 competitors (ties included), including ≥.65 and ≥.80 within each owner.
Compute expected inclusion of a specified eligible non-fit rival on its
formula under fixed 32, 24 independent redraws and 24 disjoint rounds.
These are design inclusion probabilities, not evidence of learning.

Prediction: >99% of all same-formula positive pairs ever co-occur after
24 epochs, but >40% of these co-occurrences are missed in a single epoch.
Expect median inclusion of a specified non-fit rival <.02 with the fixed
sample, .2–.4 with independent rotation. No extra ranking, grades or GPU.
Synthetic CPUjob 1 CPU / 2G 25s, 1–4 CPU-s and .45 GiB RSS, minimum .7
CPU-s / .2 GiB imports. Real measured CPUjob 2 CPUs / 3G 37s, expected
3–10 CPU-s and 1.3 GiB RSS vs 1.8 CPU-s / .5 GiB for verifying fit collection
digests and comparing one 256-byte R2 vector per eligible unordered pair.

### 2026-12-11 · 38078 fitting exposure

[Code](../../scripts/discovery/isomer_fit_coverage.py) verified 38057's
exact row and live-mask hashes. [Aggregate](../../data/tmp/discovery_isomer_coverage_20261211/report.json)
63e8936d. 38076 passed three synthetic checks. 38078 required 1.89 process
CPU-s, .86 scoped CPU-s, .52 GiB sampled anonymous and 1.59 GiB peak RSS,
above the 1.3 prediction with validated mmap payloads.

Of 720,057 unordered labelled isomer pairs, 719,719 ever share an update
(99.953%). One epoch exposes 61.45% on average, slightly above the
predicted <60%. 193,111 meet on every pass. 24,267 fitting owners miss
some rival for at least one epoch, including 8,218 whose composition has
at most 32 fitting members. A chunk may straddle a batch boundary.
Among 60,340 owners with any labelled isomer, 60,338 meet a nearest rival.
All 1,723 pairs ≥.65 and all 155 pairs ≥.80 occur at least once.
That gives only 3,196 and 310 owners respectively with such a difficult
labelled opponent among 70,902 queries. The available examples limit this
training signal much more than losing their co-presence in these batches.

For 70,879 owners with eligible non-fit negatives, the existing formula-shared
sample covers 2,250,116 of 359,521,298 query–rival pairs. A single specified
rival has the following inclusion probabilities over possible samples.
Uniform random inclusion does not imply chemically challenging examples.

| Design | Median owner | Mean owner | Pair-weighted | Expected distinct pairs |
|---|---:|---:|---:|---:|
| Fixed 32 reused 24 times | .01037 | .05354 | .00626 | 2,250,116 |
| 24 independent redraws | .22139 | .35115 | .11811 | 42,462,066 |
| 24 disjoint draws until exhausted | .24895 | .41591 | .13406 | 48,196,757 |

It is plausible that broadening training improves generalization if the
model memorizes the small repeated sample. Even disjoint draws would leave
86.6% of possible query–rival pairs untouched. The
[hard intervention](2026-12-11_discovery_isomer-hard-fit.md) samples by
chemical proximity. Its result concerns targeting and weighting. Neither
this count nor that intervention estimates the benefit of fresh draws alone.
