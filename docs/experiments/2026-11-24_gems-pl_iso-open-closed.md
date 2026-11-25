---
date: 2026-11-24
line: gems-pl
arm: iso-open-closed
status: completed
result: "IsoFormer 1B scores 267/361 closed truths at top 1, with 554/554 open accepts. Best pooled grid rule yields 69.7% precision, 25.5% closed recall and 5.8% open false accepts; at 10% prevalence precision is 32.0% (95% lower bound 20.8%)."
topics: np-chemistry, eval-protocol, formula-adduct, prior-shift, speed
---

## 2026-11-24 · Actual candidate-context recalibration read

Score all 4,302 contextual hypotheses in the sealed native scorer pack using IsoFormer Stage 1B with the audited frozen Omni backbone. The 361 closed cases and 554 open cases are grouped by physical acquisition and status. Rank all tested positive adduct hypotheses together per case after scoring their distinct contexts. Never mask the truth only after the head. Use the original context-derived 1B score; no GeMS labels or model training. [Calibration population](2026-11-24_gems-pl_calibration-windows.md) · [Scorer pack](2026-11-24_gems-pl_scorer-pack.md)

**Prediction before scoring.** Untuned top-1 closed recall should fall between .55 and .80 and most open cases will admit a pick at the permissive read. Report the full fixed grid of raw-score floors (unbounded, 0, 2, 4 and 6), nonnegative top-two margins (0, .5, 1) and formula grounding (unbounded or .90), plus separate singleton/multiple-candidate and per-source denominators. Atoms, adduct and closed/open context are part of each score. A tie abstains; a singleton can pass a zero margin but cannot prove a positive one. No thresholds from this read certify target-domain GeMS precision. Report hypothetical prevalence .05/.10/.25/1, accepted closed precision, correct closed recall and accepted open false positives.

**Compute.** Mainline full-context scoring uses the maximum actual width for small lists (at most eight, formerly a fixed 64) and 16 units per batch. Count each unique molecule/physical spectrum once then reuse the edge count through both contexts on one lease. Expected 10–24 useful GPU-s; minimum 7 GPU-s for one kinetic geometry count and inference over distinct retained contexts, with the context-dependent pass preserved. Expected 1.5–3.1 GiB device memory (minimum 1.0 GiB), host anon 2.6 GiB (minimum 1.0 GiB), about 60 CPU-s (minimum 5 s for mmap staging and dispatch). Given the small number of contexts, execution plus CPU-heavy cold compilation will likely miss the separate large-scale 80% lease target. This is the explicitly requested held scientific read. Declare 4 GiB host, 5 GiB VRAM, two CPU slots and a six-minute cap. Aggregate under CPU admission only, expected 3 CPU-s with .7 GiB anon maximum, minimum one 4,302-row join and summary.

Queue job `24962` uses snapshot `0969f2688b11` at mainline `fc36e6ae` with the small-list packing correction. Before aggregation, the seven selected CPU fixtures should verify exposure-bound inputs, open/closed context construction, singleton and tie handling, and the existing full-context candidate coverage. Forecast 9 CPU-s, .85 GiB anon peak / .35 GiB minimum, one CPU and 2.5 GiB cap.

### 2026-11-24 · allocator handoff correction

`24962` counted and sealed all 2,692 geometry pairs, then stopped before any scoring. The combined command had initialized CUDA during the count before the IsoFormer reader configured the expandable allocator. Initialize the allocator ahead of the count. Reuse the already-sealed count, after its normal source/basis checks. No candidate, threshold, model, batching or metric changes. The failed attempt used 20 s lease, 26 CPU-s, 1.3 GiB peak anon, 1.2 GiB VRAM and 2% GPU busy. The retry uses the original scoring estimates and declarations because it has yet to instantiate the scorer; analytic geometry cost for this retry is zero.

### 2026-11-24 · Scores and gate

Job `25002` (snapshot `4b746fa900ba`, mainline `d180b017`) scored all 4,302 hypotheses in 1,498 independently packed contexts. `25010` joined every score, found all values finite, and verified 361 truth-present and 554 truth-absent cases. The latter includes all 361 paired controls. The permissive closed read meets the predicted .55–.80 range. Every open case accepts at that rule, including all paired controls and all 62 open singleton cases. Closed top-1 by source is 32/45 NP500, 38/44 W1 public NP and 197/272 held series public NP. Grouping by open-window size gives 22/26 closed on the singleton subset and 245/335 on the multiple-candidate subset.

| Score floor | Margin | Grounding | Closed correct / accepted | Closed recall (of 361) | Open accepts (of 554) | Pooled precision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unbounded | 0 | unbounded | 267/361 (74.0%) | 74.0% | 554 (100.0%) | 29.2% |
| 0 | 0 | unbounded | 235/283 (83.0%) | 65.1% | 214 (38.6%) | 47.3% |
| 6 | .5 | unbounded | 93/101 (92.1%) | 25.8% | 33 (6.0%) | 69.4% |
| 6 | 1 | unbounded | 92/100 (92.0%) | 25.5% | 32 (5.8%) | 69.7% |
| 6 | 1 | .90 | 61/67 (91.0%) | 16.9% | 23 (4.2%) | 67.8% |

The 30 preregistered rules peak at 92.1% closed precision and 69.7% pooled precision in the constructed 361:554 mix. The highest pooled point is also the highest 10%-prevalence point. At hypothetical truth-in-window prevalence .05/.10/.25/1.00 its precision is .185/.320/.566/.920, with fixed-rule one-sided joint 95% lower bounds .114/.208/.414/.821. These bounds are descriptive for each fixed rule and do not correct for choosing a rule after this read. At that same score and margin, adding .90 formula grounding drops 31 correct closed calls and removes only nine open accepts. Even the strictest tested rule falsely accepts 23 open controls. The earlier 95.1% figure conditions on a truth-present, truth-formula NP500 list and a different confidence statistic. This actual single-model context read clears neither the 95% labelling gate nor the throughput target. The data give no GeMS truth-in-window prevalence estimate, and no production labels or new training examples were issued.

The reused count is `scorer-pack-v1/edges.npz` with `count.json`. The 94 scoring batches used width eight and at most 128 acquisition instances, with edge buckets 26,624/40,960/81,920. Scorer time was 34.0 s. The complete lease used 45.6 s wall, 45.8 CPU-s, 2.52 GiB peak anon and 2.44 GiB VRAM against 4/5 GiB declarations, with 3.5% per-job GPU busy and zero MemoryHigh events. Approximately 1.6 s sampled kernel activity is below the 7 GPU-s initial minimum estimate, which included a geometry pass. The production path would need CPU staging and a higher-throughput scoring schedule. The CPU aggregate took .06 CPU-s inside the reporting scope and .43 GiB peak anon. The full CPU command including startup and seven passing focused tests peaked at .54 GiB anon, with fewer than one CPU in use. A repeat at these shapes can plan host/VRAM caps from 2.52/2.44 GiB and an aggregate/test cap from .54 GiB.

Evidence under `data/tmp/gems_pl_20261124/` is `iso-open-closed.parquet` (SHA-256 `2cba6e69f5b32631ce38dd6a073e402b642fafd1d29852d43b17a8fb141ecbb6`) and `iso-open-closed-read.json` (all 30 rules, roster/table/score digests, stratified counts, and usage).
