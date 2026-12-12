---
date: 2026-12-11
line: v33
arm: measured-first
status: completed
topics: architecture, forward-model, speed
result: 5,355 fold-1 training owners, 69,952/266,953 measurements omitted from the bilateral reader. Measured-first restores 49,346 at the same 128-position ceiling, removing all absence slots from 389 questions. Coverage only.
---

## 2026-12-11 · Should measured ions get first claim on the bilateral peak budget?

[Weak-ion profile](2026-12-11_v33_weak-ion-profile.md) found 66 packed observations without slots on one of eight questions. 55 had at least one strong prediction and 11 had weak support. All were vetoed as absences. The [reader's peak-budget controls](2026-11-20_legacy_stage-1c-intensity-controls-at-the-reader-s-real-peak-budget.md) show the risk of changing mass support accidentally. [Weak-ion locality](2026-11-28_ideate-reach_weak-ion-locality.md) was inconclusive on discrimination from weak tails of older spectra. This experiment measures input coverage. Crucially, Forward already sees the full packed spectra. The expansion gives the [bilateral reader](../ideas/fragment-peak-reader.md) more explicit observed columns.

Fixed-cap control uses the current 64 observed + 64 predicted absences. Opt in to allocate this same 128-column ceiling to eligible measured peaks first, retaining per-scan water filling and precursor separation. Predicted absences use the remainder up to the original 64. No new mass, probability or intensity thresholds. Thus a 130-peak bag trades all 64 absences to recover 64 observed positions. This can remove useful negative evidence. No forced fill. Where too few absences qualify, the new rule may use previously empty space. Independently report the allocation cost of retaining every eligible observation and the original absence allowance via the existing max-obs-peaks setting. No release switches.

Use only the 11 fold-1 pretrain training shards from 35964, 5,355 questions, first four scans, existing pretrain_25k packed spectra. No Forward, predictions, target metrics, development, blind, or test reads. Count by scan multiplicity, verify exact support nesting where the quota binds and check the original eight cases. Predict >5% of owners missing measured peaks, >80% of affected bags multi-scan, >85% of omitted measurements recovered, zero replacement of already selected measurements. Quantify potential loss of absence capacity and change in peak attention cost using actual counts times K and K×P² with absences at capacity. Report eligible measurement weight from the full observed selector, before truncation. No generalization or speed claim.

CPU fixtures and profile only, 0 GPU-s. Minimum imports plus scanning the 382 MiB of serialized training bags and 17 MiB of packed spectra once. No chemical structures, model passes or persistent scratch. Stream 512 owners per shard. Predict 4–16 CPU-s for count and coverage, 6–20 CPU-s for focused synthetic tests, floors ~2.5 and ~3 CPU-s. Expect .8–1.4 GiB resident against .6 GiB runtime plus one deserialized shard, allow 3G, two CPUs, 49s and 55s limits. Keep aggregate statistics only.

### 2026-12-11 · Initial checks and trace prediction

36547 passed 55 CPU tests including hybrid and full gradients, explicit mixed allocations and checkpoint configuration, 13.03 CPU-s and .69 GiB resident. One existing RMSNorm warning under BF16. Rule 4 hashes the peak coordinates and some absence settings. Record the alternative allocation in that digest even on sparse questions where both policies produce identical values. Expect matching historical trace bytes with the default and only the policy field changing on a sparse fixture. Additional CPU trace, packing, prefetch and frozen-cache fixtures, 0 GPU-s. Predict 8–24 CPU-s, ~1.1 GiB resident against ~3 CPU-s imports plus toy model calls and .6 GiB runtime. Cap 3G two CPUs, 51s.

### 2026-12-11 · Training coverage and the cost of reallocation

36545 ran the [training-only census](../../scripts/v33/profile_measured_first.py) on 5,355 distinct owners (roster SHA-256 2bfd48a74527440c9b60b63d52eaba15154b0aefa77d878ab208f5a462af5229). 4.97 CPU-s, 1.01 GiB process peak RSS, .57 GiB resident by mlq. Each weight below comes from the full observed selector. Each query has unit weight and each nonempty scan receives an equal share. Peak weights within that scan use the stored nonnegative values.

| Scans | Questions | Losing observations at 64 | Packed eligible | Fixed exposed | Measured-first exposed | Still missing observations | No absence slots |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,818 | 143 | 44,948 | 40,715 | 44,948 | 0 | 25 |
| 2 | 1,398 | 278 | 62,780 | 49,900 | 59,737 | 82 | 83 |
| 3 | 1,153 | 457 | 77,693 | 54,500 | 70,874 | 121 | 124 |
| 4 | 986 | 505 | 81,532 | 51,886 | 70,788 | 153 | 157 |
| All | 5,355 | 1,383 | 266,953 | 197,001 | 246,347 | 356 | 389 |

Loss affects 25.83% of owners and 89.66% of affected owners have multiple scans. Coordinate sets nested on every bag. Exposure rises 73.80% → 92.28%. Recovery was 70.54% of omitted measurements, below the predicted 85%. The residual 20,606 observations all occur on multi-scan queries. Omitted normalized weight fell from 4.484% to .791% of all question weight. On the original eight questions 275/341 → 339/341, leaving two unexposed measurements. Their prediction strength was not recomputed.

The new allocation reduces potential absence slots 342,720 → 293,374 (−14.40%). Both arms have the same upper bound on total slots for every query. Occupied slots can differ as predictions may underfill the allowance. At K128, d_model 128 and P128, a single unpadded BF16 candidate-by-peak hidden state needs 4 MiB. For an untruncated control on this roster use the existing `--max-obs-peaks 509` with 64 absence slots. At capacity it takes 77,950,884 vs 68,997,066 summed K×P cells (+12.98%) and 10,567,452,540 vs 7,281,383,246 K×P² interactions (+45.13%). At the densest question P573 costs 20.04× the P128 interactions at fixed K. These are unpadded upper bounds on dimensions. They exclude batch padding, model state and matching. They cannot predict device memory or runtime on their own.

36549 passed 46 [allocation](../../tests/test_v33_measured_first.py), trace, cache, host and prefetch checks including six repeated tests, 12.77 CPU-s and .62 GiB resident. Sparse raw outputs and preexisting hashes were unchanged except the opt-in policy digest. The training flag is `--measured-first`. Its value travels in joint_cfg and is honored in training, evaluation and serving. No separate release choice. Retain the default. A matched accuracy read needs to test the value of measured observations against the cost of displaced absences. No score or leakage inference from these counts.
