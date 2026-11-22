---
date: 2026-11-20
line: legacy
arm: frozen-v4-400-query-t4-budget-before-publication
status: legacy
result: projection only (not a measurement): frozen v4 400-query T4 wall envelope 2,010-5,515 s (0.56-1.53 h) vs 11,960 s issued run, conditional on staged assets and at least six prediction threads
topics: kaggle-serving, speed
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18836 at b2b89c7b
---
### Frozen v4 400-query T4 budget before publication

The frozen run issued all 400 lists at 11,960 s. The 40-query source
profile uses the same scorer, checkpoints and output policy. The
workload scale is 694/75 inverse blocks (9.25), 46/5 guided inverse
blocks (9.20), 31,796,953/3,481,829 guided window memberships (9.13),
200,000/20,000 forward shortlist rows (10), 1,213/122 acquisitions
(9.94), and 400/40 placement queries (10). Blocks proxy for pair
counts because the full T4 trace does not contain a pair census.

| Device term | 5090 kernel-s on 40 queries | Device scale and work | Projected T4 kernel-s |
|---|---:|---|---:|
| Initial inverse | 13.00 | 9.25 × 3.22–5.60 | 388–674 |
| Guided inverse | .768 | 9.20 × 3.22–5.60 | 23–40 |
| Forward and peak readout | .840 | 10 × 3.22–5.60 | 27–47 |
| Writer with reusable compiler archive | 6.98 | 10 × 3.22–5.60 | 225–391 |

The factors are 209.5/65 for dense FP16 tensor output with FP32
accumulation and 1,792/320 for peak device memory bandwidth. They
describe equal-utilization sensitivities. Turing kernel selection,
FP16 versus BF16, launch/capture costs and host copies can move the
measured result outside that span. Copies are separate: at 1–2.5
times the local copy time per work unit, budget 12–30 s for initial
inverse and 3–8 s across the other stages. The sampled initial
cross-projection count alone gives a T4 arithmetic floor of about
43 s (302.27 TFLOP × 9.25 / 65). It excludes towers, attention,
fragment pooling, all host work and transfer. The fitted wall
envelope preserves serial stage boundaries, with overlap allowed
inside each mixed GPU/host stage.
[NVIDIA T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) · [NVIDIA 5090 architecture](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) · [Warm local device counters](data/tmp/pipefast_20261120/baseline/gpu-activity/stages.jsonl)

| Serial budget item | 400-query wall-s | Basis |
|---|---:|---|
| Setup, conversion and retrieval | 50–90 | Frozen v4 measured 83 s |
| Initial edits and merge | 160–390 | Local 15–22 s × 9.24 work, then historical v4 ceiling |
| Initial inverse after cache resolution | 520–970 | Device band, copies and local warm collation residual with 1–2× host-time sensitivity |
| Catalogue resolution and off-catalogue chemistry | 140–520 | Local cold-append profile, plus uncertainty from actual mount I/O and the generated keys that still miss |
| Library features | 75–765 | Local 6.5–8.4 s × 10; unchanged v4 host ceiling |
| Analog search and features | 180–880 | Local 18–21 s × 10, with the projected index present; keep the former v4 interval as a conservative upper case |
| All three LightGBM passes | 130–280 | Measured 6/8-thread serving, × 9–10 rows with host-speed allowance |
| Guided seed windows and packed selection | 50–200 | Staged 5.50 s × 9.13; allow mount and CPU variation |
| Guided edits and merge | 105–155 | Frozen v4's 148 s after seed selection |
| Guided inverse and evidence | 65–200 | Joint device band and local producer, plus the host analog evidence interval |
| Forward and peak readout | 180–380 | Local 18.29 s warm forward × 10 as host-sensitive baseline; old v4 interval about 350 s |
| Writer and placement | 340–640 | 225–391 s device service plus scaled local host residue, one restore and placement setup |
| Issued-list serialization and final keys | 15–45 | Local metric-key phase and v4's 34 s after writer |
| **Total** | **2,010–5,515** | Scenario envelope, not a confidence interval |

This conditional 0.56–1.53 h estimate assumes the qualified packed
guided asset, full exact-record inverse catalogue, native-equivalent
entropy index, T4-local writer compiler archive, and at least six
effective prediction threads. On the old ranker host behavior alone
the two full-pool passes cost 1,542 s, so replace the row in the
envelope if the kernel lacks that thread budget. A catalogue mount
can dominate if remote random access constrains the cache reader.
The high end deliberately retains 765 and 880 s for the uncertain
library and analog terms. The mount, archive and host assumptions
have to be checked in any eventual T4 replay.

Persisted inputs already qualified locally include the 94 MB
writer compiler archive (fresh-run writer service 66.53 → 17.72 s
plus .79 s restore, exact tables and lists), the shared canonical
drawn graph store and the staged 23.61 GB guided fingerprints
(8,800 exact seeds). The full inverse catalogue is still being
sealed. A cold prebuilt run is expected to reuse these assets.
Off-catalogue edits, new model shapes and the actual Kaggle mount
can still add cold work. Publisher 22091 is held. No upload was
started for this estimate. The next warm candidate is the
library/analog host path, with the prebuilt entropy index removing
the index-build part before measuring its remaining search and feature work.
[Frozen v4 run](data/tmp/insert_20261119/v4_out/casmi-w1-writer.log) · [Local ranker timings](data/tmp/pipefast_20261120/serving-rankers.json) · [Writer archive parity](data/tmp/pipefast_20261120/writer-cache/parity.json)

