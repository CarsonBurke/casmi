---
date: 2026-12-12
line: discovery
arm: cluster-train-order
status: completed
result: "42327 all 929,280 TRAIN slate positions certified width ≤3, maximum 60 live Bell states, 127,575 orders from prior schedules, no validation positions."
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/cluster_train_order.py, scripts/discovery/cluster_train_order_build.py, tests/test_cluster_train_order.py
scratch: data/tmp/discovery_cluster_train_order_20261212/
---

## 2026-12-12: Preserve connectivity on every contrastive FIT slate

Searches 42212, 42265 and cluster-train-order found [.866061 vs .848872 on 4,008 held owners](2026-12-12_discovery_cluster-circuit.md) and no indexed 42265 read. Extend [42102](2026-12-12_discovery_cluster-held.md) to 61,952 training owners and 929,280 original physical positions selected by the signed [42050](2026-12-12_discovery_poly-rivals.md) policy. Reuse every existing FIT positive schedule and validation schedule by graph ID and by identical ordered typed topology. Drawings from held positions serve only as deterministic graph inputs. No validation position can enter the train output. Maintain sorted flat physical slots, direct graph addressing, and exact original bond order. Never expose schedule origin, address or forced status as learned inputs. Predict >99.99% width ≤3 and peak Bell-message cost under 160. Name exceptions before circuit compilation. Keep circuit program generation separate to avoid repeating it. Read live register extremes from the compiler outputs when issued.

CPUjob four CPUs 5 GiB 120s .012–.034 CPU-h 3.0 GiB RSS 1.9 GiB anonymous vs 42102 10.08 CPU-s 1.93 GiB RSS, ~7s fixed menu and native import + 660k new orders and 22M vertex/24M edge replay at the 42074 and 42091 rates. Compact arrays ~85 MB plus 11×8 B schedule stats per distinct new topology, two prefix addresses and nearest-neighbor gathers per endpoint. Integrated profile first 1,024. Fixtures one CPU 2 GiB 36s .001–.004 CPU-h .95 GiB RSS vs import and JIT.

### 2026-12-12 · TRAIN projection

42324 fixture passed 4.99 pytest s .61 GiB anonymous. [42327](../../data/tmp/discovery_cluster_train_order_20261212/receipt.json) signed ab6bf267f09bae25a320b2f7d449874b3be9ff009b717b630200287d6487a67a. 25.75 CPU-s 2.53 GiB RSS 1.20 anonymous. First 1,024 new schedules .024 s with warm JIT. 118,775 prior native graph IDs after merging 42074 FIT and 42102 held. Of 790,380 native TRAIN graph IDs, 73,510 appear directly in these prior schedules. 108,276 positions reused by native ID and 19,299 additional positions by identical ordered typed topology. Computed 661,708 new orders. Independent replay verified 22,104,731 local separators against clique fill and 24,034,305 original directed endpoints. All 929,280 positions certified, widths 1/2/3 counts 1,899 / 922,976 / 4,405. Largest drawing has 94 atoms, largest edge count 106, peak live Bell message cost 60. Total Bell volume 73,678,534. No exceptions to the compiler width limit of three.

The sorted physical output has position hash b1481a427e7a257a687cabf3de4c27472aff6839e520c11399cece3fab70a594. Use searchsorted with exact equality on the 61,952 × 15 ranked TRAIN matrix of hash 4e8be5671a1a022021067f4f57c7918b34670c0aa9d2159bef51096ffd8a3cca, owner rows hash a45aadb24b3c7d81d607a1696e00cfccc8758a8be146025bbc79e1d883d06788. Positive and validation axes checked against 42074 and 42102. Independent static review confirmed that deterministic schedule reuse introduces no held positions or origin fields in the output. Program packing and model performance are separate reads.
