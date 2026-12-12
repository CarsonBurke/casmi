---
date: 2026-12-11
line: v35
arm: live-replay
status: running
result: unknown
topics: release, kaggle-serving, eval-protocol
code: scripts/v35/live_replay.py, tests/test_v35_live_replay.py
scratch: data/tmp/v35_live_replay_20261211/
---

## 2026-12-11: live-replay (v35)

### 2026-12-11 · Prediction before the first replay

The [bridge](2026-12-11_v35_live-bridge.md) passed synthetic comparisons.
[Lineage](2026-12-11_v35_lineage.md) found five owners per arm with weak-order
differences when replaying the [37244 CUDA publication](2026-12-11_v35_choices.md)
on CPU. Array equality on a small subset cannot establish rank parity. Subsetting
itself changes the bucket shapes and can split ties. Compare all 845 development
owners, 34,615 slots and 2,053 acquisitions on the original accelerator.

Use only the authenticated 7bf65f43 assignment, corrected 22df6343 observations,
bd417cfa cached V34 nodes, calibration 8d2e6058, fit a30278f8 with cd980dbf
weights and [e1b477c9 supplied Direct order](2026-12-11_discovery_system-incumbent.md).
Take the signed 37056 and b4e813c1 score files as references after inference.
Bind the scorer source, weights, model fields, complete incidence axes and
UID/key digest. No labels, roles, ancestry masks, reserved inputs or hold runs.
No new graph, fragment, Forward or physical basis computations. Issue only
summary counts and errors. This tests the adapter downstream of the signed
evidence, with no throughput or release claim for raw inputs.

Compare the original global scan-major 37244 buckets and whole-grid 37056
readout against the live 16,384-vote blocks in graph-major order, preserving
whole acquisitions and drawing restoration. Use one neural evaluation per
layout. Require every graph–scan key once, with equal peak slices and counts.
Preserve all 18 zero-ion acquisitions. Predict exact order on the original
layout and errors ≤1e−11 on both layouts. Live order is at risk from batch
shape and reduction order. For every arm require no reversal, tie split or
new tie on any owner and no changed ordered top-25 index after technical
slot exchange against the supplied incumbent. Keep the exact tie rule and
report any failure, including changes that leave the returned key set intact.

CPU-only synthetic tests via cpujob, 2 CPUs / 3G / 35s. Minimum ~2 CPU-s and
.4 GiB for imports and one tiny round trip, expected 3–8 CPU-s (.0023 CPU-h)
and .85 GiB RSS. Zero GPU. For the full comparison 37244 used 2.575 s for
5.91M candidate ions across four arms and .432 GiB allocated GPU. Two layouts
need 6.49M candidate ions × four fixed readers plus host transfers. Floor ~1
GPU-s for device initialization, two passes and transfer, ~3 CPU-s for imports,
two input traversals and signed comparisons, .8 GiB host and .45 GiB device.
Predict 4–10 GPU-s, 5–12 CPU-s (.0034 CPU-h), 2.3 GiB mapped RSS, 1.4 GiB
anonymous and <1 GiB allocated GPU. Use lead-owned mlq and gpuscope at priority
2, 2 CPUs, 4G host, 3 GiB VRAM, 27s limit including startup and I/O variance.
