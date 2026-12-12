---
date: 2026-12-11
line: v35
arm: live-replay
status: completed
result: "37585 reproduced all seven signed controls bitwise on the global layout. Six live CUDA blocks changed no weak order or ordered top-25 positions across 845 owners and 34,615 slots. Maximum absolute error 7.11e−15 using cached evidence."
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

### 2026-12-11 · Frozen implementation

37575 passed [four synthetic controls](../../tests/test_v35_live_replay.py).
They compare independent global and live reductions on a scrambled schedule
under one and two workers, reject missing, split or repeated grids, and
detect one nextafter step breaking a tie at rank 25. Scope CPU 1.888 s,
process RSS .872 GiB, .451 GiB sampled anonymous, .498 GiB including pages.

[The replay](../../scripts/v35/live_replay.py) SHA-256
`13029844ff219b308e9832bd62208729006fd04cb0c58d30fb0c14b930208271`
uses the measured scan owner mapping and ascending scan IDs within each slot.
The ordering of opaque acquisitions and the Direct UID ordering differ.
The live reader revision a82fabc3 checks that any given graph row carries
one consistent key. The comparison uses the complete technically supported
slot set, without ancestry routing. Count adjacent weak-order violations
in reference order separately from mismatched ordered key positions.
The original and live paths read the same cached physical basis before
applying the signed matrix products and scan means. Both use the four CUDA
models in double precision after the original float32 normalization.

### 2026-12-11 · Full CUDA result

37585 succeeded. The [8,484-byte aggregate report](../../data/tmp/v35_live_replay_20261211/report.json)
has SHA-256 `9225ce7670b6cdcca1a2a0d6f8b03e417cae89f5fc34a3979c31d03d81b574b5`.
The global control reproduced every signed slot score bitwise. The six
graph-major blocks contained 16,236, 16,284, 16,277, 16,368, 16,359 and 2,583
unique pairs. All 84,107 pairs and 3,245,385 candidate ions were accounted for,
with unchanged scan counts and all 18 zero-ion scans voting. Each of the
seven live readouts preserved every owner’s weak order and every emitted
top-25 position. No tie was created, broken or reversed.

| Live readout | Slots with different bits out of 34,615 | Maximum absolute error | Adjacent reference ties |
|---|---:|---:|---:|
| Raw | 0 | 0 | 129 |
| Conditional | 1 | 2.22e−16 | 118 |
| Shared | 2 | 4.44e−16 | 118 |
| Unary | 2,635 | 7.11e−15 | 119 |
| Pooled | 2,690 | 3.55e−15 | 119 |
| Full | 2,273 | 5.33e−15 | 119 |
| Context | 2,295 | 3.55e−15 | 119 |

The change in reduction layout is consistent with the observed last-bit
differences. This comparison does not isolate the kernel responsible. The
aggregate agreement is specific to this CUDA execution and the supplied
roster. The earlier CPU discrepancy remains. Both layouts used authenticated
cached measurements and physical basis vectors. This verifies the bridge
from those inputs through ranking. It leaves grouped raw packing, fresh
Forward execution, candidate selection and final packaging untested here.
No grade, leaderboard comparison or eligibility decision follows.

The job took 4.211 s inside the replay, 3.548 scope CPU-s after imports and
4.552 process CPU-s. Peak process RSS 2.061 GiB, sampled anonymous 1.083 GiB,
scope peak including file pages 2.704 GiB. CUDA allocated .400 GiB and
reserved .461 GiB. The queue measured 1.2G resident against 4G declared.
Size a comparable follow-up near 2G host using the measured anonymous
working set. The global call ran first in 1.419 s and the live call second
in .680 s, including different work and warmup. These timings do not
establish a speed ratio. The command was

```sh
mlq submit --json --name casmi-v35-live-bridge-845 --cwd "$PWD" --priority 2 \
  --memory 4G --cpus 2 --vram 3G --time-limit 27s \
  --env XDG_RUNTIME_DIR=/run/user/$(id -u) \
  --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- \
  "$PWD/scripts/host/gpuscope" --mem 4G --vram 3 --time-limit 27s -- \
  env CASMI_SRC="$PWD/src" PYTHONPATH="$PWD/src:$PWD" POLARS_MAX_THREADS=2 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PWD/.venv/bin/python" -m scripts.v35.live_replay \
  --source-sha256 13029844ff219b308e9832bd62208729006fd04cb0c58d30fb0c14b930208271
```

The replay refuses to overwrite the recorded output.
