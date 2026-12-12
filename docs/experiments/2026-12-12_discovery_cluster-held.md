---
date: 2026-12-12
line: discovery
arm: cluster-held
status: completed
result: "42102 held FIT 60,120 slots, all widths certified ≤3. Reused 6,057 native ID orders plus 894 additional typed topology aliases. All ordered endpoints and separators replayed."
topics: architecture, forward-model, neural-ranker
code: scripts/discovery/cluster_held.py, scripts/discovery/cluster_held_build.py, tests/test_cluster_held.py
scratch: data/tmp/discovery_cluster_held_20261212/
---

## 2026-12-12: Match the signed validation competitor exposure

Searches 42050, 42085 and cluster-held found [FIT competitors](2026-12-12_discovery_poly-rivals.md), [connectivity compiler](2026-12-12_discovery_cluster-circuit.md) and no existing held projection. Apply [42074](2026-12-12_discovery_cluster-order.md) to the held 4,008 by 15 validation slots authenticated against 42050, preserving original FIT flat positions in ascending order. Reuse all existing FIT graph IDs and identical ordered typed bond schedules before computing missing orders. Check all original lengths, directed endpoints and separator sets. FIT internal validation only, 477 forced answers. Do not expose rank, insertion status, reused status or schedule origin as reader inputs. Predict 60,120 live slots, >4,008 reused slots, >99% width ≤3. Report tails for compiler handling. No evaluation or accelerator use.

CPUjob two CPUs 3 GiB 53s .002–.007 CPU-h 2.25 GiB RSS 1.2 GiB anonymous vs ~6 CPU-s to authenticate native FIT and menu axes, 42074 JIT cache and ~1.5M vertices for new schedules + replay. CPU fixture tests one CPU 2 GiB 38s .001–.005 CPU-h 1.2 GiB RSS vs .6 GiB imports and JIT on tiny fixtures.

### 2026-12-12 · Compiler inputs

42100 initial four tests passed in 8.20 s, .64 GiB anonymous. 42102 [signed build](../../data/tmp/discovery_cluster_held_20261212/receipt.json) 99155ae7c9ffcb85538d024f3570a7790fa224202d0a976f58384a0a7be3e0ad. 10.08 CPU-s 1.93 GiB RSS .72 GiB anonymous. 58,465 native IDs on 60,120 positions. Matched 5,650 existing IDs on 6,057 positions, including all 4,008 retained answers. Reused prior orders on 894 more positions by complete ordered typed topology and local atom count. Computed 50,534 distinct new orders. 116 width one, 59,692 width two, 312 width three. All minimum widths certified by matching minor lower bounds. 4,802,632 total Bell output states, sum of per-graph peaks 705,402, maximum 60. Original ordered local endpoints verified on all 1,563,450 edges. All 1,436,615 separators matched independent stack elimination.

cluster_held.load() gives an ascending physical position vector. Map via searchsorted and check equality at every requested address. Receipt slate digest ee5c56579e2c7fbc41bdf6eb803cd8220b166a9f28cbe262b9357360c29736f0 binds the 4,008 by 15 int64 matrix in 42050 rank order, before sorting physical addresses. Static review confirmed selection and exact-ID preference. The validation menu conditionally includes the answer. Performance on this exposure does not measure missing nominations.

### 2026-12-12 · Alias and bound regression fixtures

42107 all six CPU fixtures passed in 5.87 s with .60 GiB anonymous, including reversed endpoint order at equal atom count requiring a new schedule and distinguishing exhausted exact proof budgets from width exclusions.
