---
date: 2026-12-11
line: v35
arm: live-bundle
status: running
result: unknown
topics: eval-protocol, neural-ranker
code: scripts/v35/live_bundle.py, tests/test_v35_live_bundle.py, tests/test_v35_bundle_emission.py
---

## 2026-12-11: live-bundle (v35)

### 2026-12-11 · Before the checks

The [bridge package](2026-12-11_v35_live-stage.md) loaded in isolation but passed no acquisitions to the reader. The [roster](2026-12-11_v35_live-roster.md), [literal store](2026-12-11_v35_live-store.md), [wide reader](2026-12-11_v35_live-wide.md) and [score bridge](2026-12-11_v35_live-bridge.md) worked separately on synthetic examples. The [replay audit](../reports/current-replay-2026-12-11.md) identifies operator-supplied exact search, inverse, writer and Direct dependencies. No earlier live-bundle experiment found.

Can a single isolated program use a full supplied roster and its literal winning drawings to produce a local CSV? Extend the exact CPU package a1a635c6 with source only. Keep frozen V34 and V35 contents verifiable and retain the original three physical and four neural arms. Require a separately held manifest digest. Predict two independent builds on identical synthetic inputs will match, every loaded local module will originate under the staged root, and changed or missing dependencies will fail before prediction. Exercise a genuine temporary molecule store, aliases, explicit fallback and the complete score-to-CSV path with synthetic assets. Compare with independently checked expected owners, ranks and literal drawings. Include opt-in wide ties when the supporting adapter is available. No actual checkpoints, observations, held results or external release.

Two admissions per synthetic test file through cpujob with 2 CPUs, 4G each, 54s limit, zero GPU. One isolated import plus small tensors and file checks require about 3 CPU-s and .65 GiB RSS per run. Predict 6–16 CPU-s (.0045 CPU-h) and 1.6 GiB RSS including subprocess. A second pass covers fixture or implementation corrections. Retain this record and tests only.
