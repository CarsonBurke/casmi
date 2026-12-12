---
date: 2026-12-11
line: discovery
arm: assembly-custody-audit
status: completed
result: "Static audit of 845-owner measured issue. Six masks require archived byte equality, two covering 502 owners route to fresh fits. Donor load rechecks membership only against pinned collision evidence. No replay or grade."
topics: eval-protocol, data-sources
---

## 2026-12-11 · Score-independent source review

[Donor inventory](2026-12-11_discovery_system-donors.md) reports six recurring masks and two fresh ones. Predict exact membership checks for historical reuse and a separate fit path for both new deployments in [measured issuance](2026-12-11_discovery_system-measured.md). Check whether one could independently reproduce both from cold inputs and detect stale weights or reordered recipients before seeing scores. Compare code paths only, no dataset, fit, grade or tests. The 607/238 weighted mixture is a development diagnostic only.

Manual inspection needs one pass through three source files. Reading text with shell tools should cost <1 CPU-s (<.00028 CPU-h), GPU 0 s, RSS <16 MiB, minimum one streaming read and shell buffers (~.01 CPU-s, ~2 MiB). Allow 5 s for text display. No experimental job or retained data.

## 2026-12-11 · Source inspection

[Review and proposed cold checks](../reports/assembly-transport-2026-12-11.md#2026-12-11--source-veto-and-cold-replay). The predicted paths are explicit in [stream](../../scripts/discovery/system_measured.py) and [fit_new](../../scripts/discovery/system_measured_fit.py). The [donor loader](../../scripts/discovery/system_donors.py) authenticates a zero-withdrawal release and reconstructs the source masks. Collision checks execute in the builder. Reused projections compare parts, signal and both weight files against historical digests. Fresh groups have no historical byte reference. The 496 Enveda and six MS-DIAL assignments come from donor audit 37395. No new measurement, CPU job, tests, model execution, grading or data retained. Runtime and RSS unmeasured.
