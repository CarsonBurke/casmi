---
date: 2026-12-11
line: v35
arm: live-bridge
status: running
result: unknown
topics: release, kaggle-serving, eval-protocol
code: scripts/v35/live_reader.py, src/casmi/v35/grid.py, scripts/v35/live_model.py, src/casmi/v35/ranking.py
---

## 2026-12-11: live-bridge (v35)

### 2026-12-11 · Prediction before synthetic integration

[Deploy trace](2026-12-11_v35_deploy-trace.md) found that the existing raw reader
discards the shared Forward grid before V35 can consume it. [Raw equivalence](2026-12-11_v35_raw-equivalence.md)
checked the three physical columns. Test [steps 2–5](../reports/current-replay-2026-12-11.md#from-a-supplied-roster-to-a-deployable-ranker)
with a supplied packed roster and optional incumbent. Preserve V34 block boundaries,
physical projection and arithmetic. Project the same grid into complete scan-major
V35 slates, score the four fixed arms and restore equal-weight acquisition means
in original slot order. Use externally supplied keys and Direct scores for optional
rank exchange. No fit, new selection, asset reads, historical tapes, release or grade.

Predict one Forward grid per nonempty block, bitwise V34 parity and V35 errors
≤1e−11 with identical weak orders, including ties, versus independent synthetic
reference projections. Exercise repeated drawings, interleaved owners, changed
rival order, missing scans, zero observed ions and malformed payloads. Reject
oversize complete slates before Forward. Compare ordered keys at the 25/26 boundary.
These fixtures cover integration semantics only. The upstream roster, Direct scores,
fitted weights, production packaging, release identity and raw gate remain separate.

### Fixture budgets

All jobs use cpujob with generated fixtures and 0 GPU-s. Floors cover imports
and a single minimal fixture for each interface. Predictions include fixture
variants, startup and first-call compilation.

| Synthetic check | CPU-s floor / expected | CPU-h upper | GiB RSS floor / expected | CPUs, cap, wall limit |
|---|---|---|---|---|
| Combined reader and grid | 2 / 4–12 | .0034 | .4 / .9 | 2, 4G, 45s |
| Model load and score | 2 / 3–8 | .0023 | .4 / .7 | 2, 2G, 28s |
| Incumbent exchange | .35 / .8–3 | .00084 | .1 / .2–.5 | 2, 2G, 19s |
| Independent ordered parity | 1.8 / 3–9 | .0025 | .4 / .9 | 1, 2G, 32s |
