---
date: 2026-12-11
line: v35
arm: deploy-trace
status: completed
result: "Static trace only. RawReader emits three V34 physical scores. V35 needs the pre-aggregation grid, a live slate adapter and a distinct preflight identity. No grade or runtime measurement."
topics: release, kaggle-serving, eval-protocol
code: scripts/v34/raw_reader.py, scripts/v35/issue.py
---

## 2026-12-11: deploy-trace (v35)

### 2026-12-11 · Prediction before static review

Can the packaged reader issue a measured-domain ranking without development inputs?
[Raw equivalence](2026-12-11_v35_raw-equivalence.md) and [preflight](2026-12-11_v34_release-preflight.md)
suggest the physical scores are portable but slate construction, pooling and final ranks remain separate.
Trace the frozen corrected path against the raw API, including [rounding](2026-12-11_v34_numeric-read.md)
and [rival changes](2026-12-11_v34_slate-contract.md). No treatment, tuning or new measurement.
Documentation only. Experiment CPU estimate and minimum 0 CPU-h, GPU 0 s, job RSS and minimum 0 GiB,
time limit 0 s because no job runs. Source inspection only.

### 2026-12-11 · Source review

[Integration handoffs and controls](../reports/current-replay-2026-12-11.md#from-a-supplied-roster-to-a-deployable-ranker).
[RawReader.score_packed](../../scripts/v34/raw_reader.py) discards the unique grid after
[Block.write](../../src/casmi/v34/serving.py). Preserve it through [V35 inference](../../scripts/v35/issue.py)
and restore live slot order before averaging. The [preflight](../../scripts/v34/preflight.py) reader named
`full` binds V34 response assets. Neither its top-25 overlap check nor the historical physical CLI
comparison establishes V35 ordered parity. No job, dataset read, new grade or retained data. Job peaks
and wall time inapplicable.
