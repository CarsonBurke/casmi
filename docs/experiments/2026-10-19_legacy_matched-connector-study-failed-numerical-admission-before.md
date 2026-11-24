---
date: 2026-10-19
line: legacy
arm: matched-connector-study-failed-numerical-admission-before
status: stopped
result: withdrawn: matched connector study MLQ14095 failed numerical admission (zero-offset U memory check on first 64 train) before any fitting; cause unresolved, no scientific scores
topics: generation, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 5759 at b2b89c7b
---
### 2026-10-19: matched connector study failed numerical admission before fitting

MLQ14095/attempt11264 failed once exit1 in99.407s. Source reconstruction68.709s; nativeBF16 compiled
inverse export1408rows/22batches completed84.999s. Exact zero-offset U memory check on first64train
then failed before optimizer creation. No fitted heads, gradients certification, checkpoint selection
or held scientific scores. Guard lacked mismatch magnitude/arm/mask-vs-memory telemetry, so small
rounding/fusion error is only a hypothesis. Both independent reviewers found no obvious algebraic
route discrepancy; cause unresolved. Mechanism/practical forecasts remain UNTESTED. Aggregate
CPU14094+model14095 actual172.298s, original caps300+1500=1800s unchanged; no retry/reset/downsize.
Next source-only work adds durable diagnostics before the unchanged gate. Original packets/results
preserved; no new model job. [Terminal receipt and limitations](docs/history/spectral-connector-2026-10-19.md#actual-terminal-failure-and-interpretation).

