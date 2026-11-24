---
date: 2026-11-19
line: legacy
arm: challenge-insert-can-the-query-decide-when-to-admit-the
status: legacy
result: release insert policy .6627 vs c2 fusion .6070 MRR@25 (2,750 queries); truth-informed gate .6669, shallow regressor .6624: no binary gate; e180 C3 .1801 -> .4737
topics: decision-layer-2q, generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11902 at b2b89c7b
---
### challenge-insert — Can the query decide when to admit the release's writes?

On all 2,750 archived W1-formula queries, c2 weight-2 fusion scores .6070 MRR@25 and the release insert policy .6627. A truth-informed selector over those exact two actions scores .6669. A shallow regressor on inference-time summaries of the writes, trained with formulas held apart, scores .6624. Leaving both source and its test formulas out of fitting gives .6616. On 250 NP examples, one query improved and four worsened; .7572 fused, .7578 insert, .7592 with the truth-informed choice. On e180/C3 268/464 improved and six worsened (.1801 → .4737); public/C3 .3902 → .4242; NP examples/C3 .5451 → .5467. Avoid a binary gate on this release. Better placed individual keys can change both candidate quality and the small measured oracle gap. Archived release RR reproduced on every query before the kernel's final metric-key deduplication.

Separate S1 probability check: all 880 fixed-positive queries, 52,819/52,856 finite rivals. F + prior + PMI gives 1.890 nats/list; fitting a single temperature by held-out formula gives 1.339 at identical .752 MRR@25. The earlier (1,.3,.3) rule gives 1.218, free fitting 1.219. That rule used earlier S1 development. These probabilities condition on truth presence. Receipts, forecasts, ordered populations and scripts: `data/tmp/toys_20261119/astra/challenge/gate_findings.md`, `scripts/toys/challenge_{insert_gate,calibration}.py`. Jobs 21562 and 21564 used 1.085 and .797 scoped CPU-s, .301 and .245 GiB process peak RSS.

