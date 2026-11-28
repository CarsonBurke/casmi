---
idea: resident-ragged-serving
title: Resident ragged serving for wide candidate lists
status: open
since: 2026-11-28
pitch: Place ragged graphs and shared scan state on device so every scorer can read a wide candidate list at a cost driven by its real pairs.
topics: speed, kaggle-serving, forward-model
---

# Resident ragged serving for wide candidate lists

## Claim

Encode each acquisition once and retain its ragged peak state across candidate reads. Stage each distinct graph once per bounded device page. Compile exact matching, evidence aggregation and attention against these records. Each candidate can still compare against the entire query list, and oversized cases can stream through the same model. This moves the serving limit toward the useful fragment and scan comparisons and allows the scorer to consider structures outside the incumbent shortlist.

## Attempts

### 2026-11-28: Forward and E2E serving

On 39,808 fixed H1 candidate–scan pairs, GPU-built ragged cuts and native FP16
attention preserved every Forward rank and reduced the measured local wall
from 61.13 to 31.67 seconds. Whole-model Inductor moved 102 ranks under
default precision settings. The physical T4 capacity read is open.
[Runtime experiment](../experiments/2026-11-28_kaggle_wide-slate-runtime.md)

Failure locus: implementation
