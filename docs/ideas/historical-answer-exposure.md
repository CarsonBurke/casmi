---
idea: historical-answer-exposure
title: Trace answer supervision through the entire scoring stack
status: open
since: 2026-12-11
pitch: Separate evidence learned on the answer from transferable identification by binding each stage to its actual positive sample histories.
---

# Trace answer supervision through the entire scoring stack

## Claim

Track every training target, supervised prior, simulation, context, negative and reference acquisition independently of scored queries. Reconstruct deterministic training schedules from frozen inputs when sampled identities were never logged. Apply an identity-aware, family-disjoint audit to each comparison so genuine generalization can be separated from privileged access to a benchmark answer.

## Attempts

### 2026-12-11: Follow answer labels through the historical v13 issuer

[Historical exposure](../experiments/2026-12-11_discovery_historical-exposure.md) found 602 member truths in the deliberately appended pool and 415 reconstructed training selections by A′, with zero known selections among 238 masked questions. The downstream slot gate received labels from all 845, including 21 null outcomes. All 88 masked v13 writer-exclusive answers also qualified for supervised hypothesis and channel losses in the exported scoring bundle.

Failure locus: comparison. A clean upstream key audit cannot recover the independence of a development-trained downstream ranker. Future receipts need the full decision chain including null labels and the actual exported model aggregation.
