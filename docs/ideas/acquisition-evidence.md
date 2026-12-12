---
idea: acquisition-evidence
title: Retain evidence for different structural rivals across complementary acquisitions
status: open
since: 2026-12-12
pitch: Train one molecule energy to preserve the distinct structural decisions supported by each acquisition when it sees the complete measurement.
---

# Retain evidence for different structural rivals across complementary acquisitions

## Claim

The fragment that establishes one functional group may appear only at low energy. A second acquisition may break the bond that localizes it. Train a single conditional distribution over structures from every measured subset, using changes in the relative support for specific structures to identify which acquisitions resolve a decision. Teach the model which new evidence justifies correcting earlier mistakes and which distinctions to preserve when other scans are added. Condition the same decision on measured absence and precursor alternatives. Learn the joint effect of ions that only identify a site together. At the ceiling, a model of the entire acquisition set can price which structures remain distinguishable under a given measurement and use that knowledge to direct graph completion.

## Attempts

### 2026-12-12: Physical halves and the union

[Acquisition loss](../experiments/2026-12-12_discovery_acquisition-loss.md) supervises which measured alternative a physical half can exclude and transfers lost discriminative confidence into the complete measurement.

Failure locus: pending. This treatment leaves pooling, slot budgets and available candidate embeddings unchanged.

### 2026-12-12: One shared loss on 38328

[Measured result](../experiments/2026-12-12_discovery_acquisition-loss.md) gave .539395 vs .541350 on the full TRAIN development catalogue, with overlapping uncertainty despite four extra matched pair double wins.

Failure locus: inputs. No resolved overall difference for this combination of complementary retrieval supervision and transfer on measured batch alternatives. It leaves the missing inputs unavailable to the deployed full query. The [recurrence projection](../experiments/2026-12-12_discovery_recurrence-spectra.md) addresses access directly.
