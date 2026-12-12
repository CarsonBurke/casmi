---
idea: absent-composition
title: Infer a composition on a chemical inventory that omits it everywhere
status: open
since: 2026-12-12
pitch: Predict the full posterior over novel compositions by integrating precursor, product and transformation evidence without giving any proposal a catalogue-membership advantage.
topics: generation, writer, formula-adduct, c3-absent-truth
---

# Infer a composition on a chemical inventory that omits it everywhere

## Claim

A measured precursor need not appear anywhere in a structure catalogue. Every edit supplies an equation in elemental counts that transports its parent into an admissible composition, even when that composition lacks a single known structure. Pool all equations giving the same answer, separate independent corroboration from redundant structures and learn which plausible counts explain the entire measured spectrum. Grade whole-composition removal by first making independent formula partitions of the available source inventory and predicting on every partition. Retain every eligible parent equation from the remaining sources. This gives the writer a probability for genuinely unlisted formulas in direct competition with known chemistry, and identifies the first stage where no exact answer can survive.

## Attempts

### 2026-12-12: Blind inventory removal

[Absent composition](../experiments/2026-12-12_discovery_absent-composition.md) projects every proposed formula with additive source hashes, whole-bucket removals and a cross-fitted signed mass likelihood. Distinguish induced and naturally unlisted formula support at every read.

Failure locus: pending

### 2026-12-12: One-edit transfer

[40217](../experiments/2026-12-12_discovery_absent-composition.md) raises first masked compositions from 12 to 133/238 after signed calibration and equation weighting, or from 14 to 136 when the target's entire composition partition is omitted. For naturally absent formulas 20/40 lack any permissible one-step parent despite a compatible root. Of nine supported, eight were already first. The ranking ceiling is much higher than the recovery ceiling on missing inventory.

Failure locus: inputs

### 2026-12-12: Source closure and formula proposals independent of inventory

[Universal composition](../experiments/2026-12-12_discovery_universal-composition.md) preserves every catalogue and generated offer on a common physical scale, measures a chain of two independent displacements and recovers formulas from their elemental mass relation even without a reachable parent.

Failure locus: pending
