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
