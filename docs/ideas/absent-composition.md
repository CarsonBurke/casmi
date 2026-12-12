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

### 2026-12-12: Source-independent elemental solve

[40523](../experiments/2026-12-12_discovery_universal-composition.md) issued 153,253,165 candidate formulas without source priors or inventory filters. On genuinely missing formulas, recovered 23/40 at 128 with 17 first vs 8 and 8 from one-edit proposals. Every two-edit displacement preserves neutral parity, explaining why 11 of 20 parentless cases with odd valence were unreachable this way. The new approach enables composition nominations without providing a compatible graph. Chemistry and signed likelihood retained 236/238 masked formulas and 184 first after conserved products. Above 550 Da, history lost sixteen retained choices vs one-edit coverage. Product evidence conditioned on plausible composition already contains 23 rescues and 23 adverse reversals. This requires disentangling alternative chemical priors and empirical products competition.

Failure locus: inputs

### 2026-12-12: Equal search conditions

[Composition conditioning](../experiments/2026-12-12_discovery_composition-conditioning.md) isolates charge, elemental rarity and precursor calibration on identical generated offerings, then over all certified parent and target assignments and emitted products.

Failure locus: pending

### 2026-12-12: Locked structural competition

[40709](../experiments/2026-12-12_discovery_composition-conditioning.md) first formula 1,180→1,543 among 1,790 unlisted FIT, conditional generated child RR25 .04158→.04937. Preserving total donor mass raises those to .05249→.05315. Full-volume first exact children 53 against 56 under correct formula. Of 520 exact emitted graphs, 464 still lose within their own composition. Identical placement gives 78 first among 1,539 matched omissions and 43 among genuine. Correct composition remains critical for missing support outside this menu.

Failure locus: objective
