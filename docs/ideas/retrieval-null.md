---
idea: retrieval-null
title: Remove structure preference learned from the nomination policy
status: open
since: 2026-12-12
pitch: Marginalize a reader over permitted unrelated spectra to isolate evidence unique to each acquisition and calibrate it at the actual nominated positions.
---

# Remove structure preference learned from the nomination policy

## Claim

A model taught against catalogue decoys can learn to recognize the proposal distribution itself. If generated alternatives are drawn from a different process, an apparent joint score can radically prefer or suppress a structure independently of the observation. Evaluate the model at all clean background observations for each molecule. A ratio to that background law measures how specifically the query supports it. Separate its explicit fingerprint path and learned structure path, so a decoy preference in one path cannot poison the other. Condition the final comparison on how the released proposals were selected, using the measured top-slot competition. At the ceiling this recovers the score of the measurement even when the source or acquisition policy changes.

## Attempts

### 2026-12-12: Full 40921 background

[Duplex null](../experiments/2026-12-12_discovery_retrieval-null.md) uses the entire isolated FIT support.

Failure locus: pending
