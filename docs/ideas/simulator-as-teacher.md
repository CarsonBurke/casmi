---
idea: simulator-as-teacher
title: The simulator as an infinite teacher
status: open
since: 2026-11-09
pitch: the forward model writes spectra for 91M structures: billions of isomer comparisons to pretrain the judge, then real spectra
topics: training-recipe, forward-model
---

# The simulator as an infinite teacher

## Claim

**The simulator as an infinite teacher**. fwd-v2 can write a spectrum for any of 91M structures. Train
the judge on simulated pairs at a scale real data cannot reach (billions of isomer comparisons), then
fine-tune on real spectra.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## First test

- Fails if: the judge learns the simulator's habits; test by real-spectrum rank of a simulated-only model, and by mixing a "real or simulated" input flag.

## Attempts

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building: spectrum readout's second target, Revision 4]`. No result was recorded.

Failure locus: pending
