---
idea: round-trip-self-training
title: Round trip
status: open
since: 2026-11-09
pitch: judge, generator and simulator train on each other's confident outputs on unlabelled spectra, test queries included
topics: training-recipe, generation
---

# Round trip

## Claim

**Round trip.** Judge, generator and simulator agree on the truth and disagree on wrong structures:
train each on the others' confident outputs on unlabelled spectra (the test queries included; that is
allowed, it uses no labels).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts
