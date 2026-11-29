---
idea: acquisition-background-witness
title: Measure recurring background against incompatible precursors
status: open
since: 2026-11-28
pitch: Learn which measured peaks are persistent source background using impossible precursor relationships and independent acquisitions, then allocate spectral evidence to the analyte or a nuisance source.
topics: instrument-shift, spectrum-density, forward-model
---

# Measure recurring background against incompatible precursors

## Claim

Across spectra acquired in the same settings, repeated ion masses can expose persistent backgrounds. When the same feature is observed above several incompatible precursor limits, such observations provide negative controls for interpreting that feature below a different precursor. Build independent background witnesses under source and copy guards. Explain the full observation with analyte and nuisance terms whose attribution depends on physical plausibility and a matched blank or background observation. Use that attribution in structure tests and proposal search.

## Attempts

### 2026-11-28: Above-precursor witness attempt

Across 5,714 signed W1 and H1 scans, no stored centroid exceeds recorded precursor by more than 2 Da. The +10 Da positive-control input needed for the proposed witness is unavailable under that preprocessing. [Censoring audit](../experiments/2026-11-28_ideate-system_cross-precursor-background.md)

Failure locus: data

### 2026-11-28: Below-precursor recurrence and full-box incompatibility

Strong in-window recurrence transfers across W1 families. Zero W1 or H1 owners achieve 2% incompatible recurrent TIC at true bin centers under the generous isotope model. Ordinary recurrence can carry conserved chemistry, so the observed effect does not justify removing it. [In-window test](../experiments/2026-11-28_ideate-system_recurring-incompatible-peaks.md)

Failure locus: inputs
