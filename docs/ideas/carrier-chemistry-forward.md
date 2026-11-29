---
idea: carrier-chemistry-forward
title: A forward grammar for carrier-retaining ion chemistry
status: open
since: 2026-11-28
pitch: model [M+Na]+ and other carrier precursors by their own fragmentation chemistry (carrier-retaining neutral losses beyond two cuts and water), so the forward reads them as well as [M+H]+
topics: forward-model, formula-adduct, architecture
---

# A forward grammar for carrier-retaining ion chemistry

## Claim

Carrier precursors fragment by a different chemistry from protonated ones. [M+Na]+ keeps the sodium on the charged
fragment and loses neutral molecules such as CO2, sugars, C2H4O2, CO and NH3, often through rearrangements that a
bond-cut enumeration with ±3 H and water does not reach. On timsTOF the served two-cut grammar explains .480 of
[M+Na]+ product TIC, against .771 for [M+H]+. The precursor's full subformula lattice explains .884. So most of the
missing Na evidence is in reach of a grammar, unlike noise.

A forward model whose item vocabulary covers these routes, trained with the routes' own conditional probabilities,
reads carrier spectra as specifically as protonated ones. At the ceiling it would remove the reader collapse that
makes sodium, ammonium and heavy queries fall back to popularity: 16.6% of W1's chemistry weight has a sodium scan.

## Attempts

### 2026-11-28: board-ceiling sizing before any fit (serve-errors)

No model was trained. A perfect carrier reader can only lift bags with no protonated scan, because bags that also hold a protonated scan already rank at the protonated rate on W1-chemistry (.755 vs .744). Those bags are 2.25% of an Enveda-like board (the visible placeholder) and about 12% under kaggle-v8's probe-fitted chemistry weights. So the ceiling is about +.001 to +.004 under either prior, below what 400 bags resolve. No fit was spent on this board. The chemistry claim is untested and stays open wherever carrier-only bags are common: NP-series has 27.5% sodium scans, and H1 is carrier-heavy, though there the lattice reaches only .624 of Na TIC. [Record](../experiments/2026-11-28_serve-errors_failure-mode-ranking.md).

Failure locus: none

### 2026-11-28: same-scan carrier branches (ideate-chem)

One neutral fragment formula can account for both a retained
carrier product and its protonated or deprotonated partner.
Across W1/H1/NP500 fixed pairs, requiring both measured
products yields zero truth promotions on the native losses.
NP500 physical signed direction is .000 [−.051,+.051] on
59 owners. [Pair assay](../experiments/2026-11-28_ideate-chem_paired-carrier-products.md)

Failure locus: inputs — simultaneous observation and pairwise
direction. This assay did not fit a carrier forward model.
