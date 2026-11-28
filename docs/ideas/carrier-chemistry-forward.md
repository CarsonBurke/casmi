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
