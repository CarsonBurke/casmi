---
idea: spectral-alignment-stack
title: Spectral alignment stack
status: open
since: 2026-11-11
pitch: rows of the query's own spectra and its neighbours' aligned by mass shift: co-variation across rows localises the modified site
topics: architecture, analogs
---

# Spectral alignment stack

## Claim

From the AlphaFold 3 mapping (2026-11-11, lead).

MSA -> "spectral alignment stack". AF3's MSA = rows of related sequences aligned to the query's tokens;
information flows only through OuterProductMean into the pair rep (co-variation of positions i, j across
rows). Analogue: rows = the query's other spectra (adducts, energies) AND library spectra of its nearest
structures (molecular-network neighbours), aligned to the query's peaks/subformulas by exact mass or by
mass shift d (the neighbour-query formula difference). Co-variation signal: across an analog series, the
peaks that shift by d contain the modified site, the ones that don't shift don't. An outer-product over
rows gives a peak-pair rep that says "these two peaks move together", i.e. they share a substructure.
This localises structure differences (ModiFinder does a hand-built version for one pair; nobody learns
it over a stack). Anti-copy: AF3 drops templates/rows at random (k ~ U[0, n]) and date-filters; we have
the radius withholding already.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-11: first-principles review (architect-wild, read-only; an argument, not a measurement)

Verdict: survives on the energy axis only (co-variation across the query's own energies = breakdown curves; analog library rows add little: median 2 of 25 seeds reach the truth).

Failure locus: review
