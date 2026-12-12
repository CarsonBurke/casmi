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


### 2026-11-30: `specuni` `incontext-v1` (Rank-4 Co-Variation Pair Bias `C_dir, C_shf, C_cross` jointly with `LibraryAnalogFusion` inside `SpecUni.run_head2_cross`, 12k Stage-2a on V4-clean `fit-r4`)

Added `C_dir = S_dir @ S_dir.T`, `C_shf = S_shf @ S_shf.T`, `C_cross = S_dir @ S_shf.T` projected `3 -> H` via zero-init linear into `pair_bias` before `cross_layers[0]` alongside `LibraryAnalogFusion`. `in_ctx_cov_proj.weight` learned cleanly (`norm=0.030`, `max=0.014`) with `<0.01 ms` cost and zero SwapGuard leak, but the joint arm suffered bimodal `r_cross` collapse from permuted-`pair` SwapGuard regularization during from-scratch Stage-2a (`W1 disj .33621` vs `SpecUni v3 .43333`, `H1 .22680` vs `.31791`). Record: `docs/experiments/2026-11-30_specuni_incontext-v1.md`.

Failure locus: training-signal, comparison (confounded with `LibraryAnalogFusion` + permuted-`pair` SwapGuard collapse in from-scratch Stage-2a; standalone candidate-independent Rank-4 co-variation pair bias on a healthy NoRAG trunk remains untested)

### 2026-12-11: Learn projected ion products before reducing measured rows

[38125](../experiments/2026-12-11_discovery_scan-rows.md) proved that owner pooling plus the signed energy trend can identify two distinct co-occurrence patterns as the same input. [38135](../experiments/2026-12-11_discovery_scan-fit.md) learned a 24 × 24 projected second moment of nominal ions and losses across all scans. [38138](../experiments/2026-12-11_discovery_scan-grade.md) found .52568 vs .52418 replacing off-diagonal measurements by products of means, and .52845 without the branch. No resolved improvement on 18,038 TRAIN queries with the correct formula. Both the simple catalogue reader and measured-products model solved 46/169 matched pairs in both directions.

Failure locus: inputs. This uses all the owner's own rows, without reference neighbors, site alignment or conditioning on a candidate bond. It compresses before the graph can select which relation matters. The moment substitutes one statistic for another, leaving separate marginal and relation pathways untested.
