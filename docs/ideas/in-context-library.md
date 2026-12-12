---
idea: in-context-library
title: In-context library
status: open
since: 2026-11-09
pitch: the k nearest library spectra and their structures as context: analog reasoning inside one forward pass
topics: analogs, architecture
---

# In-context library

## Claim

**In-context library**. Give the model the k most similar library spectra with their structures as
context: "this spectrum belonged to that structure; yours differs in these peaks". Analog reasoning in
one forward pass instead of a separate analog feature.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building: design Revision 5, both memories inside attention]`. No result was recorded.

Failure locus: pending


### 2026-11-30: `specuni` `incontext-v1` (peak-level `LibraryAnalogFusion` + Rank-4 co-variation inside `SpecUni.run_head2_cross`, 12k Stage-2a on V4-clean `fit-r4`)

Wired `LibraryAnalogFusion(d_model=256, width=32, separate_alignments=True)` + Rank-4 co-variation pair bias right before `cross_layers[0]` in `SpecUni` (`4L/3L d=256`, `p=0.45` bag-level conditioning dropout, strict `same_metric_key` masking, 50/50 permuted-spectrum donor pairing in SwapGuard pass). Passed official NP500-k64 SwapGuard (`.63023/.09757/rho=.13109`) with zero RAG-vs-NoRAG SwapGuard leak (`+0.00055` perm, `0.00000` rho on NP500-k128) and gave positive RAG-minus-NoRAG lift on `W1 strict` (`+0.00464`, `.33832 -> .34296`) and `W1 EnvNP` (`+0.00791`, `.24949 -> .25740`), but trailed `SpecUni v3` frozen-trunk `LibraryDonorReadout` heavily on all panels (`W1 strict .34296` vs `.48147`, `W1 disj .33621` vs `.43333`, `H1 .22680` vs `.31791`, `NP500 .62976` vs `.65225`). Record: `docs/experiments/2026-11-30_specuni_incontext-v1.md`.

Failure locus: training-signal, implementation (feeding bag-i `pair` Tanimoto into SwapGuard perm bags during from-scratch Stage-2a caused bimodal `r_cross` collapse on 90% of candidates; peak-only `LibraryAnalogFusion` uses candidate-blind values over `R_peak=4` without `tanimoto*mcos`/mass-shift/`ctx_gap` values)

### 2026-12-12: Family-routed acquisition memory

[Measured-neighbor assay](../experiments/2026-12-12_discovery_analog-memory.md) uses the same query-selected donor set for every candidate and a single allocation across conserved and shifted ions. The goal is to distinguish which part of an analog can transfer to a proposed graph. Exact-key retrieval is evaluated separately on cross-source measurements.

Failure locus: pending
