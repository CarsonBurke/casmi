---
idea: query-networks
title: Queries are not independent: molecular networks
status: open
since: 2026-11-09
pitch: test queries form families: networking them with the libraries seeds unknowns from identified neighbours and constrains answers along edges
topics: analogs, c3-absent-truth
---

# Queries are not independent: molecular networks

## Claim

**Queries are not independent: molecular networks.**
Natural-product samples contain families. Two query spectra with high modified-cosine similarity and a
precursor difference of 14.016 are a compound and its methyl homologue. So: build the network over all
test queries and library spectra; an unknown next to a confidently identified neighbour gets that
neighbour's answer as its seed and the mass difference as the edit (the substituent to exchange). This is
seed retrieval for the 43% from evidence we have never used, and it also constrains ranking: answers
along an edge should differ by the edge's formula difference. Joint inference over the graph (belief
propagation over candidate lists).

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## First test

- Fails if: test queries have few similar neighbours; measurable today on the evaluation queries without any training.

## Attempts

### 2026-11-10: tested (notepad tag, migrated verbatim)

`[tested 2026-11-10: query-to-query links give no usable seeds (e180: best neighbour median Tanimoto .17, none within 6 edits); library links do carry structure (one exchange from the truth for .34-.45 of linked C3 queries) but 81-91% are rows the analog search already returns. What survives: analog rows of any formula as generator seeds.]`

Query-to-query links fail on the data (e180's queries are not families); library links carry structure but mostly
duplicate what the analog search already returns. Joint inference over the graph was not tried.

Failure locus: data

### 2026-11-28: Board arithmetic for the archived transform-edge support

The .60 transform edge policy links 19 of the 400 visible training-copy queries. At +.30 conditional RR per linked query, the implied aggregate improvement is +.01425. The hidden link population is unknown. Directional formula agreement among eval edges is 279/289 and does not establish shared scaffold. [System oracle reduction](../experiments/2026-11-28_ideate-system_tape-headroom.md)

Failure locus: data

## Revision 2026-11-28

A graph of unresolved spectra can identify shared local structure without a
confident complete answer at any node. Use independent acquisitions to share
a latent scaffold across related precursor and fragment measurements, then
decode the complementary substituents jointly and score candidate pairs against
both queries. Keep a per-query open branch for false edges and unrelated molecules.

### 2026-11-28: Blind links among the clean V5 and structure-metadata misses

The copy-closed network selects 37 edges between z_np queries that neither V5
nor MassSpecGym reaches. Thirty endpoints share an exact half-core with at
least one linked peer, spread across 11 connected components. In a paired
same-library/domain/adduct comparison, the top modified-cosine neighbour has
a true shared half-core on 26/32 source queries and the mass-only control
on 12/32. The experiment qualifies the structural link mechanism. No
experiment has validated candidate generation or hidden transport from it.

Failure locus: none

[Unknown-series audit](../experiments/2026-11-28_ideate-reach_unknown-series-sharing.md)

### 2026-11-28: Common core support in both archived Writer shelves

The two blind V5 shelves have no common correct half-core on 33
V5/MSG residual source queries with selected spectral neighbours.
Uncapped partner-only cores supply two new endpoints. None surfaces
in eight offers. The whole-pool exact output prior therefore cannot
be reused as a broad core source with this intersection policy.

Failure locus: inputs

[Partnered core read](../experiments/2026-11-28_ideate-reach_partnered-core-offers.md)

### 2026-11-28: Direct core-ion co-observation on true linked pairs

Ten of 30 shared-half-core residual endpoints have the capped neutral
core mass seen under the selected carrier in both spectra. Adding
hydrogen and water transformations raises this to 12. Within the 28
edges with matched nonshared control masses, five support the actual
core mass and one the matched control. Link-based partial generation
can use this optional cue. A hard intact-ion branch covers too few.

Failure locus: inputs

[Core ion visibility](../experiments/2026-11-28_ideate-reach_linked-core-ion-visibility.md)

### 2026-11-28: Replicate the residual query graph in W1 timsTOF

Among 299 eligible W1 timsTOF parent misses, the copy-closed blind rule joins
91 Enveda-180 endpoints. Linked pairs have median Morgan .143, with none
sharing a nonempty Murcko scaffold or Morgan ≥.70. The z_np graph's apparent
strength has no source replication under this edge policy.

Failure locus: inputs

[W1 acquisition transport](../experiments/2026-11-28_ideate-reach_network-transport.md)

### 2026-11-28: Oracle exact-key exclusion in a 400-query batch

Uniqueness gives a negative relation even without a shared scaffold. When every other measured truth is known, a 400-query subbatch yields only +.000207 W1 weighted [.000026,.000434] by removing confirmed higher rivals. Full W1 yields +.000948 and H1 +.000758. An all-known oracle is already too small for +.01. This prices exact cross-query exclusion separately from positive evidence carried by transformation edges. [Batch deletion read](../experiments/2026-11-28_ideate-system_batch-key-exclusion.md)

Failure locus: data. The batch rarely contains a peer whose key competes above the recipient's truth.

### 2026-12-01: QueryNet v1 pure-physics Type A/B belief propagation (`C1NeuralMatcher v3` + `morgan2-2048`)

Zero-parameter test-time query-to-query molecular networking (`src/casmi/isoformer/querynet.py`) with strict high-m/z (`>120 Da >= 3`) + shifted (`<=0.01 Da >= 2`) diagnostic peak gates and frozen `C1NeuralMatcher v3` achieves **100.0% Type B formula-delta precision** (`42/42` W1 with `0` `e180` false edges, `2/2` H1 median truth Tan `0.823`, `3/3` NP500 median truth Tan `0.625`) and **0/2,736 (0.000%) SwapGuard FP** (`cyclic_137` and `random_derangement`), with zero-harm Type B wins on `v9.1` (`gentle_b0.5_a0.25`: W1 `linked_type_b` 69q `+0.00323` [4/0 imp/harm], W1 overall `+0.00008`, `e180` `+0.00000`, H1 `+0.00108` [linked 5q `+0.03333`, 1/0], NP500 `+0.00000`; `SpecUni v7-arch`: W1 `type_b_only` `+0.00014`, `linked_type_b` `+0.00550`). However, W1 linked-query MRR (`+0.00283` on `v9.1`, `+0.00486` Type-B-only on `v7-arch`) misses the `+0.015` kill-gate because deduplicated eval panels have 0 true Type A replicates and only 22/42 W1 Type B edges have `truth Tan > 0.50` (2.5% query coverage), leaving small shortlist-reranking headroom. [QueryNet v1](../experiments/2026-12-01_querynet_v1.md)

Failure locus: data (sparse homologous-series coverage and deduplicated queries in W1/H1/NP500 limit shortlist-only reranking gain despite 100% formula-delta precision and 0% SwapGuard FP).
