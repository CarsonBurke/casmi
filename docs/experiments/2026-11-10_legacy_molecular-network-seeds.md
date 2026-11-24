---
date: 2026-11-10
line: legacy
arm: molecular-network-seeds
status: legacy
result: molecular-network seeds: query-to-query links give 0 of 179 e180 C3 neighbours within Tanimoto .7 of truth; library links one exchange from truth for .34-.45 of linked C3 queries but already in the 25 analog rows for 81-91%; no network build
topics: analogs, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10129 at b2b89c7b
---
### Molecular-network seeds (2026-11-10, study; `data/tmp/netseed_20261110/tables.md`, `casmi.studies.netseed`)

Question: do modified-cosine links between queries, or from queries to the library, supply generator seeds
retrieval does not. Links at score >= .7 with >= 6 matched peaks; own structures removed by key and tautomer.
Query to query: e180 C3 best neighbour within Tanimoto .7 or 6 edits of the truth for 0 of 179 linked queries;
np C3 .20/.35, pub C3 .24/.12; with a realistic seed (the neighbour's served answer must be right) at most one
query per cell gains. Query to library: the best link is one exchange from the truth for .34 (e180 C3), .36
(np C3), .45 (pub C3) of linked queries, but it is already among the 25 analog rows for 81-91% of them; of
truth-absent queries the shortlist seeds do not cover, library links add .185 (e180) and .069 (pub) by
exchange-or-move, mostly the analog rows again. Only 5% of different-mass linked pairs are a named tailoring
difference (predicted .25-.35). Predictions missed on tailoring share and np/pub connectivity. The visible
`data/test` is an enveda-180 placeholder and says nothing about hidden-test connectivity. Decision: no
network build; give the exchange generator the analog rows (any formula) as seeds.

