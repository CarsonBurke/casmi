---
date: 2026-11-28
line: ideate-reach
arm: network-transport
status: completed
result: "W1 disjoint C3 historical parent misses: 92 timsTOF edges connect 91 Enveda-180 endpoints, median Morgan .143 and zero exact shared Murcko or Morgan ≥.70. One Orbitrap edge also fails the structural gate."
topics: analogs, c3-absent-truth, instrument-shift, eval-protocol
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before source replication

The [z_np query network](2026-11-28_ideate-reach_unknown-series-sharing.md) finds
closer paired cores than in the admitted NP roster, entirely in GNPS and
Spectraverse. The [older e180 work](../ideas/query-networks.md) found weak
query neighbours, with no ≤6-edit seed. Separate the structural link signal
from its source mixture by repeating the blind relation screen on the same
739 signed disjoint W1 C3 acquisition bags and late 416 parent misses used
earlier. These are often simulated catalogue omissions. They provide an
acquisition and structure test with different source and chemistry support,
and do not estimate hidden absence composition.

Use the same high-resolution cleaned spectrum, same library/domain/adduct,
copy-root exclusion, modified cosine .60 rule and six shared peaks. Keep
every registered acquisition in the query's copy-root veto. Seal the graph
before joining exact keys, existing Morgan fingerprints and nonempty Murcko
labels. Report eligible same-source timsTOF bags, both-missing graph coverage,
and only the within-.70 Morgan or exact scaffold endpoints as stronger
chemistry candidates. Copy-closed acquisitions from the same instrument can
still differ by sample selection. A conditional upper bound projects those
endpoints against the 739 C3 denominator.

Predict 4–18 timsTOF endpoints with a blind edge to another parent miss and
at most five with an exact shared nonempty scaffold or Morgan ≥.70. A primary
transport gate needs at least 12 chemically supported timsTOF endpoints
and support outside a single sample library. That would require a later
fixed-budget completion and ranking test. If the input gate misses, treat
the z_np network's board transfer as unqualified. No fit. H2 stays
sealed. Expected 8–65 CPU-s (floor ~5 for metadata projections and pairs),
.8–1.6 GiB anon, one CPU, priority 2, 3 GiB and 110s cap.

### Source breakdown addition before reduction

CPU 29893 found 91 timsTOF both-missing endpoints and zero endpoints at the
structural gate. Confirm whether spectral coverage is concentrated in the
e180 source and that the result holds on numeric fingerprints and available
native scaffold labels. The spectral edge set and meaning of the structural
gate stay fixed. Predict at least 75 of the 91 endpoints in e180 and median
Morgan similarity below .45. Reuse the same signed copy and acquisition inputs.
The warm equivalent scope is under 12 CPU-s and .8 GB anon.

### 2026-11-28 · Result

The blind graph yielded 92 timsTOF edges linking 91 historical parent misses
among 299 eligible misses. All 91 were Enveda-180 and median Morgan
similarity was .143 (90th percentile .230). No edge shared either an exact
nonempty Murcko scaffold or Morgan ≥.70. One Orbitrap edge joined two GNPS
misses and had Morgan .406. Scaffold and Morgan join covered all 93 edges.

The original spectral coverage forecast markedly underpredicted frequency.
The two follow-up predictions passed. Zero structural endpoints fails the
transport gate and gives zero board ceiling for the observed strong-chemistry
branch. The W1 experiment does not set a ceiling on different neighbourhood
definitions or the true hidden absence mix. Broad shared fragmentation,
common precursor-shift alignments, or sample acquisition effects can produce
many edges without the strong structural relatedness required here.

Pilot CPU 29893 used 5.37 CPU-s and .744 GiB anon; source-projected CPU 29895
4.89 CPU-s and .756 GiB anon. Both have the same edge digest. Receipts under
the registered ideation scratch directory: `network-transport-pilot.json` and
`network-transport.json`.

Failure locus: inputs
