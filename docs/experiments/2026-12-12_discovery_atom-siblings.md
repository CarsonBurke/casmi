---
date: 2026-12-12
line: discovery
arm: atom-siblings
status: completed
result: "41451, 41459. 715,239 non-DB offers on 48,748 of 61,952 FIT training owners. 17,369 have a sibling of a catalogue offer, 390 a direct sibling of the answer."
topics: inverse, training-recipe, generation, shortcut-leakage
code: scripts/discovery/atom_siblings_*.py
scratch: data/tmp/discovery_atom_siblings_20261212/
---

## 2026-12-12: atom-siblings (discovery)

Search generated negatives, npneg, served-rivals, generated_far, 41400 and 41394 found [npneg](2026-11-24_npneg_served-rivals.md) +.03590 on an older W1 joint but NP500 −.00569, [missing seed ancestry](2026-11-24_iso-unified_lists-s3-ancestry.md), [synthetic placement](2026-12-12_discovery_biosynthesis-positions.md), [endpoint](2026-12-12_discovery_atom-endpoint.md), [supplemental reader](2026-12-12_discovery_atom-grounded.md). [41385–87](2026-12-12_discovery_atom-literal.md) showed poor standalone ranking against generated competition. Goal is actual edits of the same natural product seed as a retrieved rival. Use [roster v2 edited structures](../data.md) with explicit seed and edit, only static product structure, group and route arrays. No roster query or answer rows. Exclude generated_far and switch1 because ordering or exclusion depends on held or recipient identity. No protected roles. No supervised ancestors beyond 39785 physical donor-only nominations.

For every one of 70,902 FIT unlabelled menus use every same-reaction product of any retrieved catalogue anchor, taking the earliest retrieved first, capped at four per anchor before filling extra siblings. Supplement with noncatalogued products for the leading formula where needed. Filter duplicates, catalogue aliases and ambiguity before attaching supervision. Never use target slot, family, model losses, cache absence or observation labels to choose eligibility. Keep original 128 and append up to 16. Only retained training owners consumed in fit, hold validation loss fixed at 128. Estimate 10–25k owners with a direct sibling and 40–58k including formula controls. Report how often retained targets are anchors and catalogued competitors are also generated. Population is conditional on archive route availability, no inference or promotion claim.

First profile actual route support in a single CSR sweep and signed compact nomination. CPU 2 threads 5 GiB 64s .009 CPU-h, 3.6 GiB RSS 1.5 anonymous vs 1.4 GiB route mapping + 395 MB dense lookup, 3s validation and 62M lookups. No GPU. Audit graph and key coverage before further budget. One-file fixtures 1 CPU 2 GiB 26s .002 CPU-h .8 GiB RSS vs .5 import.

### 2026-12-12 · 41437 and geometry budget

[41437](../../data/tmp/discovery_atom_siblings_20261212/offers.json) from 466,488 public NP seeds and 38 edits in authenticated roster v2. For each catalogue product choose first eligible route with a non-DB product, require same formula on its siblings, include up to four per visited slot then fill with further siblings. Fill residual capacity using deterministic group reservoirs for top formula only. 845,366 offers on 56,225 owners, of which 232,852 anchored on 20,748. 244,051 distinct drawings from 52,678 parents. No answer access. 7.35 CPU-s 3.22 GiB RSS and 1.39 anonymous.

Profile cached drawings and inverse fallback on the complete emitted product IDs, 2 CPUs 6 GiB 55s .007 CPU-h 4.1 GiB RSS and 1.2 anonymous vs 4.9 GB heap digest and 41372 5.31 process CPU-s. Seal only the requested spelling lookup, reuse rather than rescan. No GPU. Exclude every shared certificate-v2 skeleton with any existing competitor or earlier retained edit to block aliases independent of labels.

### 2026-12-12 · 41440 sealed addressing

[41440](../../data/tmp/discovery_atom_siblings_20261212/addresses.json) 9.24 CPU-s 3.70 GiB RSS .69 anonymous. The 244,051 products comprise 37,064 existing drawings, 134,779 inverse graphs and 72,208 uncached names. Missing or clipped inverse records will use the shared drawn cache, never cache occupancy as an eligibility rule. Compute remaining digests directly from arrays. Project names to their native graphs, check formula, reject disconnected, unsupported, skeleton aliases and widths >112. Seal this release before target diagnostics. CPU 3 threads 6 GiB 128s .019 CPU-h 4.4 GiB RSS and 2.3 anonymous vs 41372 assembly, ~.3ms per cold drawing plus 2s direct projection for ~72k cases, .9 anonymous minimum. Audit after sealing CPU 2 threads 4 GiB 38s .004 CPU-h 1.9 GiB RSS 1.2 anonymous vs 4s imports + menus .7 GiB. No GPU.

### 2026-12-12 · Route provenance check

Review traced [the original archive builder](../../src/casmi/roster/build.py) to the union of seed-mass windows over historical training, enveda, np, eval and test rosters ([inventory](../data.md)). Those historical masses include label-derived perturbations on a subset of training owners. This static support predates the split. Its global product and route addresses can also affect reservoir choices. We do not read the query file or use owner-specific information from that roster. This prevents calling the supply a purely inductive FIT-only invention. Quantify how many selected seed×edit masses would be requested by the corresponding nominal catalogue formula from the FIT menu alone. No historical queries or answers needed. CPU 1 thread 2 GiB 23s .002 CPU-h, 1 GiB RSS .7 anonymous vs .5 imports and .1 for product and group projections. No GPU.

### 2026-12-12 · 41451 release, 41452 fixtures, 41459 exposure and 41467 mass audit

[41451](../../data/tmp/discovery_atom_siblings_20261212/graphs.json) graph receipt `f95952c706f6c85944b036adfcafe9aa0f522bcb908d06594acf44558a440c22`. Reused 134,779 inverse graphs, added 72,208 missing literal graphs to the shared cache. All formulas and geometry checks passed. Repeated or catalogue-colliding skeleton veto removes 19,796 positions, leaving 825,570 over 56,176 owners. Local siblings 228,457 positions over 20,506 owners, 237,364 unique new drawings total, maximum 92 atoms. 53.93 scope CPU-s, 2.19 GiB anonymous. Higher than forecast 6.35 GiB peak RSS reflects mapped cache pages during the inverse and drawn cache joins. 41452 two fixtures passed (.57 anonymous).

[41459](../../data/tmp/discovery_atom_siblings_20261212/audit.json) independently walked every retained seed×edit CSR for both product and named catalogue anchor, checked unique skeletons, non-DB membership and formula placement. Joined labels only after freeze. 5.72 CPU-s 2.75 GiB RSS .69 anonymous. [41467](../../data/tmp/discovery_atom_siblings_20261212/mass.json) 87,858 distinct routes. 825,555/825,570 products came from parent+edit within 10 ppm of their nominated FIT formula, including all 228,457 direct siblings. 15 fallback positions exceed this mass criterion (max 3663.25 ppm) despite final formula parity. 4.90 CPU-s .98 GiB RSS .54 anonymous. This is direct chemistry support and does not remove the upstream conditioning caveat. A strict inductive version would require rebuilding the seed×edit availability mask from FIT acquisitions alone and making fallback sampling invariant to other routes' global ordinal changes.

|FIT partition|Owners|With edits|Positions|Same formula as answer|Any direct sibling of listed offer|Regenerated answer|Sibling of answer|
|---|---:|---:|---:|---:|---:|---:|---:|
|Retained training|61,952|48,748|715,239|46,964|17,369|641|390|
|Retained internal|4,008|3,179|46,669|3,067|1,103|50|32|

Regeneration is standard catalogue-row contact. The displayed diagnostic does not require canonically identical tautomer spellings for every alternative represented in the catalogue. All extra positions have no original DB entry under standard identity. No positive was inserted. Use `atom_siblings_release.load().group>=0` for tail support and keep training positions, rates, source and provenance out of learned graph features. Conditional race correction is for sampling within this frozen menu. Capturing the public prior that distinguishes unlisted edits from members could help a reader or create a shortcut. The loss cannot be interpreted as learning mostly from edits with an edited answer. Only 390 owners have a direct truth sibling. No effect on hidden spectra inferred. 104 MiB in this experiment directory. [Reader adapter](2026-12-12_discovery_atom-sibling-store.md) handles one- and two-cut geometry.
