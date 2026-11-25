---
date: 2026-11-25
line: iso-rag
arm: catalogue-variant-preservation
status: completed
result: 805,663 COCONUT/ChEBI drawings indexed; all three audited z_np keys recover in full-source exact lookup; primary SHA preserved
topics: data-sources, metric-key, retrieval-recall, c3-absent-truth
scratch: data/tmp/iso_rag_20261125/catalogue-variant-preservation
---

## Preserve curated drawings that change exact scoring identity

The [exact open-source audit](2026-11-24_iso-rag_open-source-c3.md)
found two COCONUT drawings, CNP0556096 and CNP0557645, whose
standard connectivity matches a frozen PubChem representative
but whose competition metric keys differ. ChEBI CHEBI:94744
lacks a primary standard-key row. The legacy scorer's joins
use unique standard connectivity candidate IDs and historical
artifacts bind ordered primary DB ordinals.

At structure ingest generate a separate, primary-generation-bound
variant index with real curated source and drawing identity.
Preserve new exact keys when the standard parent is absent or
has a different canonical metric key. Collapse stereospellings
and equivalent metric keys in the same primary standard group.
Preserve source evidence without giving an alternate drawing the
primary representative's provenance. Do not rewrite the frozen
serving DB or change historical candidate IDs in this read.

Replay the three accession witnesses and their registered frozen
primary representatives through the same extraction, identity
and lookup code used by the normal builder. Predict two retained
alternate keys and one curated-only exact key. Demonstrate stale
base rejection in fixtures and that native catalogue search can
access the lossless variants. This is candidate support under
the audited roster. No new MRR or retrained reader is measured.

Analytic CPU floor 3–6 s for one frozen DB digest and signed
row-group projection. Forecast 10–35 CPU-s at 0.55 GiB anon or
less, two CPUs, 4 GiB inclusive, 90 s, zero VRAM.

The target projection binds five genuine COCONUT accession
versions plus the ChEBI source row. The standalone reader
verifies the primary digest independently of source extraction,
so the revised minimum is 6–9 CPU-s and forecast 12–35 CPU-s.

### 2026-11-25 · Ordinal binding correction

Job 25523 confirmed the primary digest and rejected the first
representative lookup. The ordinals in the earlier witness notes
address the isomer store. Convert them via its signed DB-row map
before reading the primary Parquet row groups. This changes no
source rows or scoring identities. Retry under the same budget.
First attempt peaked at .68 GiB anon and 3.29 GiB inclusive.

### Complete-release cost census

Measure the full COCONUT plus ChEBI source/base key-collision
universe and existing cache coverage before attempting a
complete release. No new molecule descriptors in this arm.
Expect a substantial fraction of source spellings to require
first-time keying and materially dominate a cold build.

Analytic floor 17–25 CPU-s with 2.1–3.2 GB projected decode
and cache lookup. Forecast 28–75 CPU-s, 1.5–2 GiB anon, no
more than 5 GiB inclusive, three CPUs and 190 s, zero VRAM.

## Witness and cost results

Job 25526 preserved all three exact identities from six
curated accession rows. COCONUT CNP0556096 maps to
YLQAIUOJWNYATH while its primary representative scores as
OFQZUIAYUHVRFY. CNP0557645 maps to XANGUWZDVSQSOX while its
primary scores as ZYZCGGRZINLQBL. ChEBI CHEBI:94744 supplies
BPMVRAQIQQEBLN with no same-standard primary representative.
All three drawings were retrieved from their own signed
neutral-mass windows. The primary database kept its original
SHA. The read used 7.62 scoped CPU-s, .87 GiB peak anon and
3.48 GiB including page cache.

Job 25530 found 919,035 admissible pre-key source rows
(734,338 COCONUT, 184,697 ChEBI), covering 538,961 source
standard keys. The 873,927 differing-spelling source rows
touch 1,348,768 distinct spellings including primary drawings.
The exact spelling cache already held eight before this read.
The census used 15.45 scoped CPU-s, .94 GiB peak anon, and
4.05 GiB inclusive. Report the complete source cold cost
separately from the exact witness replay.

### Complete drawing index with deferred exact resolution

The cold census makes eager tautomer enumeration for 1.35M
spellings the wrong scale for a release write. Build a
generation-bound, neutral-mass-sorted index of all eligible
source spellings that differ from their standard primary
representative. Use cached exact drawn mass and formula before
sorting. Bind the deposited SMILES and accession even where
the standard key already exists. Resolve the exact competition
key (and compare to the original primary drawing) only for
retrieved precursor windows. This avoids assigning any
alternative the primary representative's identity. The
producer and lookup share their source-row resolution path
with the verified witnesses.

The complete index forecasts 165–440 CPU-s (analytic floor
85–120 CPU-s for projected read and drawn descriptors),
1.5–2.0 GiB anon, 5.5 GiB inclusive, six CPUs, 230 s and
zero VRAM. Stage the artifact alongside the audit and keep
the frozen serving DB and its indexes in place. Verify
lookup of the three exact witnesses against the full release,
including their real deposited accessions and the unchanged
primary database hash.

The live cpujob wrapper caps ordinary jobs at four granted
CPUs. It refused the six-CPU submission before admission.
Use four CPUs (including descriptor workers), the same
memory and CPU-work bounds, and a 300 s wall guard for the
lower parallelism.

Job 25541 stopped before reading any source rows because
the default raw path was relative to the worktree. The
retry passes the explicit shared data root. It retains
the four-CPU compute declaration and original inputs.

### Complete-build result and verification

Job 25576 staged 805,663 drawn rows from 873,927
differing-spelling source rows (919,035 admissible input
records) in a 35.4 MiB mass-sorted Parquet. It used
223.88 CPU-s, 1.65 GiB peak anon and 4.06 GiB inclusive.
Job 25540 verified three exact keys from six physical rows
using the deferred writer/reader, in 5.01 CPU-s, .91 GiB
peak anon and 3.74 GiB inclusive.

Verify the three fixed windows against the full artifact
and check the original ChEBI structure ID in the signed
raw release. Predicted three preserved identities, with
all their audited accessions. Analytic floor ~3 CPU-s
for reading and verifying the primary DB generation and
projected raw ChEBI members. Forecast 12–30 CPU-s, 1.1 GiB
anon, 5 GiB inclusive, two CPUs and 90 s.

The completed build exposed an implicit worktree-local
descriptor cache root. Bind the future builder cache to
the explicit data root. Copy the existing descriptor
values by committed key into the project shared store,
without recalculating chemistry. Use bounded value-store
lookup and append, preserving existing shared rows.
Copy work floor ~30 MiB indexed values plus per-key
lookup, .0005 CPU-h. Forecast .001–.005 CPU-h, .6 GiB
anon, 3 GiB inclusive, two CPUs, 65 s and zero VRAM.

Job 25598 verified all three preserved identities using only
their three 1-ppm precursor windows in the complete release.
Those windows returned five exact candidates total. All five
COCONUT accession versions survived. ChEBI CHEBI:94744
resolved to deposited drawing 2917307 in the signed raw
release. The read used 24.70 CPU-s, 1.04 GiB peak anon and
3.89 GiB inclusive.

The cold census's eight exact-key cache hits refer to the
original worktree-local metric-key cache. Its 1,348,768
distinct spelling total is independent of the cache root.
After descriptor-cache migration, run the normal
`--variants-only` publisher at its canonical
`data/db/drawing_variants.parquet` location. Verify logical
row parity against the cold artifact and bind the exact
production bytes. Forecast 20–55 CPU-s, minimum ~18 CPU-s
for all source and primary projections and cached reads,
1.8 GiB peak anon, 5G inclusive, three CPUs, 95 s, zero VRAM.

## Canonical publication

Job 25597 read 851,703 unique local descriptor values
and added 845,042 missing entries to the shared corpus
descriptor store. No molecular recomputation was needed.
The copy used 6.90 CPU-s, .25 GiB peak anon and .30 GiB
inclusive. Its committed-key receipt is
`data/tmp/iso_rag_20261125/catalogue-descriptor-reuse.json`.

Job 25606 published `data/db/drawing_variants.parquet`
using the repaired default shared-cache route. It used
19.82 CPU-s, 1.78 GiB peak anon and 4.23 GiB inclusive.
All 805,663 rows, nested accessions and raw source/primary
bindings are identical to the verified cold release.
The primary DB retains SHA a5ae36bc9…. The canonical
Parquet is bound by
`data/tmp/iso_rag_20261125/catalogue-variant-canonical.json`.

The index is available to candidate nomination through
`casmi.data.catalogue_variants.DrawingVariants.window`.
Readers that rely on unique standard-key score joins
still require a drawing-aware nomination integration.
The resolution assay measures exact identity reach.
