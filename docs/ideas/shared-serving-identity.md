---
idea: shared-serving-identity
title: Reuse exact structure identity across release replays
status: open
since: 2026-11-28
pitch: Compute each drawing's exact identity once and reuse it wherever a release, replay or reader encounters the same drawing.
topics: speed, metric-key, kaggle-serving
---

# Reuse exact structure identity across release replays

## Claim

Preserve each release's identity law while sharing the exact per-drawing values
across panel reads, stages and versions. After the first encounter, structure
identity costs an index lookup. First encounters can be scheduled by drawing
across queries and can reuse the structures already keyed during acquisition,
retrieval, proposal preparation or scoring.

## Attempts

### 2026-11-28: C2 slot identity

A warmed shared store reduced frozen C2 slot deduplication from 74.82 s
to 2.00–2.02 s on 24 NP500 owners with byte-identical outputs. The
96-owner identity pass took 230.98 s on first use and 7.63 s on repetition.
New drawings still pay the tautomer enumeration cost. The broader release
gate requires a separate end-to-end read.
[Experiment](../experiments/2026-11-28_makefast-eval_c2-identity.md)

Failure locus: implementation

### 2026-11-28: Frozen final issuer

Both issued Parquet files on the signed 739-owner W1 C3 archive matched
byte-for-byte with the frozen final deduper and the new chemistry-bound
table. First use took 302.82 s for 73,672 unique drawings. The repeated
two-arm issuer took 2.67 s, with 147,344 hits and zero misses. Cold
tautomer canonicalisation alone still exceeds the five-minute release
budget for these inputs. [Experiment](../experiments/2026-11-28_makefast-eval_frozen-issuer-keys.md)

Failure locus: implementation

### 2026-11-28: Cost of remaining archived keys

A hash sample of 10,000 live misses averaged 24.53 CPU-ms, with
98.28% in tautomer canonicalisation. Direct parent InChIKey14
disagreed on 984 rows. Only 16 sample rows could use previously
stored canonical-spelling aliases, and exactness beyond those cases
remains open. Shared exact preparation continues with literal SMILES.
[Experiment](../experiments/2026-11-28_makefast-eval_pool-key-preparation.md)

Failure locus: implementation

### 2026-11-28: Generated z_np keys and collision filtering

Exact keys averaged 30.79 CPU-ms for 10,000 generated drawings, with
98.70% in tautomer canonicalisation. The 256 cap changed 103 keys.
Falling back on incomplete enumeration kept all sample keys and added
26.0% CPU cost. Keying only repeated parent InChI and formula groups
missed 16 of 105 exact duplicates on the full tape. The existing
heavy-atom skeleton condition retained all 105 while requiring keys
for 843 drawings. That reduces equality work. The ordered full-key
receipt still needs the exact key for each drawing.
[Experiment](../experiments/2026-11-28_makefast-eval_znp-key-routes.md)

Failure locus: implementation

### 2026-11-28: Stereo-retaining issuer stage profile

The frozen issuer spent 97.70% of exact-key CPU time in
tautomer canonicalisation on 10,000 sampled W1 C3 drawings.
All keys reproduced at 14.52 CPU-ms each. Direct parent
InChI changed 405 keys. The warm issuer passes the fixed-panel
component gate. Hidden and newly generated misses still pay
the exact canonicalisation cost.
[Experiment](../experiments/2026-11-28_makefast-eval_frozen-issuer-keys.md)

Failure locus: implementation

### 2026-11-28: Metric-key ties in placement

Ordering the depth-435 F0 tie witness by score and exact
metric key restored the same order in three signed replays.
Replacing minimum-rank features with ordinal ones changed
205 issuer shortlist positions. Keeping the fitted feature
law and ordering tied placements by exact metric key left
all 390,143 slot scores unchanged in each replay.
[Experiment](../experiments/2026-11-28_makefast-eval_c2-identity.md)

Failure locus: implementation

### 2026-11-28: Key only the release's live prefixes and comparisons

The frozen issuer's exact prefix replaced 73,672 keys with
18,446 on W1 C3 and 49,990 with 12,500 per NP500-right arm.
The signed issued files were byte-identical. Preserve writer
skeleton collisions and the full-pool analog and offer novelty
comparisons, using their existing exact-key gates. A blanket
archive prime is unnecessary for these release paths.
[Experiment](../experiments/2026-11-28_makefast-eval_pool-key-preparation.md)

Failure locus: implementation

### 2026-11-28: Put full z_np key receipts off the read path

Cold truth matching computed 34 exact keys on both 41,797-row
drawing orders and reproduced every owner rank and the historical
MRR. The actual skeleton deduper reproduced all 105 duplicate
decisions and both derived distinct top-25 files. The shared
scratch namespace used 856 keys for scoring and dedup together.
The proposal producer preserved the signed bytes with zero keys.
The frozen W1 C3, NP500-right and H1 issuer prefixes reproduced
all six issued files and the per-owner reciprocal-rank buffers.
[Experiment](../experiments/2026-11-28_makefast-eval_znp-key-routes.md)

Failure locus: implementation
