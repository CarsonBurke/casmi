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
