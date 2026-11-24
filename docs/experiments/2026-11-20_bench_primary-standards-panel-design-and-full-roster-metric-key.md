---
date: 2026-11-20
line: bench
arm: primary-standards-panel-design-and-full-roster-metric-key
status: unknown
result: unknown
parent: One native frozen F execution path
---
### 2026-11-20 · Primary standards-panel design and full-roster metric-key price

**Key-service prediction.** Use a deterministic 1/1024 hash sample of
distinct C2 W1-inferred-formula drawings from the full native retrieval
pool. Remove literal cached keys and sparse IsomerStore hits before
pricing the misses. Expect roughly 8,100 misses in the sample, and
30–90 scoped CPU-s for one exact parse, stereo removal, canonicalization,
and InChI pass. The projection also touches the pool's narrow columns
and the existing cache index. Predict <1.5 GiB peak anon and zero GPU.
The initial measured lower bound for implementation overhead is the sum
of the four native operations. Its biggest uncertainty is the cost of
enumerating tautomers under RDKit 2026.03.3 on uncached edit products.
No metric-key cache writes during this price study.

The real sample has 10,193 distinct drawings, 2,152 literal cache hits,
111 sparse indexed hits, and 7,930 misses. The full scoped run used
83.84 CPU-s and 2.67 GiB peak anon, above the input extraction forecast.
The four native phases total ~71.3 CPU-s, ~8.99 ms per miss. Non-catalogue
drawings (5,246) average 12.27 ms, and the 2,684 catalogue drawings
average 2.59 ms. Canonicalization accounts for ~95% on this mix.
The 5% highest-cost drawings consume 71% of canonicalization CPU.
Many examined heavy examples reach the native enumeration caps.

**Exact transform-pruning prediction.** In the same frozen missing-key
sample, compile a superset of each pinned RDKit rule using atom element
constraints and heavy-atom adjacency. A rule without a topology match
cannot fire in any descendant tautomer. Evaluate native canonicalization
with only possible rules in the original order, at unchanged caps and
score. Preserve every key, including at the measured high-cost tail.
Predict 5–20% fewer canonicalization CPU-s from omitting repeated
impossible SMARTS searches, plus at most 2 CPU-s for the once-per-input
relaxed matches and rule-subset compilation. Minimum is native
enumeration and scoring on active rules. Estimate <0.5 GiB peak anon
because the 7,930-row sample is already frozen. Zero GPU. Treat
disagreement as a failed optimization, regardless of speed.

**Native allocator comparison.** A stratified 248-row read found a
~22% speedup from preloading jemalloc while calling the same pinned
RDKit API. Validate on the complete 7,930-miss profile sample, with input,
tautomer options, canonical scoring and InChI unchanged. Predict 50–62
CPU-s of key service versus 71.3 native, zero key mismatches, zero GPU
and <.25 GiB anon. The native phases under jemalloc are the measured
service floor for a bounded bulk launcher on the unchanged library.

**Combined worker-path prediction.** Topology pruning alone reproduced
all 7,930 keys, averaging 19.11/37 possible transforms. It used 58.42
CPU-s of row service versus 71.32 unpruned (−18.1%). The highest-cost
5% fell from 48.15 to 38.75 CPU-s. Combine the native allocator and
topological rule screen with eight bounded forkserver workers and
dynamically scheduled 32-row chunks. This qualifies the real sample
using native rule subsets supplied as JSON, with no temporary file
per subset. Predict 40–55 CPU-s of key service and 0.5–1.2 GiB peak anon
including eight imports, upper bound 2 CPU-s for queue serialization.
Minimum is the sum of optimized native operations and 7,930-row
input/output. Require exact parity across the full sample before pricing.

The eight-worker optimized path reproduced all keys using 55.59 key
CPU-s, 57.77 scoped CPU-s, 9.87 wall-s, and .751 GiB anon. The native
serial allocator-only run also reproduced all keys and used 53.66
key CPU-s (−24.8%). Compare allocator-only with the same eight-worker
path before projecting topology savings under parallel load. Also
qualify the optimized single-worker floor. Predict 50–70 and 40–55
key CPU-s, respectively, 100% parity, zero GPU, with peak anon ≤1.2 and
.25 GiB. These are profiles over the same 7,930 real cache misses.

**Collection census replay.** Rejoin the local allowed source
metadata, the current key/formula exclusion manifests, and copy-group
indices. Verify the outcome-blind counts and collateral vetoes for
each combination on the consolidated recipe. Predict 4–9 CPU-s,
<1.3 GiB anon, zero GPU. Minimum is projecting saved record, training
and copy IDs, with no scoring or molecular feature rebuild.

**Final key price.** Under jemalloc, the stock 8-worker run matched all
7,930 reference keys with 51.61 key CPU-s, 53.74 scoped CPU-s, 8.61 wall-s,
and .670 GiB anon. On 8.29M misses these rates imply 14.99 CPU-h for the
keys and ~15.61 including measured worker-path overhead, before bulk
input selection and writes. Topology pruning with jemalloc matched
all keys at both worker counts. It took 47.14 key CPU-s on one worker
(13.69 CPU-h projected) and 55.59 on eight. Choose native jemalloc at
the measured eight-worker throughput. These work prices supersede the
earlier 11.5–34.5 CPU-h range. The shared cache will need bounded
incremental commits. No full append was run.
[Baseline](data/tmp/bench_20261120/key_price/baseline.json) ·
[Native eight-worker receipt](data/tmp/bench_20261120/key_price/native_8.json) ·
[Topology receipts](data/tmp/bench_20261120/key_price/topology_1.json)

**Primary-panel recommendation.** Outcome-blind metadata replay used
5.99 CPU-s, 1.00 GiB peak anon and zero GPU. WFSR + Tübingen gives 1,170
provisionally eligible keys after removing four cross-label conflicts.
The full-source key/formula veto removes 141,510 c2 measured spectra
and 277 bench TRAIN bags. Copy closures beyond the existing n≥4
ledger and two unresolved formulas remain. WFSR + ACONN Round 1
gives 1,960 keys across Orbitrap and QTOF, with 211,793 c2 training
scans removed by the same nominal rule. Use the larger ACONN lineage's
exclusion if requiring complete lab holdout. The masked frozen
incumbents are exposure-affected references. Use a guarded common
roster to compare new fits independently. Exact W1 needs
three ranker ensembles and a clean forward lineage. Archived
receipts price a guarded fit plus H1-sized replay at 1.4–2.5 GPU-h
before CPU work. The proposed larger panels need a candidate–scan
count for their own replay budget. [Census](data/tmp/bench_20261120/primary_collection_census.tsv) ·
[Protocol and training price](docs/bench.md#primary-development-proposal)

**Input projection follow-up.** Apply the literal hash predicate before
the formula/query join so only the sampled rows reach it. Verify the
same source counts and key-miss rows as the original receipt. Predict
5–12 CPU-s and <1 GiB anon, zero GPU, with one narrow pool pass and the
existing cache/index reads.

The predicate-only replay still required 2.70 GiB anon, so stream
only the seven needed columns in explicit 262,144-row batches.
Before this second projection, predict 8–20 CPU-s and <.65 GiB
anon. Shared-cache appends can monotonically reduce the miss
sample. Verify identical source drawing counts and no newly
missing drawings relative to the frozen sample.

Explicit streaming cut sampled projection peak anon to 1.66 GiB
(11.75 CPU-s), still above forecast. It kept all 10,193 source
drawings and every shared miss's metadata. Eighteen previous
misses became hits as the shared cache grew during the study.
Time and meter the pool projection, literal scan and graph-ordinal
lookup separately to identify the remaining anonymous peak.
Predict comparable 8–20 CPU-s and <2 GiB anon, zero GPU.

Phase accounting places 1.32 GiB anon before the key lookups.
Filtered string views retain the original parquet batch buffers.
Repack only the sampled rows into owned strings before buffering.
Predict 8–20 CPU-s and <.65 GiB anon for the projection, with the same
source drawing count and current key-hit snapshot.

Owning the sampled strings left the peak at 1.64 GiB (12.86 CPU-s),
so the repack failed this memory hypothesis. Keep explicit batching.
The literal scan adds .34 GiB to the retained pool-projection footprint.
For a full append, meter preparation separately from worker service
and use a bounded ID/spelling projection. [Phase receipt](data/tmp/bench_20261120/key_price/projection_phases.json)

