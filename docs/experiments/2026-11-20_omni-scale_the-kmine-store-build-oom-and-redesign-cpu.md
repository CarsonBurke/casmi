---
date: 2026-11-20
line: omni-scale
arm: the-kmine-store-build-oom-and-redesign-cpu
status: completed
result: kmine store build OOM (past 20 GB, a PackedStore per ref) fixed by append_store: packing anon 1.6-2.3 GB, steps peak 3.5 GB; sweep reads about 5.6x the 75.5 GB needed
topics: compute-infra, speed
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22542 at b2b89c7b
---
### 2026-11-20 · omni-scale: the kmine store build, OOM and redesign · CPU measurement

**What grew.** Runs 1 to 3 of `mine store` on draw v3 went past the
20 GB cap. Memory was sampled every 5 s from memory.stat (run 3):
- Featurising 1,165,798 new structures held 4.9 GB anon.
- Then anon rose from 4.05 GB to 21.36 GB in 60 s, with file pages at
  about 0, before any packing reads.
- Cause: `store()` built a new `PackedStore` and `MolStore` object for
  each of the 4,090,180 refs, and `pack_store` groups refs by object, so
  each held its own maps.

**Redesign** (commits 094c9d4 to a1b0ac6; red-teamed, its two findings
fixed):
- kgroups' 1,322,367 rows are a reflink copy: no reads, no new extents.
- `append_store` packs the 2,767,813 sampled rows straight into room
  grown at the end of each column's file, 2,048 records a chunk. There is
  no scratch store, no Python list of refs and no concatenation.
- Status is the commit point, and each grown header is fsynced.
- The store renames into place last.
- Appended rows take molecule-cache order, so the cache is read in one
  forward sweep.

**Measured peak after the fix.**
- Packing phase (runs 6 to 9): anon 1.6 to 2.3 GB, memory.current at most
  3.06 GB.
- Steps after packing, measured alone: 18 CPU-s, scope peak 3.5 GB, set
  by the records lookup.
- Proposed cap: 4.2 GB.

**I/O.**
- About 75.5 GB of record bytes are needed.
- The sweep reads about 5.6x that: 10.7 MB/s read against 1.9 MB/s
  written. Our rows are 19% of the 478 GB cache, the cache is
  zstd-compressed (128 KB encoded extents, read whole), and read-ahead
  spans merge the gaps.
- The ordering step raised reads from 3 to 21 MB/s, at IOWeight=1 with
  about 400 MB/s of other jobs' reads on the disk.
- The build waits on the lead's go.

