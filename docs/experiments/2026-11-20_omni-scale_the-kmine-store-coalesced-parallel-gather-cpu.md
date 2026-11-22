---
date: 2026-11-20
line: omni-scale
arm: the-kmine-store-coalesced-parallel-gather-cpu
status: completed
result: coalesced parallel gather built kmine (4,090,180 records) in 15.4 min vs 4-6 predicted (3x miss): gather 10 min at 0.75 GiB/s, fsync 4.5 min; reads 6.5x logical over needed
topics: speed, compute-infra
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22630 at b2b89c7b
---
### 2026-11-20 · omni-scale: the kmine store, coalesced parallel gather (store12) · CPU measurement against prediction

**Change** (commits a7a576d, 1f3d25d). `kpack.append_store` now gathers
in blocks of about 16 MB of needed source bytes:
- Per column, it sorts the byte ranges and coalesces gaps under 1 MB into
  requests of up to 16 MB.
- It reads them with `os.preadv` on 16 threads and scatters them in a
  nogil numba kernel.
- It applies the record transforms nogil, pwrites to the grown tail and
  fadvises DONTNEED behind both.
- A build that dies after its packing commit resumes at the pool step
  instead of the sweep.

Run as a short burst at default CPU and IO weights, with a 4.2G cap.

**Predicted:** 4 to 6 min wall (the lead: under 5 min for the read).

**Measured:** 15.4 min, a miss of about 3x.
- The gather took about 10 min at 0.75 GiB/s logical (1.0 early, about
  0.5 late), with reader threads in D state in `btrfs_search_slot`.
- An fsync of the tails then took about 4.5 min, and the end phase
  about 20 s.
- Reads: 448.2 GiB logical and 127 GB physical, for 68.6 GiB needed.
  Amplification is 6.5x logical over needed and 1.7x physical over
  needed.
- 1,457 CPU-s, 15.3 GB written.
- Anon peak 4.17 GB, at the cap. Block buffers held about 2.2 GB, not
  the 1 GB predicted.

So the model was wrong in two places. The cost per extent of btrfs
lookups on the compressed cache grows as the reads spread out. The
dirty tails were also left to one fsync at the end.

For the next store:
- Flush the tails incrementally.
- Size blocks from the memory budget.
- Log progress per block.
- Choose sampled refs by cache locality, by whole extents or clusters
  (the lead's idea; size its design effect when drawn).

**Result.**
- `data/e2s/kmine`: 4,090,180 records (1,322,367 + 2,767,813), universe
  3,865,296.
- Spot check: 2,002 appended rows checked against the cache and 500
  kgroups rows against kgroups, all equal.

