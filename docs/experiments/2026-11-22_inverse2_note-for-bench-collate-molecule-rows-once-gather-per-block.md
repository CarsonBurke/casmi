---
date: 2026-11-22
line: inverse2
arm: note-for-bench-collate-molecule-rows-once-gather-per-block
status: completed
result: note: invfast's device-built pair codes (67418f6c) cut the S1 qtof read pack 2.2 -> 1.4 GB and collation 235 -> 85 s; a collate-once molecule store with per-block GPU gather is offered to bench, not built
topics: speed, compute-infra
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### Note for bench (unreachable now): collate molecule rows once, gather per block on the GPU

Bench's read packs store each pre-collated batch's dense pair codes (g_pair, L x L per molecule; layout aa0481bb).
Rows of a molecule that recurs across batches (a shortlist candidate under many queries) are collated and stored
again each time. invfast's runtime (67418f6c, layout abd51b23) stores bond lists (g_bond_pos/g_bond) and builds pair
codes on the device. On the S1 qtof part, that cut the pack from 2.2 GB to 1.4 GB, and collation from 235 to 85 s.
The next step: collate each distinct molecule's rows once into a flat store, and have the pack hold only per-block
row indices for the GPU to gather. That pays wherever candidates repeat, as in the shortlist reads, and it makes a
layout change a store rebuild rather than a repack of every read. Not built; it is offered to bench when it returns.

