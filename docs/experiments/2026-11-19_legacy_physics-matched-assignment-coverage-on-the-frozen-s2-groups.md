---
date: 2026-11-19
line: legacy
arm: physics-matched-assignment-coverage-on-the-frozen-s2-groups
status: legacy
result: matched measured pairs for 4,920 S2 members: Enveda-180 known-CE 6,420 pairs, other libraries 410 known-CE; only 8 formulas support a near-isomer read outside Enveda-180
topics: forward-model, data-sources
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 13139 at b2b89c7b
---
### Physics · Matched assignment coverage on the frozen S2 groups (2026-11-19, CPU)

From 4,920 list-member truths in the 1,000 ksel S2 groups, find one native scan pair per
member pair. Require distinct metric keys and registered mirror components, the same
library, domain and singly charged adduct, at least four retained peaks, and precursor
agreement within max(30 ppm, .003 Da). Match all ordered known CE values within two
recorded units or put two unrecorded CE vectors into the separate sensitivity cell.
This prices the paired assignment panel for the physics head. Its groups are held out
for that head and may have pretrained-model exposure.

| Source | Recorded CE | Measured pairs | Groups | Tanimoto at least .7 pairs / formulas |
|---|---|---:|---:|---:|
| Enveda-180 | Known | 6,420 | 795 | 25 / 23 |
| Other libraries | Known | 410 | 182 | 11 / 8 |
| Other libraries | Unrecorded | 308 | 113 | 111 / 40 |

Matched known-energy coverage outside Enveda-180 was broader than predicted, but
only eight formulas support the near-isomer read there. Use S2 for the broad
own-versus-swapped mechanism and the frozen clean rethink T1 panel as an independent
comparison where its initializer bindings permit. Neither set on its own supports a
precise outside-Enveda near-isomer effect. Unrecorded CE remains a sensitivity read.
Within-library recorded values do not prove matching CE units or instrument model.

Both runs used zero GPU and produced byte-identical pair and summary files. The
first used 1.29 scoped CPU-s, .41 GiB anonymous and .96 GiB process RSS. Direct
mapped reads of the registered condition columns removed the Torch import and used
2.43 scoped CPU-s, .16 GiB anonymous and .37 GiB process RSS. The first had 3 s wall
versus 10 s on the repeat, including mapped reads.
[Protocol and predictions](docs/history/physics-2026-11-19.md#price-the-matched-measurement-panel) ·
[Builder](scripts/physics/matched_panel.py) ·
[Scan pairs](data/tmp/physics_20261119/matched_panel/pairs.parquet) ·
[Support breakdown](data/tmp/physics_20261119/matched_panel/summary.tsv) ·
[Inputs and resources](data/tmp/physics_20261119/matched_panel/usage.json) ·
[First resource receipt](data/tmp/physics_20261119/matched_panel_first/usage.json).

