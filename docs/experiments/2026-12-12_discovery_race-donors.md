---
date: 2026-12-12
line: discovery
arm: race-donors
status: completed
result: "Three-way W changed 1,434/2,283 exposed leaders vs Duplex (62.81%) and retained 150,544/285,139 same-row physical certificates (52.80%) before spelling."
topics: inverse, generation, writer, dev-panels
code: scripts/discovery/race_donors.py
scratch: data/tmp/discovery_race_donors_20261212/
---

## 2026-12-12: race-donors (discovery)

Search retrieval-race-production and duplex-regate found [41446/47](2026-12-12_discovery_retrieval-race-production.md) 28,966/52,125 changed catalogue finalists, [40963/71/95](2026-12-12_discovery_duplex-donors.md) and [41021/22](2026-12-12_discovery_duplex-regate.md). Refresh [public donor](../ideas/convergent-edit-search.md) parent nomination and generated-product prices on history and prospective only, keeping the exact 80,768,311 parent prices and candidate and atom contracts. Compute Free, rank and adaptive scores separately on each packed tile, then take FP32 arithmetic mean in that order. No compact contraction approximation. Compare each member's GEMM against direct products on a systematic sample. Restore the missing measured queries using the signed scorer. Expect 270–288k slots, >50% changed leaders vs Duplex and small incremental joint-score change (<.003 absolute) over retariffing existing W. Downstream grade separate. No claims about deployment, held roles or public transfer.

Use 40963–95 real profile as floor. Parent GPU 3 CPUs 6 GiB host 8 GiB device 51s .008 CPU-h 18–27 GPU-s 4 GiB RSS and 3 anonymous vs 40963 startup + three times 4.81s compute, ~4 GiB device for weights, activations and measured query/parent pointers. Geometry 4 CPUs 5 GiB 185s .083 CPU-h, 3.3 GiB RSS 2.75 anonymous vs 282.7 CPU-s, 2.67 anonymous 40971 on the same 13M canonicalization contract. Final price GPU 2 CPUs 6 GiB host 7 GiB device 43s .005 CPU-h, 14–20 GPU-s 4.8 GiB RSS 2.6 anonymous vs 40995 4.14s plus triple calculation and verification. Reuse prior 40979 literal fixture, parent score direct checks and exact shared projections.

### 2026-12-12 · 41477 parent pricing

[41477](../../data/tmp/discovery_race_donors_20261212/diagnostic/price.json) exact 3,487,778 parents and 80,768,311 priced positions, 1,164 direct single-member checks with maximum absolute error 8.11e−6. All three models agreed on active observations including measured owners with no catalogue support. 2.32s layout plus 23.54s pricing, 42.07 process CPU-s, 2.73 GiB RSS, 2.04 anonymous and 5.16 device reserved. The private stage will load these same weights with fewer position indices but also hash 1.4 GB of feature tape. Use 56s guard in case of competing GPU fits and file cache reclaim, expected 20–28s given 41477.

### 2026-12-12 · Fresh joint reader inputs

[41485](../../data/tmp/discovery_race_donors_20261212/diagnostic/geometry.json) certified 13,512,784 actions with two refusals. Inventory left 1,344,375 unlisted placements across 1,299,033 distinct physical graphs. 318.27 CPU-s, 3.32 GiB RSS, 2.77 anonymous. Canonicalization took 65.36s, inventory 18.97s. [41501](../../data/tmp/discovery_race_donors_20261212/diagnostic/acquire.json) priced the latter in 3.82s. 15.45 CPU-s, 4.04 GiB RSS, 1.96 anonymous and 4.25 device reserved. Mapped tape contributes to the 4.22 GiB charged peak. A repeat final acquisition can request one CPU and 5 GiB host.

| Panel | Active | Shared with Duplex | Changed first | Empty rows |
|---|---:|---:|---:|---:|
| History | 107,144 | 56,641 | 534/845 | 0 |
| Prospective | 177,995 | 93,903 | 900/1,438 | 16 |

Reopened both versions after signing, verified SHA256 and compared each row as a set of literal certificate bytes. Every active entry was distinct within its row and every nonempty fresh row shared at least one graph with Duplex. This measures search movement before spelling, aliases or reader selection. No targets used. The incremental RR comparison against repricing fixed Duplex proposals belongs to retrieval's downstream grade.

Final receipt `ca1e15869b6eb09a470b012e994b67083b77689aecfa3d8efbd9d81df0a7992c` binds both NPZ releases. Retain those files and three receipts. Retire rows, candidate geometry and packed fingerprint intermediates after verification. Replay with `python -m scripts.discovery.race_donors STEP --pin SHA` in price, geometry, acquire order using each receipt's upstream SHA.
