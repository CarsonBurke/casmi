---
date: 2026-12-12
line: discovery
arm: path-ladder-table
status: completed
result: "39624/73/75. Bit-exact packed moments for 1,831,563 sampled FIT and 29,280,243 scheduled evaluation cuts. FIT B128 median 126.26→8.43 µs. Reused 100% receiver/raw and 91.6% supplied historical rows."
topics: inverse, architecture, speed
code: scripts/discovery/path_ladder_table.py, scripts/discovery/path_ladder_issue.py
scratch: data/tmp/discovery_path_ladder_20261212/
---

## 2026-12-12 · Retain measured transitions on the final K1/K2 reader's physical axes

Search for trajectory-ladder, ladder and 39524 found [39253](2026-12-12_discovery_trajectory-ladder.md) +.010876 with oriented same-scan neutral transitions, [39524/25](2026-12-12_discovery_trajectory-ladder-raw.md) +.01341/+.02715 against direct search but subsequent replacement of the selected offers lost .00026/.02524 with a fixed independent reader. [39486/39508](2026-12-12_discovery_path-counts-table.md) verified the signed physical loader. Reuse the original [moments](../../scripts/discovery/trajectory_ladder_marks.py) on these existing released cuts. No new retrieval, answer access, training or scoring. Preserve exact orientation, hydrogen transfer states, physical charge modes, peak order and virtual carrier states.

The 84,495,923 native FIT cut aliases and 12,211,345 corresponding 64-byte moment rows are already on the signed physical K1 axis. Receiver has 88,171,434 candidate positions and raw has 247,143,324 across six shards. Join the strict subset by physical owner, candidate address, oriented side, parent and active scan tuple. For the separate historical supplied panel first check neutral acquisition coverage under the raw release. Per-ion carrier code may differ between profiles because two singly charged ions in one scan cancel the same carrier. All quantities used by the existing neutral operator, including parent mass and loss, must agree before reuse. Do not rediscover published marks.

Profile a contiguous FIT block, benchmark byte-preserving compaction, and count exact historical acquisition overlap. Initial 2 CPU, 3 GiB cpujob .003 CPU-h .95 GiB anonymous, 2.0 GiB mapped and 29s vs .5 GiB imports, 2–3s for authenticating existing observations. Predict >40% empty moment groups and median FIT owner <256 distinct directional rows after companding. If compact exact release would save under 35% storage prefer reusing source as is. Unit tests two CPUs 3 GiB cap 30s, .002 CPU-h and 1.2 GiB mapped vs .5 GiB imports plus native compiler. Larger projection and GPU budgets follow the measured overlap and authorization.

### 2026-12-12 · Physical scope and release budgets

39596 stopped in the sampler after an invalid 32-byte reshape. 39602 corrected the view and measured 83,898 empty groups among the first 262,144 FIT entries and 162,348 distinct rows. The direct 1.12 GB FIT input already fits, so reuse the existing immutable aliases and moments without a new FIT table. Across 44,466 signed raw profiles, 2,248 neutral acquisition identities after removing only carrier column 6, all 845 of 845 supplied historical acquisition identities were represented. All byte fields except that carrier are compared for this diagnostic. 4.49 CPU-s, 1.19 GiB RSS, .53 GiB anonymous. Some historical controlled drawings can be outside the catalogued support. Reuse exact archived per-owner mass signatures wherever available. On explicit lead authorization measure only previously absent historical signatures with the original operator. Every active scan independently verifies equal carrier within each pair. In the original operator carrier enters only through this assertion. The raw and receiver projections must match entire original measured tuples including carrier, with no missing rows. Predict >90% of historical signatures already represented.

Receiver compact projection via cpujob 4 CPUs 4 GiB 43s, .005 CPU-h, 1.2 GiB anonymous / 3.4 GiB mapped vs .5 GiB imports, ~.4 GiB selected words and ~4s opening the signed bridge plus sparse reads. Historical and both raw roles via cpujob 4 CPUs 6 GiB 81s, .012 CPU-h, 2.5 GiB anon and 5.1 GiB mapped vs 3.5s for signed raw inventories, .6 GiB import, signed raw shard rows and sparse reads. Use the validated immutable-column readers from 39426 and direct signed receipts from 39253. New projection aliases mapped into one 64-byte moment array shared across policy views, avoiding any new per-peak or repeated event tensors.

Priority 2 GPU tests per profile 4 CPUs 4 GiB host 7 GiB device ≤24s. First FIT projection uses only the ordered K1 offsets, signed owner index and exact FIT ladder payload. Check arbitrary owner replays and padding against the original gather. Forecast .003 CPU-h, 6–11 GPU-s, 1.8 GiB RSS .9 GiB anonymous and ~1.45 GiB device vs ~.6 GiB imports and ~1.1 GiB signed FIT inputs. For receiver and raw roles use integration profiles against the previously verified complete table, ≤24s per profile, .004 CPU-h and 10–16 GPU-s, .9–1.7 GiB anonymous / ~3.1 GiB mapped and ≤5.5 GiB device. Predict under 50 μs per B128 gather of ~10 MB, vs physical minimum ~6 μs at 1.79 TB/s before arbitrary group indexing.

### 2026-12-12 · Reuse and the genuinely absent observations

39624 authenticated the signed 84,495,923 FIT aliases and 12,211,345 moment rows directly in .791s through path_archive.Column staging. [The table](../../scripts/discovery/path_ladder_table.py) preserves the original pack and returns two directional 32-byte moment rows per bridge through table.ladder(ids, b). [The paired profile](../../scripts/discovery/path_ladder_profile.py) used 1,831,563 real FIT cuts in twelve replay batches, including repeated and reordered owner ids and static padding. Exact equality to trajectory_ladder.gather. Median and p95 126.26/132.22 → 8.43/21.24 µs excluding upstream inventory loading and feature projections. 5.35 CPU-s, 1.59 GiB mapped / .94 GiB anonymous, 1.18 GiB device. The standalone FIT check opened only the two signed addressing columns and complete ladder inputs. No duplicate FIT projection. [Four fixtures](../../tests/test_discovery_path_ladder_table.py) passed at 39662 including negative moment shifts, duplicate intervals, altered carriers, parent H, high-word and oriented-side keys and owner repeats, .58 GiB anonymous.

39663 signed [receiver](../../data/tmp/discovery_path_ladder_20261212/receiver/receipt.json) 884264da47ac54ead55c6545e212d9baec6aad8f22c4198f6a60c1c37480d2eb, 296,022,477 bytes. All 2,249,921 retained physical positions covered, 21,579,785 cuts pointing to 3,276,575 source moments. Owner identity, physical formula interval, side and whole payload bytes, both original root fields and retained order checked before taking addresses. 21.34 CPU-s, 3.95 GiB RSS, 1.17 GiB anonymous. Loading sparse memory-mapped support caused page reclaim and 26.69s wall, above 12–19 CPU-s forecast. The persisted projection avoids touching these broad tables in subsequent fits.

39665 signed all four raw supports through the six 39426 shards with caller menu id, physical position, oriented cut, parent, both roots and every bit of the virtual measurement profile, including assigned carrier. [History](../../data/tmp/discovery_path_ladder_20261212/history/receipt.json) c9be1a7676c57e85164d8bbcc229d12d58c456b6671a5a55c4dca1b678b937dd shares 514,283 moment rows across 1,702,972 full and 1,703,755 products cut aliases, 46,543,646 bytes. [Prospective](../../data/tmp/discovery_path_ladder_20261212/prospective/receipt.json) ebfa13cc6e1a860d36619d7ccaec593aaef3116b5457f2cc2007f5c348dcbb1a shares 576,438 rows across 1,869,272 full and 1,866,649 products, 51,838,355 bytes. No receiver or raw chemistry was projected again.

[Supplied historical](../../data/tmp/discovery_path_ladder_20261212/historical/receipt.json) 52d1f93a16fcda558fe48fabe1cda74ab69b87887482b728b8773366aff04f29, 8,232,442 bytes. Reused exact raw neutral moment releases on 74,235 of 94,409 owner-specific signatures, 78.6% vs >90% forecast. This nevertheless covered 500,961/546,969 cut rows (91.6%). The other 20,174 exact signatures were measured once with the same original moments implementation. The owner key hashes all 96 measured rows and every input column except adduct. Carrier equality within scan is checked independently, the sole place where the neutral operator consults that column. The inventory key uses both uint64 words of each oriented side and parent plus bond order. No hash-only merges for inventory matching. The six-shard [issuer](../../scripts/discovery/path_ladder_issue.py) used 15.84 CPU-s, 3.56 GiB RSS, 1.41 GiB anonymous, 19.08s elapsed including all historical and raw addresses. All payloads are pinned by their new receipts and hashed again while staging.

### 2026-12-12 · 39673 and 39675 complete evaluation replay

Mounted each full release with the original path reader and verified the activation tensor shape alongside counts and peaks. Checked every scheduled K1 moment byte against the original trajectory_ladder.gather from the same physical projection. Total 29,280,243 live rows including repeats from balancing. Median times are interleaved A/B/B/A across B128 batches on the shared GPU, excluding the upstream pack. No training, target reading or grading.

| Supply | Live rows | Old µs | New µs | New p95 µs |
|---|---:|---:|---:|---:|
| Receiver | 21,580,025 | 125.95 | 8.19 | 9.47 |
| Historical | 557,118 | 80.83 | 5.89 | 10.76 |
| History full | 1,703,400 | 113.66 | 8.19 | 14.37 |
| History products | 1,703,779 | 113.34 | 8.19 | 10.70 |
| Prospective full | 1,869,272 | 93.28 | 6.91 | 10.31 |
| Prospective products | 1,866,649 | 90.58 | 7.20 | 13.05 |

39673 staged receiver and historical supplements in .197s and .008s respectively. 10.06 CPU-s, 1.99 GiB RSS, 1.27 GiB anonymous and 5.18 GiB device reserved. 39675 9.51 CPU-s, 2.83 GiB RSS, 1.79 GiB anonymous and .76 GiB device reserved. The sign of the effect in a learned two-cut reader remains open.
