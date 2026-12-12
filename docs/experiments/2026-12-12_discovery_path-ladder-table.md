---
date: 2026-12-12
line: discovery
arm: path-ladder-table
status: running
result: unknown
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
