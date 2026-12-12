---
date: 2026-12-12
line: discovery
arm: mount-catalogue
status: running
result: unknown
topics: kaggle-serving, compute-infra, speed
code: scripts/discovery/mount_catalogue*.py
scratch: data/tmp/discovery_mount_catalogue_20261212/
---

## 2026-12-12 · Recover the signed 39151 catalogue using already published private records

Records search for Kaggle, mount, catalogue and 39275 found [cold mount costs](2026-11-20_legacy_kaggle-mount-and-reachable-catalogue-decision.md), [W1 physical source](2026-11-23_maint_kaggle-offline-catalogue.md), [signed deployment](2026-12-12_kaggle_discovery-path.md) and [full native source](2026-12-12_discovery_observed-bank.md). The existing private account holds the required physical inputs. Read-only CLI list and file metadata on 2026-12-12 found 557 files of 105,828,902,532 bytes for marvintmb/casmi-inverse-catalogue-v1. All 368 names and sizes required for the 92 CSR and graph payloads matched the authenticated d52f708b local export after accounting for Kaggle ZIP expansion. marvintmb/casmi-isomers-morgan2 contains 23,250,361,216 byte fp.npy and 364,193,788 byte db_to_row.npy, and marvintmb/casmi-isomers-index has the 90,821,723-row smiles heap, offsets and same group vectors. This metadata cannot attest remote bytes. Require authenticated payloads and all regenerated tile hashes before using any variant. No account changes, hidden observations, grades or training.

[Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks) permits 20 GB of saved output per notebook, chaining via notebook outputs and separate unsaved scratch. It gives no stable minimum scratch size. Create two CPU-only preparation entry points with no internet or competition source. Stream source bytes in increasing offsets, no random per-row GCS calls. The first regenerates the exact 18,186,105,604 byte presence asset. The second recovers the exact 2,497,669,208 byte graph payload using the separately audited sparse exceptions, 1,143,662,717 byte spelling file and metadata. Predictions are zero changed output bytes, new private material .932–1.02 GB before outer packing and no saved notebook over 18.19 GB. Preserve all 39151 serving signatures.

CPU fixture via cpujob 2 cores 3 GiB cap 37 s, expected .003 CPU-h, .7 GiB anonymous, 1.3 GiB RSS versus ~.45 GiB imports. First determine monotone source geometry, verify both exported mappings and local compression behavior. 2 cores 4 GiB cap 43s, 2–12 CPU-s (.0034 CPU-h), 1.5 GiB RSS, 1.2 GiB anonymous. Floor loading and hashing 364 MB maps and building the 363 MB inverse once. Real profile 4 CPUs 7 GiB cap 92s, first, middle and last mass shards, ≥2.5M drawings with verified signatures. Forecast ~15–48 CPU-s, .014 CPU-h and 2.8–4.8 GiB anon/RSS against at least 2.3 GB sequential I/O, two CSR and molecular arrays, Zstandard and SHA. Measure full signed recovery before any upload. Full forecast .12–.25 CPU-h, 4 CPUs 7 GiB, 110 GB native sequential input and 22 GB certified output, plus an independent graph audit. Remote mount data under older measurements at 40–220 MB/s imply 500–2750 seconds in total before CPU costs and possible overlap. Cold mount behavior on current Kaggle hardware unverified.

### 2026-12-12 · Residual deterministic staging

Use the original catalogue proof 61b68815 and content fingerprints for the transmitted subset. Include no catalogs of exposure or acquired labels. Add 32,896 bytes of exact graph exceptions from the separately certified graph worker, a standalone Zstandard 1.5.7 encoder and its distributed license for deterministic recompression on supported CPU hosts. Verify each archived member and compressed transport length. Stage via 2 CPUs 3 GiB 32s, expect 4–10 CPU-s (.003 CPU-h), 1.1 GiB RSS and .68 GiB anonymous. Floor ~2s and .42 GiB for imports plus two streamed 932 MB hashes. CoW clone all complete Btrfs blocks from the signed sources. No account writes.

### 2026-12-12 · Small payload and exact addressing

40025 found NOCOW virtualenv blocks cannot be reflinked to the ordinary data inode. Embedded the two small package files directly. 40030 [transport receipt](../../data/tmp/discovery_mount_catalogue_20261212/delivery/receipt.json) validates all 20 archive members in 934,307,840 bytes, 932,331,520 shared on disk, .49 GiB anonymous and 3.61 CPU-s. SHA-256 11c26148c1a9526a8dd3df736c04ed5b6d9192e4e3ea97dd3481139738d0f72d. The [small signed marker](../../data/tmp/discovery_mount_catalogue_20261212/delivery/mount.json) 6da63ddb lists all required residual sources. Only that material is proposed for upload by the lead.

40062 verified the complete 91,048,415 → 90,821,723 → 90,446,124 physical and representative maps. At 65,536-row windows 124 spans cross a shard and 15 retreat to the preceding shard. Keep both active through each boundary. Largest two adjacent index payloads sum to 2,401,230,482 bytes. .89 GiB peak RSS, .75 GiB anonymous and 1.94 CPU-s. Profile the first, middle and last twelve windows and terminal partial tile (approximately 2.4M rows) under the preregistered profile budget.
