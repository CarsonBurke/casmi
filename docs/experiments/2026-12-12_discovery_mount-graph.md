---
date: 2026-12-12
line: discovery
arm: mount-graph
status: completed
result: "40040 restored 2,497,669,208 native graph bytes exactly across 90,821,723 rows with 32,896 correction bytes. 40089 eliminated 5.275 GB of re-reads. 40109 projected residual 934→689 MB losslessly."
topics: kaggle-serving, compute-infra, speed
code: scripts/discovery/mount_graph.py
---

## 2026-12-12 · Exact native graphs from the mounted inverse catalogue

[39275](2026-12-12_kaggle_discovery-path.md) exposed a private transfer constraint. Records searches for kaggle-mount, observed_sites and molgraph located the [sequential-mount comparison](2026-11-20_legacy_kaggle-mount-and-reachable-catalogue-decision.md), [38756 exact native graph release](2026-12-12_discovery_observed-sites.md) and [inverse export](2026-11-23_maint_kaggle-offline-catalogue.md). Existing shard records carry all atom features except clipping hydrogen and shifted charge, and all three bond fields. Can these replace the 2,497,669,208-byte native.zst transfer? Require byte-identical native.zst, exactly the signed 1,386 frame hashes. The observation, model and catalogue remain fixed. No query or answer data, no Kaggle changes.

Predict under 20 MB of exceptions and at most 150 CPU-s to reconstruct on the local host. Address all 90,821,723 drawings by inverting db_to_row and keeping original edge order. Output in the exact atom dictionary encounter order and original level-3 zstd frames. Materialize correction information only after a SHA mismatch against the signed target and replay the corrected bytes through the same encoder. Refuse any final discrepancy, including zstd ABI drift. Bound pipeline memory by two adjacent source shards or smaller windows. The full stream requires 35,445,214,571 input bytes plus existing row map and one graph packing pass. 38756 needed 125.95 CPU-s with roundtrip, so the floor here is 40–80 CPU-s of tuple packing and compression. Profile representative blocks including cross-shard and very large molecule ranges before the full graph check. Profile and tests estimated .004 CPU-h, 1.8 GiB RSS, minimum .35 GiB imports plus .34 GiB inverse map + .34 GiB source address map, frame buffers and one slice of source, 2 CPUs 4 GiB 45s. No GPU.

The native dictionary exposes clipped sites directly. Early, middle and tail labels on the 1386-tile axis include charge +3 and no sampled hydrogen above 4. Read all signed frames once before projection and emit sparse (physical row, atom, H, charge) edits. This avoids recovering a varying atom dictionary after a mismatch. Estimate 9–18 CPU-s at a minimum of one SHA per 2.5 GB compressed and 10.34 GB inflation, .003 CPU-h, .6 GiB RSS vs .25 GiB compiler + one block, 1 CPU 2 GiB 40s. Full projection remains gated by exact native compressed SHA, including every unaffected field.

### 2026-12-12 · 40015 and 40034

[40015 sidecar](../../data/tmp/discovery_mount_graph_20261212/restore.bin) SHA 0609e3a7de3f28f2a4d5fc4de3bec9a75997a2161ada79d3f433294c9be89d97. All 2,048 edits on 1,922 drawings in 686 tiles restore charge +3, H=0. The uncompressed NPY table is 32,896 bytes. 10.26 CPU-s, .271 GiB RSS. 40034 reconstructed 22 sampled frames at beginning and end, evenly spaced and shard boundaries using the portable zstd 1.5.7 from mount_zstd. Exact 39,644,075 bytes. 4.17 CPU-s, 3.36s elapsed and 1.291 GiB RSS.

Full check runs the deployment function on all 92 shards sequentially. Inverse address map and source map each .34 GiB, two worst shards ~2 GiB plus runtime scratch and imports. Predict 3.3 GiB RSS, 5 GiB cap. Estimated .028–.045 CPU-h (100–162s), floor ~75 CPU-s for enum packing and compression plus the input read. Three cores with storage and contention variance within 155s. Temporary native.zst under experiment scratch is deleted after verification. Budget 2.50 GB output writes here to test the actual consumer path, extra 2.50 GB read for the whole-file SHA. Profile's mmap sample changes to sequential np.load per shard, no other packing difference.

### 2026-12-12 · 40040 storage variance

40040 measured 77s elapsed through 1.13 GB of 2.50 GB emitted. Host scope reported 67.7s user and 36.3s system CPU, pressure stall 12.3s, 1.53 GB anonymous against 2.86 GB page cache. The extrapolation is 170s or higher given the larger late rows and serial np.load. Extend this same exact check to 238s to include 40% storage and host contention variance, no extra GPU. Inspect source byte counts for unintended repeat reads separately.

### 2026-12-12 · 40040 exact regeneration

[40040 proof](../../data/tmp/discovery_mount_graph_20261212/proof.json) 2e7b3f57aea88e41bbab29bb916cdbee9301c9b38ec4103fe2fe05b2e436ca29. The deployed encoder plus fixed zstd regenerated every one of 1,386 signed graph blocks and 90,821,723 addresses exactly. 2,497,669,208 bytes SHA 44e63a5023effd529cef12d103267e81da5b21a6096f6e65f703b3a17a5e1828 from the old mounted files plus restore.bin. Includes all atom and bond data, no chemistry inference or query filtering. Local 162.55s projection including address checks, 1.16s final digest, 230.84 CPU-s, 3.118 GiB RSS and 3.034 GiB peak anonymous. Transfer and host assumptions still need hosted validation.

40053 exposed that direct Python execution of a numba function using NumPy 2.0 uint8 does not implement the compiled integer promotions. Four of six test fixtures hit OverflowError before evaluation. 40070 reran the intended compiled arithmetic on both widths of bonds, clipped sites, bad inputs and tampering. Six tests passed, 1.24s, .09 GB scope anonymous.

The first cache dropped a shard at the next window containing only its neighbor. The address order within a mass interval sometimes reverses this. Retain through the actual last destination ordinal per source shard. Compare every original request against cache revision with original source digest recovered by undoing those two cache-only lines, original compressed frame checks unchanged. No second encoding or payload pass. Estimate two address maps .68 GiB plus .3 GiB interpreter, 1.3 GiB RSS, .002 CPU-h, floor one forward and one inverse integer array sweep, 1 CPU 3 GiB 32s.

### 2026-12-12 · 40089 one-pass access and remaining transfer question

[40089 proof](../../data/tmp/discovery_mount_graph_20261212/addresses.json) d5fd5dcd0b75b0f4c35031e93ad8da4154fbf7b93b93bf3c580f124885d6e8f3. Address-only audit recovered the complete 40040 producer SHA from the final module after undoing only its last-use cache condition and last-use calculation. It then verified every physical pointer, target tile and source shard. Reads fall from 107 calls to 92 with no re-read, removing 5,275,252,766 bytes and reducing total graph shard inputs to 35,445,214,571 bytes. Encoder and 1,386 signed output checks unchanged. Job .79 CPU-s, .876 GiB RSS. Final deploy code SHA ffcca65d7814eff9f82f1b2508438d68dc0704a57bfc9513da133d5d622aa4d8.

The [residual manifest](../../data/tmp/discovery_mount_catalogue_20261212/delivery/mount.json) after native, presence, SMILES and group regeneration retains 934,065,960 bytes before archive. Test how much of this is actual transfer overhead vs. compact model content. For compression cost only, try identity and byte planes on four-byte columns of all raw checkpoint blocks and reversible modular differences of address columns, leaving existing compressed wheels and public inputs unchanged. Estimate 700–830 MB exact from this path, no training or application changes. Reconstruct all blocks, require byte parity, write only receipt. 1 CPU 2 GiB 48s, no GPU, estimate .004 CPU-h, .52 GiB RSS vs 4 MiB block x 8 staging + .2 GiB interpreter and libzstd. Minimum CPU work two compressions and one decompression per 712 MB new payloads.


### 2026-12-12 · 40109 lossless transfer bound

[Receipt](../../data/tmp/discovery_mount_graph_20261212/entropy.json) a7e85e09317f1a76a8c210fb76f6628a13cc17b111a6040b6ccd0224b8858f10. All 173 compressed blocks restored exactly. Whole-file SHA verified against the staged residual. Each chunk allows raw, zstd, or zstd over reversible per-byte planes, using first differences for addresses. Includes nine bytes per block for two lengths and mode.

| Member | Original bytes | Reversible bytes |
| --- | ---: | ---: |
| structure.pt | 398,609,678 | 340,648,490 |
| transfer.pt | 176,310,530 | 77,081,595 |
| identity/key.npy | 42,633,180 | 23,095,600 |
| identity/key_rows.npy | 24,361,872 | 1,866,026 |
| identity/shared.npz | 71,068,968 | 25,323,914 |

The compact transfer would be 689,097,357 bytes excluding archive overhead, versus 934,065,960. The two model states plus those identity arrays, public.zst and restore.bin take 568,755,295 bytes in this encoding. The rest carries compatibility wheels, metadata, certification and the exact compressor. These are achievable sizes, with no proof of a theoretical entropy minimum. The stronger structural saving is regenerating exact fields from existing authorized mounts. Keep the staged residual unchanged as it fits. No upload, no use of test observations or model quantization. CPU 16.76s and RSS .191 GiB. The deployed package still requires hosted verification.

40116 passed all seven final fixtures including the backwards shard transition. 1.35s test runtime and .09 GB peak anonymous.
