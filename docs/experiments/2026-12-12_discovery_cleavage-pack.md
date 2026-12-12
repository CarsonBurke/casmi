---
date: 2026-12-12
line: discovery
arm: cleavage-pack
status: completed
result: "38767 and 38769 FIT and receiver matched all 695 batch counts and 2,028 owner rows byte for byte. B128 median 20.48 μs per batch, 2.90 GiB FIT resident, 8 tests passed."
topics: inverse, architecture, speed
code: src/casmi/inverse/cleavage_pack.py
---

## 2026-12-12 · Exact variable-length inputs on a fixed execution graph

Search for ion-bridge and rel-pool found [38696 and 38698](2026-12-12_discovery_ion-bridge.md), 147,436,017 assigned events and 78,029,390 cuts across both physical roles, and [38519](2026-12-12_discovery_rel-pool.md), the fixed-shape pooled operator. Preserve every theoretical cut, including unsupported events, while avoiding expansion of the worst cut and hit counts over every offer. Use one resident CSR indexed by physical drawings and one by menu positions. Gather rooted atom bytes once on device per distinct cut. Per microbatch compute query spans in parallel, copy payloads with their actual addressing, and zero all padding. Include an explicit device overflow flag. The caller owns scheduling and checks for overflow. No labels are needed for this operator.

Before access I predict bitwise equality with independent NumPy enumeration including both directional roots, full measured associations, all padding and repeated owner rows, and median CUDA graph packing time below .4 ms at 128 owners. Check both real releases independently, including high-cost owners, alongside small fixtures. Profile an entire pass of all owners on a fixed capacity envelope. The 70,902 FIT × 128 and 18,038 receiver × 128 rows have widths determined entirely by observed incidence. No order change to candidate positions, cost truncation, or use of hidden roles.

CPU tests via cpujob 1 CPU 2G, forecast .001 CPU-h and .5 GiB anonymous vs .0003 CPU-h and .25 GiB import floor. CUDA profile through gpuscope priority 2, 2 CPUs 5G host and 14G VRAM. Forecast FIT/receiver 20/11 GPU-s including imports, digesting all signed bytes and first capture, .006/.003 CPU-h, 1.7/1.4 GiB anon, 3.5/2.0 GiB process RSS with file mappings, 5/2 GiB device peak. Expected resident FIT 3.0 GiB, receiver 1.0 GiB. Minimum .4 GiB plus the role measurements, signed inputs read once and a query block for reference comparison. The FIT upload includes ~2.34 GB of active topology bytes, ~1.42 GB cut bytes and .94 GB hit bytes, floor ~.16s at 30 GB/s plus SHA and transient projection pages. At 128 owners, 150k cuts and 210k hits the active copy budget is roughly 20 MB, or .011 ms of ideal 1.79 TB/s transfer before sparse lookups and control overhead. One profile run per role. No new persistent data.

### 2026-12-12 · Physical fidelity

[38758 and 38759](../../tests/test_inverse_cleavage_pack.py) passed six CPU and two CUDA tests. The graph replayed mixed, reversed, repeated and empty queries, changing capacities only between captures. Oversize and invalid-ID runs set an explicit device overflow flag and zeroed addresses and masks. The [packer](../../src/casmi/inverse/cleavage_pack.py) binds every root projection once per drawing and indexes cut starts via an extra menu-wide 32-bit prefix. No graph or hit search runs in a microbatch.

[38767 and 38769](../../scripts/discovery/cleavage_pack_profile.py) used the [physical releases](2026-12-12_discovery_ion-bridge.md) c61429cb and 6114e91f, sites 034085bb and b6dc1df3. SHA-256 pack c803ffff24a2eff36488e5b4ff3b8788296585060140044def47d0c26882bd30 and profile 1d3440da09425858ae73ae9e72e14b53c6d9d72bbd51a3f5d5a933ccf272f5d5. Costs are CUDA events around the captured pack only. All 695 batches matched independent per-batch counts. Every field, including tails and orientations, matched the independent CPU reference on eight nonconsecutive batches per role, including both extrema and the batch containing each largest individual owner. Final short batches repeat valid IDs for the timing exercise, so physical totals below exclude these repeats.

| Role | Owners | Menu cuts | Hits | Byte-checked cuts / hits | Median / p95 μs | Total pack ms | Resident / peak CUDA GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIT | 70,902 | 84,495,923 | 117,920,626 | 1,210,480 / 1,713,796 | 20.48 / 20.93 | 11.44 | 2.900 / 4.060 |
| Receiver | 18,038 | 21,579,785 | 29,515,391 | 1,220,704 / 1,651,008 | 20.48 / 20.86 | 2.93 | .862 / 1.302 |

Cuts/hits occupied .934/.879 and .942/.870 of one maximum capacity per role. Each role had 1,014 distinct byte-checked rows. The host spent 8.47/1.93 seconds opening and authenticating, 1.42/.41 including projection and upload and .19/.08 capturing. CPU use 11.46/3.80 seconds. Process RSS 5.71/2.64 GiB exceeded forecasts while anonymous 1.17/.60 GiB was lower. Reading all mapped topology bytes once inflates file-backed RSS, while retaining only endpoint pairs on the device avoids storing the full 48-row site array. The reserve and answer keys remained outside this test.
