---
date: 2026-12-12
line: discovery
arm: observed-sites
status: completed
result: "38756 / 38766. All 90,821,723 catalogue graphs byte-exact in 2.498 GB, identical 755,116,800 receiver site bytes over 1,966,450 rows."
topics: inverse, architecture, speed
code: scripts/discovery/observed_sites.py
---

## 2026-12-12 · Portable catalogue topology

Records searches for graph codec, packed graph and rel-sites, plus docs/data.md, identified [38549](2026-12-12_discovery_rel-sites.md), the full native drawn CSR and [38696](2026-12-12_discovery_ion-bridge.md). A portable deployment needs 48-site graph rows on demand after candidate selection, preferably also the complete raw atom axis and bonds for bridge incidence. 90,821,723 dense catalogue site tensors would consume 34.88 GB uncompressed and hide contractions. Preserve the original graph instead, in exact physical order. Profile a compact atom dictionary, endpoint and bond bit packing, and independently compressed sequential chunks, then verify observed readout against the original native site transform. Do not derive candidate structure sets from test data.

Predict at most 15 GB raw packed topology, under 5 GB compressed, no atom or edge byte differences, and <1s CPU per 100k selected rows after source loading. Profile physically stratified native draws and compare first-pass decompression and readout. No query data. CPU only, 4 CPUs 4 GiB 85s, .005–.013 CPU-h prediction, 2 GiB RSS and .85 GiB anonymous. Floor .4 GiB import baseline plus two raw graph blocks and compressed buffers, .5 CPU-s/GB input hashing plus import and first JIT time. Test files 2 CPUs 4 GiB 58s, .003 CPU-h, .8 GiB RSS vs .4 GiB imports, no GPU.

### 2026-12-12 · 38752 native tile profile

16 physically distributed tiles on the 90,821,723-address catalogue. Verify all raw fields and endpoint order after dictionary and bond packing, zstd compression and restoration. Verify direct training site bytes on every eleventh address. All exact. 127,634,257 bytes packed to 28,803,676, suggesting ~2.5 GB over the whole catalogue. 6.51 CPU-s, .79 GiB RSS, .47 GiB anonymous, 3.70s inside the producer including JIT. Atom dictionaries are tile-local, codes 16-bit. Bonds preserve order, both endpoints, conjugation and ring membership in 16 bits through 64 atoms, 24 bits thereafter. No invalid graph recovery or deletion.

Build all 1,386 tiles with exact raw-field verification on every record. Total 2,374,627,853 atoms and 2,551,319,499 bonds. Estimate ~.034 CPU-h, 1.4 GiB RSS and .65 GiB anonymous. Floor .3 GiB imports plus 4× tile workspaces and frame queue, 35 GB native read, ~10GB packed, 2.5GB compressed output and 34 CPU-s for zstd encoding at 38752 throughput. Four CPUs, 4 GiB, 163s including storage variance. Separately verify the portable reader on native ids distributed across all tiles, sparse sorted and duplicate negative-pad requests with signed role comparison. Predict .009 CPU-h and 2.2 GiB RSS, 4 CPUs, 4 GiB 76s. Floor .4 GiB imports, one 128MiB sequential buffer, one frame and hash and one decompression per demanded block, and selected site gather. No GPU or mounted raw queries.

### 2026-12-12 · 38756 release and independent verification

[Graph deployment](../../data/tmp/discovery_observed_sites_20261212/graph/identity.json) pin 4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b. Exact restored raw fields checked for every one of 90,821,723 native catalogue ids. 1,386 tiles, 10,343,862,060 packed bytes, 2,497,669,208 bytes of zstd frames plus manifest. 125.95 CPU-s (45.62s elapsed inside producer), 1.18 GiB RSS and .79 GiB scope peak anonymous. 38764 passed three native roundtrip and tamper fixtures through 128 atoms.

38766 read [all signed TRAIN receiver site positions](2026-12-12_discovery_rel-sites.md), 1,966,450 addresses including pad across 1,184 tiles. All 755,116,800 bytes identical, SHA b7b5e4a28a154cf8bfdae3b26972c18e28b4577bb3054725a29e2efcfa6aff4d. 9.255s for the local mounted-style pass, 11.43 total CPU-s, 2.43 GiB RSS and 1.41 GiB anonymous. Throughput .47s per 100k rows on this host, including verified reads. A remote mount's bandwidth may differ. [The consumer](../../scripts/discovery/observed_sites.py) needs numpy, pyarrow, numba and the existing site encoder. A 128MiB sequential stream reads compressed bytes from the start through the last selected block and authenticates and decodes only the blocks needed by this menu.
