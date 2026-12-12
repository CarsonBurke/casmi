---
date: 2026-12-12
line: discovery
arm: observed-sites
status: running
result: unknown
topics: inverse, architecture, speed
code: scripts/discovery/observed_sites.py
---

## 2026-12-12 · Portable catalogue topology

Records searches for graph codec, packed graph and rel-sites, plus docs/data.md, identified [38549](2026-12-12_discovery_rel-sites.md), the full native drawn CSR and [38696](2026-12-12_discovery_ion-bridge.md). A portable deployment needs 48-site graph rows on demand after candidate selection, preferably also the complete raw atom axis and bonds for bridge incidence. 90,821,723 dense catalogue site tensors would consume 34.88 GB uncompressed and hide contractions. Preserve the original graph instead, in exact physical order. Profile a compact atom dictionary, endpoint and bond bit packing, and independently compressed sequential chunks, then verify observed readout against the original native site transform. Do not derive candidate structure sets from test data.

Predict at most 15 GB raw packed topology, under 5 GB compressed, no atom or edge byte differences, and <1s CPU per 100k selected rows after source loading. Profile physically stratified native draws and compare first-pass decompression and readout. No query data. CPU only, 4 CPUs 4 GiB 85s, .005–.013 CPU-h prediction, 2 GiB RSS and .85 GiB anonymous. Floor .4 GiB import baseline plus two raw graph blocks and compressed buffers, .5 CPU-s/GB input hashing plus import and first JIT time. Test files 2 CPUs 4 GiB 58s, .003 CPU-h, .8 GiB RSS vs .4 GiB imports, no GPU.
