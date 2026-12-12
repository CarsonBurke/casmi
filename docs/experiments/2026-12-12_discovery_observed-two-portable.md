---
date: 2026-12-12
line: discovery
arm: observed-two-portable
status: completed
result: "39182 one graph pass. 2,283 raw products owners and all 32,135,638 K1/K2 events exactly matched. Independent isotope recomposition matched both residuals for 1,049,548 K2 events."
topics: inverse, architecture, speed
code: scripts/discovery/observed_two_portable.py, scripts/discovery/observed_two_portable_check.py
scratch: data/tmp/discovery_observed_two_portable_20261212
---

## 2026-12-12 · One mounted graph pass for original and internal ion products

Searches for observed-two-channel and observed-sites found [39125/36](2026-12-12_discovery_observed-two-channel.md), [38756/66](2026-12-12_discovery_observed-sites.md) and [38812/14](2026-12-12_discovery_observed-bridge.md). The stand-alone portable K1 and K2 builders would each scan the 2.498 GB public graph asset for all offered IDs. Build both inventories within one bounded pipeline. Skip calculating declared K1 markers discarded by the virtual carrier transformation. Compare all 2,283 raw development products menus against the signed K1 and K2 releases, including all alternate carriers, isotope allocations, contractions and empty slots. No grades, test ids, scoring or private data. This is a transport parity measurement. Prediction zero changed physical placements, marker order, inventory or residual bytes. Expect to remove exactly one package scan and all discarded K1 declared assignment work. Report actual one-pass duration, with no extrapolated mount speed claim.

Small synthetic CPU fixtures via cpujob, 2 CPUs, 2 GiB, 43 s including cold JIT. Estimate .003 CPU-h .7 GiB RSS, minimum .001 CPU-h .4 GiB imports and tiny arrays. Full parity via 4 CPUs, 6 GiB, 102 s cap. Estimate .018 CPU-h, 3.6 GiB RSS and 2.7 GiB anonymous vs ~.006 CPU-h 1.4 GiB from both K1 references, geometry pass (~10 s in 39125), source verification (~11 CPU-s in 39136), 28.9M event bytes and aggregate checks. Limit simultaneous state by loading each K2 reference only for its comparison.

### 2026-12-12 · Validate retained labels

39173 passed the two owner, repeated physical ID, empty, sodium-independent isotope, split-reader and out-of-order tile checks. 5 s elapsed and .45 GB anonymous. Include an independent elemental recomposition on every event with a heavy precursor isotope in the products menus. Predict nonnegative residual atom counts and mass errors within one tick of the original detector code after preserving the float32 ion observation boundary. Additional .001 CPU-h and ≤.1 GiB per virtual-row bounded arithmetic, unchanged admission.

### 2026-12-12 · Exact transport on the two exposed raw panels

[39182](../../data/tmp/discovery_observed_two_portable_20261212/profile.json) recovered all 2,283 products owners from the original acquisitions and the 288,676 live catalogue placements. 279,508 distinct graphs yielded 3,430,913 bridge boundaries and 4,663,041 ring rows. K1 matched all 3,285,023 events and K2 matched all 28,850,615 events on signed f344b44e. Heavy-precursor K2 events included 778,117 historical and 271,431 prospective. Independently recomposing the ions from their signed atom counts and observed adducts gave nonnegative inventories and exact equality of direct and loss residual ticks for each. This verifies the hypothesized branch assignment arithmetic. It cannot identify the true causal branch.

Use `virtual, two = scripts.discovery.observed_two_portable.build(graph_root, sid, graph_pin, values)`. Local wall components were 8.574 s for the combined graph read, 1.360 s for K1 and 8.615 s for K2. One 2.498 GB sequential graph scan replaces two such scans. Including the K1 and K2 reference readers, parity checks and elemental recomposition, this took 31 s wall, 28.43 CPU-s, 2.62 GiB mapped peak RSS and 2.05 GiB anonymous. The timing includes incidental JIT and local cache effects. No timing on the external mount, score measurement or grading.
