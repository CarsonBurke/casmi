---
date: 2026-12-12
line: discovery
arm: path-multiplicity
status: running
result: unknown
topics: inverse, architecture, speed
code: src/casmi/inverse/path_counts.py, src/casmi/inverse/path_multiplicity.py, scripts/discovery/path_counts_issue.py
scratch: data/tmp/discovery_path_multiplicity_20261212/
---

## 2026-12-12 · Price repeated formula opportunities under a learned exponent

Search for multiplicity and redundant paths found the [full analytic pair integral](2026-12-12_discovery_path-reader.md), [yield controls and selected opportunities](2026-12-12_discovery_yield-grade.md) and [physical coordinates](2026-12-12_discovery_ion-two-cut.md). No exact joint K1+K2 normalization was found. Only .399 of 9,695,240 K2 compositions in the historical selection were distinct. Selection differs from the .611 receiver population. This operator uses strictly physical inputs. No previous answer selections, scores, measured frequencies or hidden data enter the multiplicity computation. No training or scoring here.

Within one physical drawing count each theoretically retained neutral 16-element composition, with attached hydrogen before rearrangement, independently of charge, acquisition, adduct, and path. Two directions per bridge, one central retained product per unordered bridge pair, two per unordered ring pair in the same series class. A learned exponent a prices each opportunity by m^(-a) both at its mark and in the integrated opportunity. With all rates one, a=1 should recover the distinct count exactly to FP32 tolerance. At a=0 the full count and unadjusted gradients should match the released analytic integral. Predict nonzero K1/K2 overlap on >10% of historical drawings and at least 45% of their joint theoretical paths having multiplicity >1.

Compact exact codebook over the one integer per physical route, no per-hit tape. Enumerate via two-word element subtraction and equality-checked open addressing. Independent controls use explicit signed 16-component arithmetic on fixtures, high-multiplicity tails and samples of immutable physical inputs. Device tests check K1 directions, K2 marks, padded capacities, direct summed integrals, both rate gradients and exponent derivatives against this independent enumeration. Profile forward and backward under CUDA graphs on owner batches. Preserve the old signed axes and all files.

First CPU profile uses cpujob 3 GiB and two CPUs, .003 CPU-h with cold Numba vs .0004 CPU-h imports, .9 GiB RSS vs ~.3 GiB plus historical physical columns. Expect <.2s warm to count all historical drawings and under 15 CPU-s projection for 825M FIT opportunities (one two-word subtraction and exact dictionary update per product, at least .17 CPU-s of memory traffic at 40 GB/s for 5 GB source and output). CPU unit fixtures 3 GiB two CPUs .002 CPU-h .8 GiB RSS vs .3 GiB imports. Predict .1–.45 ms GPU per B128 training batch with analytic rates and adjoint excluding upstream model. For ~2.2M formulas, at least 2.2 MB multiplicity plus 4 MB rates and measurements (~4 µs at 1.79 TB/s). Historical GPU profile priority two 3 GiB host, 4 GiB device, two CPUs, ≤30s. Expect .004 CPU-h, 12 GPU-s, 1.8 GiB RSS incl .95 GiB anon, .9 GiB device vs 39194 .86 GiB anon, .3 GiB device, 8.65 CPU-s for the same axes.

### 2026-12-12 · 39380, authentic historical profile and issue budgets

Historical release d2f7c5866d6316534568ccfdd69d42ffd4eef6bd56e9bba5662c1dcbbd59df6b covers all 34,387 nonpadding physical drawings. 22,039 drawings have at least one K1/K2 overlap. Of 1,080,046 theoretical K1 products, 609,145 share a composition with an additional route, as do 7,469,223 of 9,514,457 K2 products. This includes each physical drawing once. The selected historical grade repeats some drawings across scan owners. There are 133 multiplicity values from 1 to 210. Exact signed-component enumeration matched 90,015 opportunities on 172 drawings including the twelve longest. Authentication .030s, build 1.183s including cold compilation, total 2.20 CPU-s, .236 GiB RSS, .09 GiB anonymous. Host memory below forecast from authenticating only the signed physical columns. The digest verifies all bytes consumed against the two signed input receipts and the two identities against each other. No peaks, hits or menu rows needed at issue time.

FIT and receiver via cpujob 4 CPUs 5G, sequential. FIT projection .005 CPU-h for 824M inventory updates at ~55M/s aggregate per CPU plus SHA-256 of >6 GB (at least ~3s at 2 GB/s on a single CPU), 5.6 GiB RSS of primarily reclaimable mapped pages vs .5 GiB anon and ~.2 GiB runtime plus streamed physical columns. Receiver .0025 CPU-h, ~2.2 GiB RSS and .32 GiB anonymous. Caps allow 50s and 31s respectively for disk variability. Predict byte codebooks sufficient for all three. Apply the same independent signed-coordinate verification on each role before publishing.
