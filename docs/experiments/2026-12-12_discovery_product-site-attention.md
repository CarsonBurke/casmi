---
date: 2026-12-12
line: discovery
arm: product-site-attention
status: running
result: unknown
topics: inverse, architecture, forward-model, dev-panels
code: src/casmi/inverse/product_site_attention.py, scripts/discovery/product_site_*.py
scratch: data/tmp/discovery_product_site_attention_20261212/
---

## 2026-12-12 · Whole-fragment chemistry

Searches for charge localization, fragment pooling, retained product, additive flux and product moments found [40659 charge](2026-12-12_discovery_charge-localization.md), [40819 charge flux](2026-12-12_discovery_charge-flux.md), [40736 concerted response](2026-12-12_discovery_concerted-fragmentation.md) and [acid-retaining ions](2026-11-28_ideate-chem_acid-retaining-ions.md). [40847/46](2026-12-12_discovery_charge-flux.md) removal of product retention cost .02464/.02174 isomer nats, the latter simultaneous 95% [.00141,.04207], yet full model vs scalar restricted to exact K1/K2 rivals +.00620/+.00845. The natural test is whether each event needs access to more specific atom populations than four mobile-charge preferences.

[Idea](../ideas/product-site-attention.md). Use the same directed six updates and four-pass FIT charge procedure. Change the number of learned atom distributions to 16. Marginal uses the original acquisition and hydrogen state query to interpolate each population with uniform occupancy, wide analogue of 40819. Routed adds a learned query from the retained endpoint for K1 and the sum of both inward endpoints for K2, including cyclic events. Calculate retained and lost enrichment for all heads. Keep local occupation at every endpoint. In the routed fit remove the additional routing query alone, all product terms alone and all occupancy terms. Preserve score hashes of both 40819 flux and 40469 scalar across all raw menus. CPU FP64 test of decomposed heads, CUDA gradients against independent four-head blocks. A width comparison includes changes in local activation and initialization, the targeted routing comparison uses identical initial learned maps.

70,902 FIT menus of which 65,960 reached. No supplemental deployment training. Grade after raw issue on exposed historical .85 C1C2/.15 masked and prospective all 1,438, RR@25 with missing zero. Primary products routed vs 40819 flux. Secondary routed vs marginal, query removal, product removal, uniform, scalar and marginal vs flux. Repeat on full, compare products and full on both refits plus flux. Same-support vs different-support conditional isomer NLL, retained NLL by formula and structure, descriptive N-free O≥4, formula-unavailable, NP and tims. 8,192 family resamples, simultaneous intervals over RR pairs then per loss family. Expect historical/prospective .556/.765 routed vs .552/.762 flux and .554/.764 marginal. Predict query removal costs ≥.002 in one population, alignment improves exact-support NLL by .005 or more prospective. Ill-conditioned rare sites and redundant paths could offset genuine gains on less informative peaks.

Estimated CPU fixtures and plan .004 CPU-h, 1.2 GiB RSS vs .0015 CPU-h/.55 GiB imports and fixtures, 3G cap. CUDA gradient parity 10–24 GPU-s including JIT vs <.01 warm and 40746 7.76s, host 2 GiB vs .53 anon, device 2 GiB vs .2. B128 real 2×96 warm profile estimated 21–32 GPU-s, .012 CPU-h, 3.1 GiB RSS and 2.2 anon vs 40773 19.91s, 3.00/2.02. Device 26–28 GiB vs 24.08 before additional activations. 4G host, 29G device 56s guard. Expected 14–16ms steps vs four-head 11.37ms, lower bound 9.5ms plus hundreds of MB additional reads and writes. Plan for one integration per drawing with four warps, no atomic writes to the occupancy table, vectorized event resolution. Fit and issue costs after profiling. No reserve or Kaggle.
