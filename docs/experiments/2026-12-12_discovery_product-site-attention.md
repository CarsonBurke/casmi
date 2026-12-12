---
date: 2026-12-12
line: discovery
arm: product-site-attention
status: completed
result: "40937/38 original products 845/1,438. Routed vs flux RR +.00125 [−.01128,.01378] / +.00008 [−.00795,.00810]. Removing product enrichment costs .05113 [.01913,.08312] prospective isomer nats."
topics: inverse, architecture, forward-model, dev-panels
code: src/casmi/inverse/product_site_attention.py, scripts/discovery/product_site_*.py
scratch: data/tmp/discovery_product_site_attention_20261212/
---

## 2026-12-12 · Whole-fragment chemistry

Searches for charge localization, fragment pooling, retained product, additive flux and product moments found [40659 charge](2026-12-12_discovery_charge-localization.md), [40819 charge flux](2026-12-12_discovery_charge-flux.md), [40736 concerted response](2026-12-12_discovery_concerted-fragmentation.md) and [acid-retaining ions](2026-11-28_ideate-chem_acid-retaining-ions.md). [40847/46](2026-12-12_discovery_charge-flux.md) removal of product retention cost .02464/.02174 isomer nats, the latter simultaneous 95% [.00141,.04207], yet full model vs scalar restricted to exact K1/K2 rivals +.00620/+.00845. The natural test is whether each event needs access to more specific atom populations than four mobile-charge preferences.

[Idea](../ideas/product-site-attention.md). Use the same directed six updates and four-pass FIT charge procedure. Change the number of learned atom distributions to 16. Marginal uses the original acquisition and hydrogen state query to interpolate each population with uniform occupancy, wide analogue of 40819. Routed adds a learned query from the retained endpoint for K1 and the sum of both inward endpoints for K2, including cyclic events. Calculate retained and lost enrichment for all heads. Keep local occupation at every endpoint. In the routed fit remove the additional routing query alone, all product terms alone and all occupancy terms. Preserve score hashes of both 40819 flux and 40469 scalar across all raw menus. CPU FP64 test of decomposed heads, CUDA gradients against independent four-head blocks. A width comparison includes changes in local activation and initialization, the targeted routing comparison uses identical initial learned maps.

70,902 FIT menus of which 65,960 reached. No supplemental deployment training. Grade after raw issue on exposed historical .85 C1C2/.15 masked and prospective all 1,438, RR@25 with missing zero. Primary products routed vs 40819 flux. Secondary routed vs marginal, query removal, product removal, uniform, scalar and marginal vs flux. Repeat on full, compare products and full on both refits plus flux. Same-support vs different-support conditional isomer NLL, retained NLL by formula and structure, descriptive N-free O≥4, formula-unavailable, NP and tims. 8,192 family resamples, simultaneous intervals over RR pairs then per loss family. Expect historical/prospective .556/.765 routed vs .552/.762 flux and .554/.764 marginal. Predict query removal costs ≥.002 in one population, alignment improves exact-support NLL by .005 or more prospective. Ill-conditioned rare sites and redundant paths could offset genuine gains on less informative peaks.

Estimated CPU fixtures and plan .004 CPU-h, 1.2 GiB RSS vs .0015 CPU-h/.55 GiB imports and fixtures, 3G cap. CUDA gradient parity 10–24 GPU-s including JIT vs <.01 warm and 40746 7.76s, host 2 GiB vs .53 anon, device 2 GiB vs .2. B128 real 2×96 warm profile estimated 21–32 GPU-s, .012 CPU-h, 3.1 GiB RSS and 2.2 anon vs 40773 19.91s, 3.00/2.02. Device 26–28 GiB vs 24.08 before additional activations. 4G host, 29G device 56s guard. Expected 14–16ms steps vs four-head 11.37ms, lower bound 9.5ms plus hundreds of MB additional reads and writes. Plan for one integration per drawing with four warps, no atomic writes to the occupancy table, vectorized event resolution. Fit and issue costs after profiling. No reserve or Kaggle.

### 2026-12-12 · Fixture and price contract

40891 passed independent FP64 vs 16-head CUDA primal and gradient on cyclic, 128-atom and repeated drawings. The reader fixture caught a name collision between a new projection and an inherited method. Renamed the projection before profiling. 40896 plan 3cb8de2f source 2bdb0d9a supersedes 40892. 40897 passed scalar identity at initialization, equality of fixed routing to marginal after transferring all common weights, uniform reset, padding and nonzero gradients. Use the verified 40832 signed prices including original raw and post-calibration hashes in place, avoiding any GPU control recomputation. The raw issuer exposes only new physical increments. Price checks and grading fixtures 2 CPUs 3 GiB 34s .003 CPU-h vs .001 imports, 1.1 GiB RSS vs .55 minimum.

### 2026-12-12 · 40900 full path profile

Marginal and routed 17,530/17,786 parameters. 21.23 GPU-s including 14.78s upload. 31.45 scope CPU-s, 2.85 GiB RSS, 2.01 anonymous, 25.35 GiB device reserved and 22.33 live. Warm .79451 and .82952 seconds/48 steps, 16.55/17.28ms. The measured incremental .50 GiB live vs 40819 limits the benefit of manual intermediate buffer reuse. A full fit costs 74.98s updates + 14.78s warm staging at measured speed, lower bound 46.11s of four-dimensional work plus twelve head marginals per event and site. Another 21s full profile would have to save over 4.7ms per step on the sole fit to amortize. Keep this measured path for the comparison. Two arms share a lease, 4 CPUs 4 GiB host, 27 GiB device, 127s cap vs 90s plus ≈8s outer worker, .034 CPU-h vs .0215 on 40819, peak 3.9 RSS and 2.6 anonymous vs 3.93/2.53.

40912 passed both post-issue grading fixtures. Raw projection 2 CPUs 4 GiB host 4 GiB device 45s, .006 CPU-h, expected 18–26 GPU-s, 3.4 RSS 2.3 anonymous vs 40825 at 14.82 CPU-s, 3.31/2.25, 2.75 device. CPU pricing 2 CPUs 3G 34s .003 CPU-h, 1.5 GiB RSS and .9 anonymous vs 40832 5.94s 1.08/.62. Grade 2 CPUs 5 GiB 48s per role .006 CPU-h, 3.1 RSS 1.5 anonymous vs 40846/47 .0045 CPU-h 2.88/1.31. Reuse the verified control energies without repeating either prior GPU pass.

### 2026-12-12 · Site sensitivity increases without a clear ranking gain

[40919 fit](../../data/tmp/discovery_product_site_attention_20261212/fit/fit.json) 8c23c1f7. Both refits took 2,216 updates across 70,902 FIT menus with 65,960 reached per pass. Last online retained NLL .63455/.63232 and first .77048/.77151 marginal/routed. 89.69s worker including 13.63s staging, scope 105.69 CPU-s, 3.96 GiB RSS, 2.47 anonymous, 25.35 reserved/22.33 allocated device. [40932 raw](../../data/tmp/discovery_observed_event_20261212/product_site_issue/issue/receipt.json) 048c30ee, 20.15 CPU-s, 3.22 RSS, 2.18 anonymous, 3.63 device. [40935 prices](../../data/tmp/discovery_observed_event_20261212/product_site_issue/prices.json) a3aaae55, 5.81 CPU-s, 1.18 RSS, .72 anonymous. Previous signed 40832 values exactly reproduced using existing pre-calibration terms.

[40937 history](../../data/tmp/discovery_observed_event_20261212/product_site_issue/history_grade.json) 0d317b7e 16.08 CPU-s, 2.94 GiB RSS, 1.28 anonymous. [40938 prospective](../../data/tmp/discovery_observed_event_20261212/product_site_issue/prospective_grade.json) a3f0ba53 15.03 CPU-s, 2.86 RSS, 1.34 anonymous. [Code](../../scripts/discovery/product_site_grade.py) verifies previous 40847/46 credits, targets, family and both conditional comparisons down to the number of pairs and individual control metrics. 8,192 paired family samples with simultaneous coverage for all 17 RR effects, separate families for the conditional metrics.

|Products|Historical RR|Prospective RR|History N-free O≥4|Prospective N-free O≥4|History tims|Prospective tims|
|---|---:|---:|---:|---:|---:|---:|
|Scalar|.545285|.757743|.40855|.51876|.41237|.83966|
|40819 flux|.551519|.761657|.42249|.51787|.41076|.83813|
|Marginal|.553615|.761605|.43315|.49998|.40891|.83924|
|Routed|.552772|.761732|.42785|.51976|.41230|.83869|
|Routed without endpoint query|.552047|.757971|.42284|.49925|.41174|.83840|
|Routed without product enrichment|.545543|.755889|.42760|.50450|.40677|.83066|

Routed vs flux +.00125 [−.01128,.01378] and +.00008 [−.00795,.00810]. Vs marginal −.00084 [−.01104,.00935] / +.00013 [−.00578,.00603]. The erased endpoint query costs .00072/.00376 versus the existing weights, within both simultaneous bands. RR predictions for routed were optimistic. N-free O≥4 (251/90) and tims (496/738) are descriptive means. Exposed Enveda-180 .84336 routed vs .84434 scalar and Enveda NP 38 .75261 vs .75352. Full policy .55267/.75802 routed vs .55197/.75789 flux.

For 519/1,233 retained answers removing product enrichment increases isomer NLL .03428 [−.01420,.08276] and .05113 [.01913,.08312]. Removing just endpoint querying costs .01135/.00822, each simultaneous interval spanning zero. For 226/420 exposed answers with same-support rivals, routed NLL .67187/.37223 vs flux .67469/.38034 and scalar .66849/.37189. Predicted prospective NLL improvement vs flux .005 was exceeded in the point estimate, −.00812 [−.03406,.01782]. Removing product enrichment there gives .67589/.37229. Against different supports on 510/1,223 owners, routed 1.14501/.47800 vs scalar 1.17608/.50932 and erased 1.17854/.52942. Conditional populations overlap.

These refits use whole-fragment information. Erasure is a sensitivity test and the advantage over independent narrower or less localized fits remains uncertain. Exact-coverage peer NLL on prospective products hardly responds to removing enrichment. A promising new distinction would need to predict outcomes beyond the available boundary support, including pathways outside the current cut inventory. No deployment change, no public estimate.
