---
date: 2026-12-12
line: discovery
arm: charge-flux
status: completed
topics: inverse, forward-model, formula-adduct, architecture
result: "40847/46 products 845/1,438 flux minus scalar RR +.00623 [−.00959,.02206] / +.00391 [−.00544,.01327]. Erasing product occupation increases prospective retained isomer NLL .02174 [.00141,.04207]."
---

## 2026-12-12: Does a concentrated precursor site distribution resolve shared products?

Records find 'charge localization', 'charge transfer', 'localized charge'. [40628/59](2026-12-12_discovery_charge-localization.md) exact integrated charge and [40710/13/14](2026-12-12_discovery_charge-resolution.md) derivative bound. [40469 scalar](2026-12-12_discovery_conditional-innovation.md) and [40505/15/16](2026-12-12_discovery_observed-conditional-innovation.md) are the fixed reference. [38852](2026-12-12_discovery_cleavage-reader.md) rescues mostly differ in support. [40522](2026-12-12_discovery_trajectory-site-memory.md) found attenuation over graph depth. [Principle](../ideas/charge-localization.md).

Learn four distributions over native atomic sites. Average each site's outgoing logits from the six-hop directed bond state, standardize across the molecule, sharpen then soft-limit and normalize each head. The distribution is shared by all explanations in a physical hypothesis. Every K1 and ring boundary receives local log enrichment of its endpoints under half-uniform shrinkage. This conditions rates, integrals and observation marks. The whole-product arm also receives, for each K1 and K2 event, the log ratio of retained and lost occupation to their fractions by heavy atom count. Use a mixture between uniform transport and binding to the learned sites, conditioned on transfer, polarity, collision and carrier without an explicit abundance channel. Product retention uses centered directed flux across all outward cut bonds. K2 receives the two-boundary sum, never tree-dependent individual ring flux. These are latent site preferences. No microscopic site labels exist here.

Two independent 39845 FIT refits on signed 70,902 owners under the exact 40469 scalar optimizer, calibration and objectives. Endpoints learns the shared charge population and endpoint response. Flux adds the retained and lost signals at product observation. Fixed-weight erasure of the additional product field alone, full site erasure, and cyclic displacement by a half traversal of the same site occupancy vector preserving concentration and total, all within the frozen flux refit. The displacement is a destructive, tree-order-dependent control only. Preserve the 40469 scalar frozen predictions and use bit-exact direct issue checks. Primary products flux versus scalar on exposed raw 1,438 / 845, secondary flux versus endpoints and manipulations, formula NLL and conditional assignment. Keep public leaderboard, deployment training and blind controls separate.

Rough scale forecast. The median tied clean pair has maximum occupation derivative .015 for a unit 16D readout and .011 RMS in-scan variation. A feature projection with site SD .3 standardized to 2.5 gives effective scale ~8 along a chosen direction, roughly .03 maximal perturbation after dividing by four for a random projection. At retained fraction .4 and transport retention .6 that is .045 nat in the retention feature. Four partly independent routes with downstream readout of order one give ~.09 nat raw contrast before compression, diminishing if the directions cancel or the propagation is saturated. This is an order-of-magnitude estimate, not an NLL or RR conversion. Inventory ties are only 54 / 1,438 and 10 / 845 on the raw exposed candidate comparisons. A 5-point increase in pair accuracy on those alone times .5 RR per top-two flip implies only .00094 / .00030 expected overall RR. Larger gains require learning direction and competition across chemically different products, especially when support also differs.

Forecast products RR .759/.546 endpoints, .762/.551 flux against .757743/.545285 scalar. Relative log likelihood is the sharper test. I expect within-offered formula gain .005–.015 nat against scalar and .002–.008 against endpoint, displacement or erasure costing .005+ nat on at least one role. A full-arm gain without erasure cost would suggest a changed optimization trajectory. A large erasure cost without a fresh-fit gain would imply insufficiently distinct information. Profile and unit parity before the fit decision.

Predicted costs before jobs. CPU and plan .006 CPU-h versus .002 imports and fixtures, 1GiB anonymous vs .5 development interpreter, 3GiB cap. GPU parity fixtures 5–10 GPU-s including compilation and prerequisites versus <.1s pure kernels. 2 GiB device vs .2 test tensors, 2 GiB host vs .7 imports. Real profile 21–30 GPU-s for two 96-step paths, 26 GiB device and 4 GiB host vs 23.5 baseline allocation plus .56GiB geometry and <1GiB incremental features, ~2 GiB anonymous. Irreducible ~12s authenticated staging plus two × .45–.7s per 48 steps twice. Full fits conditional on profile, estimate 65–90 GPU-s versus 12s load + two × 25–33s replay. Raw emission 20–30 GPU-s versus ~16s prior, 7GiB device, 4GiB host. CPU price and paired diagnostics .02–.04 CPU-h versus .01 in signed authentication and previous issued grades, 3GiB RSS vs 1.5 active.

### 2026-12-12 · Recovered preflight and decision

40742 and 40762 passed the CPU fixtures including six after integration. 40743 hit fixture setup failure and 40746 passed exact CUDA value and derivative checks on translated, repeated, cyclic and maximal-depth examples including displaced occupancy. 40767 plan deabeccc, sources 423bc585. 40773 real profile 19.91s, staging 14.48s, warm 48 steps .4541/.5446s, 24.08 GiB device, 2.02 GiB anon, 3.00 RSS, 31.47 scope CPU-s. 65,960 of 70,902 FIT training answers reached. Lead approves proceeding. Expect 46.11 GPU-s updates at that pace plus 14.48s inputs and <14s for scope startup, training and saving overhead, .026 CPU-h. Declare 4 CPUs, 4 GiB host and 26 GiB device as profiled, expected 2.55 GiB anon and 3.85 GiB RSS including worker, 102s guard using variation from 40755. Run two full fits and inspect against the controls above. Add N-free O≥4 and timsTOF as descriptive exposed strata since the charge carriers differ with available basic sites. Predict smaller benefits on N-free compounds, whose occupation may be hard to disambiguate using repeated oxygen motifs. Keep misses zero. No new labels or population.

### 2026-12-12 · Raw decision pins before projection

Reuse the 40505 scalar predictions, 40512 signed prices, 40515/16 grades, original products and full. Use actual fitted calibrations under erasure and displacement. Primary products flux vs scalar. Additional endpoint vs scalar, flux vs endpoint, flux vs each of unbound, uniform and displaced, endpoint vs unbound, and products vs full on endpoint, flux and scalar. 8,192 paired family draws across the complete RR family with misses zero, plus formula and within-formula NLL on retained answers. Use deployed repeat grader's archived formula groups for N-free O≥4 with unavailable counted separately. No training changes after reading. Raw 2 CPUs 4 GiB host, 7 GiB device 47s, estimated 19–27s and .005 CPU-h, 3.4 GiB RSS/2.3 anonymous vs 40772 3.25/2.23 and 2.79 GiB device. Two-CPU pricing 4 GiB 39s .004 CPU-h, 2.6 RSS and 1.5 anonymous vs 40786 2.09/1.27. Two-CPU grades 5 GiB 49s each .006 CPU-h each vs 40802/1 .0045 CPU-h, 3.2 RSS and 1.5 anonymous vs 2.94/1.38.

### 2026-12-12 · Concentration at the marked products

[40819 fit](../../data/tmp/discovery_charge_localization_20261212/learned/fit/fit.json) ab002fb9 2,216 updates each, 65,960 reached of 70,902 over all four passes. Endpoint 15,498 parameters, flux 15,814. Last online retained NLL .65223 and .64234, top-one .76613 and .76819. 60.74s including 13.59s staging, 77.24 scope CPU-s, peak 3.93 GiB RSS, 2.53 anonymous, 24.08 device. [40825 raw](../../data/tmp/discovery_observed_event_20261212/charge_flux_issue/issue/receipt.json) 16ff068d 14.82 CPU-s, 3.31 GiB RSS, 2.25 anonymous, 2.75 device. [40832 prices](../../data/tmp/discovery_observed_event_20261212/charge_flux_issue/prices.json) e28f10d3 5.94 CPU-s, 1.08 GiB RSS and .62 anonymous. All scalar controls exactly equal before and after full restoration. 40840 passed the additional [calibration fixture](../../tests/test_discovery_charge_flux.py).

[40847 historical](../../data/tmp/discovery_observed_event_20261212/charge_flux_issue/history_grade.json) 016e016a 16.98 CPU-s, 2.87 GiB RSS, 1.19 anonymous. [40846 prospective](../../data/tmp/discovery_observed_event_20261212/charge_flux_issue/prospective_grade.json) 5202979a 15.29 CPU-s, 2.88 GiB RSS, 1.31 anonymous. [Issue](../../scripts/discovery/charge_flux_issue.py), [pricing](../../scripts/discovery/charge_flux_prices.py), [grading](../../scripts/discovery/charge_flux_grade.py). Historical 845 .85 C1C2/.15 masked, prospective 1,438 owner mean, all misses zero. 8,192 family draws per role, 17 simultaneous contrasts for RR, separate family per policy or subset for NLL.

|Products|History RR|Prospective RR|Flux minus arm history 95%|Flux minus arm prospective 95%|
|---|---:|---:|---:|---:|
|Flux|.551519|.761657|||
|40469 scalar|.545285|.757743|−.00959 to .02206|−.00544 to .01327|
|Endpoint|.542681|.755619|−.00221 to .01989|−.00208 to .01416|
|No retention|.545187|.757754|−.00241 to .01508|−.00299 to .01080|
|Uniform|.523551|.747307|.00922 to .04672|.00217 to .02653|
|Displaced|.464312|.667927|.05322 to .12119|.07410 to .11336|

The total RR predictions are near the measurements. Endpoint alone fell on both. Displacement deliberately corrupts chemistry and is not an independent comparison. Removing the retained product terms costs .02464 [−.01306,.06235] and .02174 [.00141,.04207] nats conditional on a retained answer, 519 and 1,233 owners. Vs scalar the within-formula NLL change is −.00889/−.01799. Restricting rivals to the exact K1 and K2 support of the answer, changes are +.00620/+.00845 on 226/420 owners, against differing support −.02159/−.01912 on 510/1,223. Overlap between those strata makes the losses nonadditive. All four latter intervals span zero.

|Descriptive products RR|Owners|Retained|Scalar|Flux|No retention|
|---|---:|---:|---:|---:|---:|
|History N-free O≥4|251|172|.40855|.42249|.42005|
|Prospective N-free O≥4|90|68|.51876|.51787|.51898|
|History tims|496|245|.41237|.41076|.40856|
|Prospective tims|738|688|.83966|.83813|.83373|
|Historical v13 C2 NP|381|318|.57750|.58933|.58018|
|Prospective Enveda-180|700|651|.84434|.84155|.83830|
|Prospective Enveda NP|38|37|.75352|.77501|.74965|

Formula absent from the index on four and 40 queries, all zero. N-free O≥4 retained isomer NLL 2.29191→2.28804 and 1.68893→1.57015. Mixed rank transfer and worse aggregate tims temper interest in deployment. Both estimated benefits from retained occupation at fixed weights and little movement with endpoint-only training motivate testing richer chemical recognition on the entire product. No raw promotion or leaderboard inference.
