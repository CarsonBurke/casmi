---
date: 2026-12-12
line: discovery
arm: fit-routes
status: running
result: unknown
topics: architecture, inverse, formula-adduct, eval-protocol
code: scripts/discovery/fit_routes*.py
scratch: data/tmp/discovery_fit_routes_20261212/
---

## 2026-12-12 · Measured hypotheses as training decisions

Search for observed-path-mass, composition-evidence, rel-issue found [39283/84](2026-12-12_discovery_observed-path-mass.md), [39003/04](2026-12-12_discovery_composition-evidence.md), [38539](2026-12-12_discovery_rel-issue.md), and [raw deployment](2026-12-12_discovery_observed-path-serve.md). A within-composition listwise loss is invariant under an additive offset shared by the composition. This leaves a degree of freedom exactly where the heavy-molecule decision shows avoidable losses. Estimate the cost and information available from exposing actual competing formulas under the served product policy. No training or development labels.

The FIT-only issuer verifies all 424,020 scan-owner pairs then reads measured precursors and carriers, excluding the supplied composition, model target and coverage flags. Apply the deployment retrieval function directly. The selected owners were already filtered by 20 ppm before splitting. This cannot restore missing acquisition types. Partition outputs by original FIT ordinal. First use the lowest 2,048 deterministic multiplicative ordinal hashes, independent of labels and spectra. Predict 1.4M distinct owner-formula edges and 218M owner-drawing exposures (+/-40%), at least 90% have alternate proposals. Enumerate disjoint roots in bounded batches. Report search counts, weighted exposures, alias removals, distinct projections and group-size tails before deciding how to scale.

Profile via cpujob 2 CPUs 4G cap 53s. Estimate .004–.009 CPU-h, 1.9 GiB RSS 1.1 anonymous, vs import 2s .5 GiB plus one authenticated metadata scan and approximately 8s evidence marginalization, no model. Fixtures 1 CPU 2G 25s .002 CPU-h .8G RSS vs .45G import baseline. Larger jobs follow measured workload. No use of held outcomes or public placeholder.

## 2026-12-12 · Profile and disjoint extension

[39383](../../data/tmp/discovery_fit_routes_20261212/4ac4cf7837abb3315c55b96775f9b5ba0dbedb53ae631424a718f505512a5d1e/receipt.json) 2,048 FIT observed owners, 12,277 scans, 1,233,537 owner formulas, 291,770,165 owner drawings (37,032,908 declared). All 2,048 had alternate roots. 55,230,353 distinct physical support, unadjusted for four alias removals. Owner p10/p50/p90 62,971/141,018/217,552. 6.29 CPU-s including 2.72s approved complete stream, 1.04s route computation. 3.85 GiB RSS high due to mapped approved scans, .57 GiB peak anonymous. The 10.1B comparison extrapolation is much larger than the supplied-composition 361M.

Extend by the remaining 68,854 owners. Reuse every profile branch verbatim, recomputing no measured alternatives. Expected 42.7M owner-formula edges in ~1.35 GB. Bounded direct output, 3 CPUs 6G CPUjob 89s, 52–104 CPU-s (.029 CPU-h) vs ~35s raw evidence plus 5s imports, 4.5 GiB peak RSS .97 anonymous vs 39383 3.85 and .57. Verify cohort and raw issuer SHA, locked extension builder separate from the original producer. CPU loader/audit one job 2 CPUs 7G cap 44s, 11–24 CPU-s .0067 CPU-h, 4.8 RSS and 2.8 anon vs 1.33 GB mapped plus 1.1 GB for derived integer columns and order.

## 2026-12-12 · Full physical support and sufficient statistics

[39409](../../data/tmp/discovery_fit_routes_20261212/7f3b560e89ac0dec0ffefb43ff08f0e86debe9fc16c50c157d6686a084e1092c/receipt.json) full measured FIT role confirmed 70,902 complete owners and 424,020 scans, 42,592,158 branches and 10,112,993,738 owner-drawing prices. Declared alone 1,270,362,019. Zero owners unrepresented. 39.72 CPU-s, 3.92 GiB RSS .63 anonymous. [39430 sparse planner](../../data/tmp/discovery_fit_routes_20261212/tiles/receipt.json) f3fd0097e0fcea308fd86d507f38124144c9897e7bb1889db2d2d7b024c82dcf reused every prior proposal exactly. 43,820,319 branch spans over 10,911 packed fingerprint tiles and 1,869,345 owner-tile intersections, 15.314B rectangular comparisons, or 1.51 times physical. 1,244 extra alias exposures to suppress. 14.38 CPU-s 3.90 GiB RSS 2.34 anonymous. 

A search for stored rooted codes found the [on-the-fly implementation](2026-12-12_discovery_observed-early.md). No physical-order persistent codes found. Materialize the exact public features and sparse rooted integer codes one time, before applying any fold-specific prices. The physical mapping remains the original native graph axis, equivalent across all deployment and FIT roles. Profile 3 windows of 32 fingerprint tiles with 10th, median and 90th percentile owner counts starting at tiles 160, 1728, 4352. Expect 0.12 GiB raw. Reuse profile tiles byte for byte in the full role. CPUjob 3 CPUs 3G 32s, 6–14 CPU-s .004 CPU-h .9 GiB RSS .6 anonymous vs 3s imports .5G and ~3 CPU-s at 38902 throughput. Profile the streamed native scoring with sparse graph/public injection and compare CPU formulas on exact slots under these windows before scaling. No exposed labels in this path.

## 2026-12-12 · Shared sparse graph cache and measured sweep profile

[39459](../../data/tmp/discovery_fit_routes_20261212/codes/aead938c7d5801376c3a84e0addca78e1673ea5be57de831d7c610e755d895ee/receipt.json) 983,040 physical rows, 52,507,930 codes, 112,880,180 bytes, 8.20 CPU-s including cold JIT and 1.26 GiB RSS .77 anonymous. Complete the shared 90,821,723-row graph support excluding those tiles via 7 CPU workers, 4G, 126s. Forecast 10–13 GB raw .09–.16 CPU-h and 1.8GiB RSS 1.15 anonymous. Minimum approximately 250 CPU-s using 38902 and .7 GiB for imports and compressed records. No repeated root encoding.

GPU profile using actual graph codes and two family-excluded 38515 replicas. 3 CPUs 4G host 6 GiB device, 43s priority 2. Include all measured owners in these 96 tiles only when their cells have product calibration response available, otherwise evaluate timing solely at preproduct composition log probability and keep these ungraded. The 2,048-owner subset has exact increments via 39421. Compare the projected price with direct torch and CPU sparse sums, stable top-k order and extent. Expected 8–19 GPU-s 12–28 CPU-s .0078 CPU-h and 2.6 GiB RSS 1.65 anonymous 4.2 GiB reserved vs ~5s .95 GiB baseline for model and bins in 38537. Projections ~1.57M drawings and ~151M dense query comparisons, near 1.5s native arithmetic.

The host worker limit is four. The seven-worker command was rejected before admission. Use four workers with 4G and 198s, same work and size with .8–1.0 GiB anonymous.
