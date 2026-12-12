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
