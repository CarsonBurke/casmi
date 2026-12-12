---
date: 2026-12-12
line: discovery
arm: portfolio-response
status: completed
result: "41876 all 19 releases match at ESS 271 of 845, raw leave-lineage RMSE .07099. Six legacy systems Δ−.029 to −.009. Answer oracle +.08363 [.05075,.12562] under .05 TV."
topics: dev-panels, eval-protocol, decision-layer-2q
code: scripts/discovery/portfolio_response.py
scratch: data/tmp/discovery_portfolio_ceiling_20261212/
---

## 2026-12-12: portfolio-response (discovery)

### 2026-12-12 · Can any existing challenger supply a robust large lift?

Searches for response cone, entropy balancing, empirical likelihood, exponential tilt and v15.9 found [domain replay](2026-12-11_board_domain-replay.md), [36953–37017](2026-12-11_discovery_transport-bounds.md) acquisition-only balancing and [transport envelope](2026-12-11_board_transport-envelope.md) aggregate monotonicity. New [attempt](../ideas/panel-transport-envelope.md) after [41855](2026-12-12_discovery_portfolio-ceiling.md). Given all the known public scores, how much does a joint table of **per-owner response vectors** actually identify about subsequent challengers? A pessimistic assumption for interventions is that old gains surviving controls are the only ones that might transfer. A ceiling test grants flawless release choice given the answer, with unchanged outputs, throughout.

Use the 845 aligned exposed targets, 85/15 weights and six fixed SU34–37 late systems from 41855. Use all first 18 historical system columns with complete finite scores on these owners plus the .335 scalar audit, canonical archive conditions only. Never drop by performance. Require v8, v15.9 and both v13 oracle and raw references. Match preceding eras' recorded public moments exactly by reweighting exposed owners with minimum KL divergence to 85/15. Report infeasibility explicitly. No individual response vector published. Two calibration regimes, first use archived oracle v13, second use the raw emulation. Leave each release lineage out before fitting, then record held RMSE and the sign of v15.9 versus v13 when holding out the writer block. As a second control omit only v15.9. No contamination claim against the repeated use of these public releases. All applications are descriptive diagnostics of the recorded proxy, including the v15.9 provenance problem.

Determine exact minimum and maximum gains at total variation distance ≤.05 from each full projection while preserving all included moments, for all SU challengers and a per-answer portfolio oracle. Optimize difference of complete scores. Separately stress adding the v7 head .440 and reach .78944. Report baseline-relative ESS, weight concentration and masked share. If exact moments are infeasible, publish minimum L-infinity error and repeat with only the known complete W1, c2, rel510, v7, v8, v13, v15.9 and scalar. No fallback with targeted release omissions. Prediction full projection feasible but ESS <350, blocked RMSE >.025, missed reversal, no single robustly positive challenger and at least one owner oracle projection <+.121. Recovered directions would justify investigating release-scale challengers. Identification of archive mixtures gives no evidence that actual hidden owners follow the mixture or the registration's implicit equivalence between public and proxy designs.

Implementation uses the exponential-family dual on at most 21 moments over 845 owners and sparse LPs with 1,690 columns. CPU 2 threads 1G, profile exact fixture plus historical projection .0006 CPU-h and .30 GiB RSS .16 anon, then full .003 CPU-h .38 GiB .22 anon, 0 GPU-s. Minimum one read of projected columns, small Hessian factorizations, ~30 sparse LPs with shared structure, estimated .6 CPU-s import plus .025–.10s each. Limits 10s and 23s. No changes to signed inputs, no protected roles, submissions or training.

### 2026-12-12 · Aggregate response stress

[41875 profile](../../data/tmp/discovery_portfolio_ceiling_20261212/response_profile.json) .624 CPU-s .295 GiB RSS/.134 anon. [41876 full](../../data/tmp/discovery_portfolio_ceiling_20261212/response.json) c695b575, 2.266 CPU-s .298 GiB RSS/.135 anon. All included 19 historical score columns complete on 845. Numerical residuals below 1e−7. ESS 271.31 (85/15 baseline 778.32), KL .668, total variation .479, max single weight .01463, masked weight .22307. Raw leave-lineage RMSE .07099, held writer predicts .66672 for v15.9 vs .56069 for v13. Even holding out only v15.9 predicts .64223 vs .495. Held scalar .35890 vs .335. With the oracle mass window, ESS 285.32, RMSE .07194 and held v15.9 .63192. An exact common distribution exists, but its predictive check fails.

Raw v13 anchored. Projected gains of all six legacy systems range −.02871 to −.00929, favorable .05 TV value at most +.03228 holding all 19 moments fixed. Privileged owner selection gain +.08363 [.05075,.12562]. With v7 head and reach also fixed, ESS 230.43, oracle +.09547 [.06194,.13735]. Changing to the oracle mass window gives +.08557 [.05237,.12777] and +.09636 [.06234,.13855] respectively. Ranges are exact LP sensitivities conditional on this owner support and moments, without statistical confidence interpretation. The +.121 target is near the favorable extreme of **perfect selection**. This contradicts treating the high W1 rank-only extrapolation in 41855 as evidence that ordinary system routing could reach it. The results leave room for new proposals or scoring signals independent of the pre-existing systems. Using the .495 response despite the model-provenance differences in 41855 is itself a stress.
