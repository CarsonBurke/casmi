---
date: 2026-12-12
line: discovery
arm: portfolio-response
status: running
result: unknown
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
