---
date: 2026-12-12
line: discovery
arm: observed-event
status: running
result: unknown
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct
code: scripts/discovery/observed_event*.py, tests/test_discovery_observed_event*.py
scratch: data/tmp/discovery_observed_event_20261212/ion_hazard_issue/
---

## 2026-12-12 · Raw ion opportunity likelihood under three independent selection policies

Records search for ion-hazard, observed-cleavage-products and observed-context identified the [fitted hypothesis](2026-12-12_discovery_ion-hazard.md), [original](2026-12-12_discovery_observed-cleavage.md) and [expanded](2026-12-12_discovery_observed-cleavage-early.md) raw controls and [39066/68](2026-12-12_discovery_observed-context.md). The latter found learned rooted chemistry improved prospective .50699 → .52416 on transfer but lost .61536 → .61152 with joint priors. Among newly admitted truths, adding root context to physical events worsened the NLL as well as RR. Opportunity normalization attempts to correct dependence of the reaction-rate penalty on the number of observable ions. Smooth chemistry discounts unseen neighborhoods without a unique weight for each rooted hash.

Compare count-conditioned, learned reliability, two-hop environment and original exposure with environment to the paired physical controls. Also erase chemistry from the environment reader at inference. Use the unchanged signed ion_hazard_issue.corrections on every virtual slice. Compare original transfer, original joint, early joint and [product-weighted early joint](../../data/tmp/discovery_observed_physical_early_20261212/products/) with fixed common physical increments and matched paired controls at every offset. The 39054 controls are .676445/.449293 on all 1,438 prospective and historical 85/15. Keep all empty and censored outcomes, including the 238 globally masked cases. Reuse exactly the 38997 and 39041 additions plus their numerical controls, without constructing a second full graph projection. Replaying the same menu under both offsets should give the same correction. Measure every rebatching discrepancy on shared controls. Preserve original shared values exactly. Read only development outcomes and only after signing all physical increments.

Primary product-policy environment vs product paired. Predict count .677/.450, reliability .680/.454, environment .685/.459, original .681/.455 and erased .672/.447. Also predict original transfer .520, original joint .621 and early joint .671 prospective for environment. Expect underrepresented novel structures to benefit more often than strongly favored known structures. Compare all arms vs paired at each offset, each nonbaseline primary against other hazard interventions and matched policy shifts early vs joint and products vs early, with simultaneous family intervals over all these contrasts. Signals on source, restricted formula and exposure strata are descriptive. No board estimates or exposure-dependent gating.

CPU fixtures via cpujob 2 CPUs 3 GiB 33s, expected 5–10 CPU-s and 1.4 GiB RSS vs 3s imports and .6 GiB anonymous minimum. Actual path profile and incremental evidence issue in a single GPU job via mlq + gpuscope, priority 2, 2 CPUs, 4 GiB host 5 GiB VRAM 34s cap. Estimate 10–19 GPU-s and 10–19 CPU-s (.0053 CPU-h), vs 39029 9.38 CPU-s, 1.67 GiB anonymous, 2.60 RSS and 1.57 device reserved. Minimum ~4s imports, 1s signed reads, .5s device. Expect 2.1 GiB anonymous, 3.3 GiB RSS and 2 GiB device including the additional product projection. First real evidence pass doubles as its own profile. Grade CPU 2 CPUs each 5 GiB 49s, ~14–24 CPU-s (.0067 CPU-h), 3.4 GiB RSS and 1.5 GiB anonymous vs 39066 ~13.6 CPU-s, ~6s signed opening and verified outcomes.
