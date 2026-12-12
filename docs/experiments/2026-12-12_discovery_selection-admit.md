---
date: 2026-12-12
line: discovery
arm: selection-admit
status: completed
result: "39854. On fixed products K2 plus marginal activity, extra formula density .493067→.501942 historical, +.008875 simultaneous [.000691,.017059], .718557→.719629 prospective +.001071 [−.001377,.003519]. Before gate +15 and +8 answers, zero lost."
topics: catalogue-prior, formula-adduct, shortlist, dev-panels
code: src/casmi/inverse/selection_density.py, scripts/discovery/selection_admit*.py
scratch: data/tmp/discovery_selection_admit_20261212/
---

## 2026-12-12 · Public density before and after product admission

Record search for 39551, 39552, formula activity, composition prior and formula density found [39551/52](2026-12-12_discovery_path-contamination.md), [39614](2026-12-12_discovery_path-marginal.md), [38971 and 39003/04](2026-12-12_discovery_composition-evidence.md) and [formula-local prior](../ideas/formula-local-prior.md). [39643](2026-12-12_discovery_selection-capture.md) secondary log-density shift improved exposed means on two cohorts. Assess whether it recovers the same physical failures as marginalizing acquisition activity and whether placing it before 128-address selection changes answer availability.

[Population selection](../ideas/source-population-selection.md). D(F) = log[1 + (N/P) p(F)/n(F) + (N/T) t(F)/n(F)]. Count every catalogued representative once, P literature, T COCONUT or LOTUS, lower case local to F. Fixed overlap contributions, with equal total mass on the three public populations. The count correction in 39643 removes a duplicate population-size factor, retaining only excess local density as extra evidence. Under a simple sampling law in which one of the three populations generated an analyte, this is the density ratio to a uniform catalogue draw up to a common multiplicative constant. Existing individual metadata may already encode that selection. Preserve original formula supports and use a single shared table with all historical withdrawals suppressed before counting. Unknown formula with zero visible member gets no update. Portable pure NumPy reader, integrity and axis checks. No per-owner or protected information in counts.

Two independent decisions, same 845 historical (.85/.15) and 1,438 prospective with zero credit for misses and unsupported inputs.

1. On 38971 exact monomer products, compare legacy admissible score with post-selection D and with D active before and after the 128-structure gate. Re-issue over every historical/prospective physical position. Reject any control mismatch at any slot, owner, price, formula or native address. Use existing identity and tie semantics including refill. Record new and lost true keys and firsts. No test or reserve decisions.
2. On 39551/52 original products decisions compare independent K2, the signed activity-integrated formula posterior with native isomer order, D alone, and both. Adding D within each formula commutes with the activity projection up to a common owner shift because its multiplier is constant over that formula. Primary is D plus activity over activity on identical support. Measure incremental RR, first fixes and spoils shared and unique, and composition NLL, paired family intervals simultaneous over these and the gate contrasts, 8,192 draws. Independently verify 39643 density-control prices from the new table. Retain all known support including all observed channels. Grading only after a sealed reissue. A subsequent changed-support K2 test needs its own reader work and costing.

Forecast 4–14k new positions, 0–8 extra answers per role. Product-only pre-reader +.008 historical / +.001 prospective relative to products, within .001 of the same offset after gate. Marginal plus D historical +.003 over marginal and +.0005 prospective, with 3–5 of seven historical first rescues overlapping. If ≥6 overlap or prospective loses >.003, separate transport is in doubt. Measure conditional formula log loss in parallel with RR.

Fixtures 1 CPU 2 GiB, 21s, .002 CPU-h, .4 GiB anonymous expected against .2 GiB and ~2s minimum. Count+issue via 2 CPUs 5 GiB, 61s, forecast .010 CPU-h, minimum .004 CPU-h from signed market verification and full physical gate (38971 four contrasts cost 19.51 CPU-s). 1.9 GiB anonymous and 4.2 GiB mapped vs floors 1 and 2.3 GiB. Profile first complete roster and reuse the release. Grade via 2 CPUs 5 GiB, 77s expected .011 CPU-h vs .005 minimum physical owner matching and family bootstrap, 1.9 GiB anonymous and 3.6 GiB mapped vs .9 and 2.2. No GPU.

### 2026-12-12 · Verified density and admission

39693 three fixtures passed including hidden addresses, padding, overlap, exact total and release integrity. [39695](../../data/tmp/discovery_selection_admit_20261212/table/receipt.json) receipt 7ae2e2e0, 4.46 CPU-s, 1.44 GiB RSS/.68 anonymous. Sparse positive prior in 533,432 of 2,925,791 compositions. Fully populated count table 3,562,769 bytes in compressed form. Cold package read, order authentication and projection .208s after imports. See [portable reader](../../src/casmi/inverse/selection_density.py). Mount density.npz with SHA-256 7824c977f38556d6cafa1793ecda17ac91b65f1d612758805b755df13f602f82 and a matching inventory. Call selection_density.load(path, sha, inventory).dense() once. Add selection_density.project(values, routes.group) to the product increment in FP64 once, preserving all other channels.

[39708](../../data/tmp/discovery_selection_admit_20261212/issued/receipt.json) 2638738b reproduced every old products field and verified 39643 corrected density to 1.43e−14. Historical 80,988,167 offer incidences, gate 2.81s after verifying scores, 6,874 new positions over 504 owners, 65 new leaders. Prospective 166,155,157, gate 3.76s, 6,564 new positions over 723 owners, 60 new leaders. No target or grading access. 19.07 CPU-s, 3.85 GiB RSS/1.70 anonymous. Seal the [fresh K2 follow-up](2026-12-12_discovery_selection-physical.md) before opening the standard exposed judge once for both reports.

### 2026-12-12 · Extra formula information after marginal activity

[39854](../../data/tmp/discovery_selection_admit_20261212/physical/grade.json) f39bd9ac verified [39551 and 39552](2026-12-12_discovery_path-contamination.md) on both original product menus. All interventions below use the exact signed earlier K2 outputs or only the pre-K2 score. 845/1,438 exposed owners with all misses charged, history .85 members .15 masked, prospective uniform. Intervals are simultaneous 95% over 14 contrasts per role using 8,192 family draws over 581/1,438 families. Every number is descriptive on reused data. No writer. Masked C3 and naturally absent records have no catalogue answer.

| Comparison | Historical RR | Δ simultaneous | Prospective RR | Δ simultaneous |
|---|---:|---|---:|---|
| Pre-K2 | .360772 | — | .559876 | — |
| Post-gate D vs pre-K2 | .373091 | +.012319 [.003443,.021196] | .564174 | +.004297 [.000270,.008325] |
| D before gate vs pre-K2 | .373155 | +.012383 [.003503,.021262] | .564174 | +.004297 [.000270,.008325] |
| Independent K2 | .481198 | — | .718066 | — |
| D vs K2 | .488624 | +.007426 [−.000949,.015801] | .718856 | +.000790 [−.001608,.003189] |
| Activity vs K2 | .493067 | +.011870 [.001599,.022141] | .718557 | +.000491 [−.001698,.002681] |
| D plus activity vs K2 | .501942 | +.020745 [.007528,.033961] | .719629 | +.001563 [−.001470,.004595] |
| **D plus activity vs activity** | **.501942** | **+.008875 [.000691,.017059]** | **.719629** | **+.001071 [−.001377,.003519]** |

Historical D alone rescues 6 and spoils 2 deterministic firsts. Activity rescues 9, spoils 1. Two rescues overlap. Four additional firsts need both, two individual successes disappear in combination, and all three spoils disappear. Net 15 rescues and zero spoils on the identical 845. Relative to activity, add 7 firsts and lose zero. Prospective D alone 3/2 rescues/spoils, activity 2/1, one shared rescue and one joint-only success. Combined 3/1 versus K2 and 2/1 versus activity. Conditional formula NLL on the same 519 historical answers falls .65547→.44676 activity→.35458 plus D, and .14371→.10503→.09853 on 1,233 prospective. Isomer NLL is unchanged at 1.81605 and .81462.

Before admission D added 15 true slots and lost zero historical (all 15 NP-C2 outside tims), added 8 prospective and lost zero (4 each GNPS and MassBank). Without the K2 model their incremental RR over post-gate D was only .000064 and zero. [Sparse K2 sensitivity](2026-12-12_discovery_selection-stability.md) reports changed-menu performance separately because 39775 failed a bitwise replay check. Joint grade 25.52 CPU-s including imports, 21.49 under scope, 2.93 GiB RSS, 1.34 anonymous, 4.75 with page cache from authenticated identity scans.
