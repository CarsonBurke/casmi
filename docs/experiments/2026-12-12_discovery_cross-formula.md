---
date: 2026-12-12
line: discovery
arm: cross-formula
status: completed
result: "39845 complete chemistry .724350/.500675 vs repeat .719207/.487240 raw. Historical cross−restricted +.02151 [+.00416,+.03887], same-formula supplied joint cross−repeat −.000211."
topics: architecture, inverse, training-recipe, dev-panels, formula-adduct
code: src/casmi/inverse/cross_formula.py, scripts/discovery/cross_formula_fit.py
scratch: data/tmp/discovery_cross_formula_20261212/
---

## 2026-12-12 · Train on the molecular decisions that actually cost points

Search for fit-routes, formula conditional, path-marginal, null likelihood, normalizer and acquisition-hazard. [39151](2026-12-12_discovery_path-reader.md) learns an intensity for every measured assignment and its opportunity cost. [39313](2026-12-12_discovery_yield-reader.md) repeat sees the same physical support with information across acquired ions. Both see only the correct formula during training. A common shift of all scores inside a formula is unconstrained despite changing the preference between different formulas. [39551–52](2026-12-12_discovery_path-contamination.md) and [39614](2026-12-12_discovery_path-marginal.md) found large effects of shared activation uncertainty. [39644](2026-12-12_discovery_acquisition-hazard.md) gained within-formula likelihood and lost ten historical firsts to wrong formulas against two rescues. [39651/52](2026-12-12_discovery_trajectory-null.md) showed selection-induced amplification. The closest earlier [v5](2026-12-01_stage1-unified_v5.md) treats first-stage wrong formulas.

[Cross-formula likelihood](../ideas/physical-market.md). Fold-safe [39729](2026-12-12_discovery_fit-routes.md), new Structure [39573](2026-12-12_discovery_fit-structure.md) and exact 360,990,403 projections [39580](2026-12-12_discovery_fit-structure-issue.md), 39613 donor-only site/catalogue and 39719 products score acquisition hypotheses before admission. The signed target reader follows full issue. FIT is still the 70,902 high-resolution selected training owners, selected upstream in part by correct-formula availability. Only inference and physical projection are blind to it. Compare these new fits on identical measured inputs.

* Restricted, catalogue odds, mask every different formula in the denominator at training. Control for new inputs, harder selection and search folds.
* Cross, catalogue odds and ordinary cross-entropy over all live admitted molecules for each retained correct key. No forcing. Primary cross vs the original repeat at raw products. Cross vs restricted isolates the denominator.
* Blind, same unrestricted loss and menus but the transfer offsets without public database odds.
* Outside, same unrestricted energy with an additional normalized hit-versus-miss likelihood on **all** owners. The pre-selection mass fraction, conditional concentration, available count and partition change from measured chemistry govern the chance of a hit. False proposals on a missed owner get an absolute negative gradient. This is a supervision contrast. The fixed grader assesses ordering only.
* Separated, infer chemical identity within each admitted composition at nominal activity, but give the composition the total evidence integrated over uncertain shared activity. Use one fit for both. Gradients of the two conditional likelihoods are exact on this shortlist. At inference issue nominal and integrated likelihood increments, then combine after restoring physical carrier positions to preserve within-formula odds. A fixed follow-up comparison, hierarchy vs cross, tests this absolute calibration. No blending of checkpoints.

Use original four-pass AdamW schedule on the real 70,902 owners with measured proposals and legal adduct reassignment, 128 retained, no inserted answers. Score supplied 18,038 and historical 845 as controls, separately the upstream 1,438 and 845 on both policies, charging all failures. Findings are development-only, no reserve, no labels used to adjust priors on evaluated roles. Primary predicted cross .728 and .506 vs .719207/.487240 on products. Restricted .718/.485. Predicted historical formula NLL .440 vs .700, structural NLL 1.82 vs 1.855. Blind .724/.503, outside .727/.501, hierarchy .731/.514 and .55 on heavy. Predict cross .779 joint supplied, possible −.003 if calibration trades within-formula evidence. Primary risk is that FIT selection favors clean known masses, sparse alternative precursors or the opposite chemistry to historical NP. Estimate uncertainty jointly across paired family contrasts. Distinguish the within-experiment simultaneous interval from generalization under repeated search.

CPU checks and plan .007 CPU-h vs .002 import, 1 GiB anonymous vs .5. Measured upload and virtual routing profile B128×128 × five arms × 96 steps 20–45s GPU, minimum 8s validation plus physical .004s/step and uncertain padded mass. 20–24 GiB device vs 15 geometry, 3 GiB anonymous and 4 GiB mapped vs 1.6/2.5. Full projection forecast 65–100 GPU-s vs minimum 51 incl 11,080 warm steps. 4 CPUs. Use measured CPU, GPU and scheduling bounds at profile. 15–30s per full issuance vs 10s prior, 3 GiB anonymous vs 1.5, 8 GiB device vs 5. Grades .025 CPU-h vs .006 and 3GiB RSS vs 1.2.

### 2026-12-12 · Inputs fixed and real cost

39785 menu 076c1962, 39788 targets e1318749, 39793 and 39816 physical layers d0a1bca5 / 971f9dc6. 39825/26 independently replayed calibration fields, aperture and GPU arithmetic. 90,896 virtual rows, 9,075,427 retained locations, 65,960 positives, 4,942 failures. 31,690 multi-formula questions across the full 70,902. [39792](2026-12-12_discovery_fit-routes.md) shows identical selection with transfer vs catalogue offsets differs by .053057 RR. 428 heavy owners. The formula oracle gain is just .00649 on all FIT, .10754 on heavy. This weakens the expectation of a large mean training signal for cross. Independent predictions above stand. No change of objective on the basis of these measurement differences.

39824 passed 19 tests including exact sum of conditional log losses and both gradient paths, alias, presence, padding and target handling. 39836 plan. 39840 profile B128 over 96 steps per arm .228/.229/.229/.233/.251s per 48 warm steps, 14.98 GiB allocated, 16.27 reserved, 1.76 GiB anonymous vs 2.86 RSS. Estimated 54.0s updates plus 16s verified load and release. Allow 117s including pack contention. Each complete pass checks the number of reached targets, missed assignments contribute only to the outside treatment. Activity integration is applied only after restoring owner-level addresses.

### 2026-12-12 · Complete competitions change which ions matter

39845 fit c3980ac332dbd057a8b6e09cf2a4adae3b60419fb7ad9d55ee28149f5ed3ca25. Five fits cost 65.82s overall on the worker, 2.33GiB anonymous. 39860 supplied issue 1.76GiB anonymous. [39862 raw release](2026-12-12_discovery_observed-cross.md) 74bbc4e5e32483a196d05f5e141e7ceb2807decf4398b4da8446b1c396ed87cd. Exact repeat reproduction. Products on 1,438 and 845, RR@25 charging misses.

| objective | new 1,438 | history 845 |
|---|---:|---:|
| old repeat | .719207 | .487240 |
| restricted | .717743 | .479162 |
| blind | .723440 | .500515 |
| cross | .724350 | .500675 |
| outside | .722929 | .503098 |
| separated nominal | .723927 | .501313 |
| separated integrated | .723825 | .504404 |
| separated hierarchy | .724454 | .503021 |

Primary cross−repeat +.00514 [−.00319,.01348] / +.01344 [−.00612,.03299] unresolved, full policy +.00437/+.01421. Same inputs cross−restricted +.00661 [−.00108,.01430] / +.02151 [.00416,.03887]. Historical reached 519 formula NLL .8281→.2931, change −.535 [−.848,−.222], within structure 1.831→1.725, change −.106 [−.210,−.002]. New 1,233 reached .16249→.06983 and .83281→.82439. On the 79 heavy cases repeat/cross/hierarchy .4898/.5699/.5759, formula loss 1.8323/.6852/.5650. Integrated−nominal separated historical NLL −.17909 [−.35667,−.00151]. Unresolved order differences among full-competition arms. [39873/74](2026-12-12_discovery_cross-formula-grade.md) 18,038 supplied joint .77871 vs .77892. Integrated and separated .77786 vs .77952, paired −.00166 [−.00309,−.00022]. Historical supplied joint cross−restricted +.01983 [.00461,.03505]. 39933 verifies 759/845 heterogeneous, cross−repeat .01071 includes .00702 smaller inter-formula loss and .00369 within-formula. 

Changing the denominator removes an unidentifiable per-composition offset. The much larger effect on formula likelihood than on within-formula decisions is consistent with that mechanism. The same-formula outcome is the central unresolved limitation. The raw measurements share repeated development search, prior archive exposure and selected chemistry. No transfer or leaderboard claim.
