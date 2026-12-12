---
date: 2026-12-12
line: discovery
arm: selection-chemistry
status: completed
result: "39565 public graph prior .49273→.49945 historical (+.00672 [−.00211,.01555]), .72018→.71455 prospective (−.00563 [−.01267,.00141]). Close same-formula DB rival accuracy .512 and .493 despite .847 held public cross-pair accuracy."
topics: architecture, catalogue-prior, np-chemistry, generation, dev-panels
code: src/casmi/inverse/selection_chemistry.py, scripts/discovery/selection_chemistry_*.py
scratch: data/tmp/discovery_selection_chemistry_20261212/
---

## 2026-12-12 · Chemistry-only likelihood of public populations

Records search for chemistry selection, origin density, nominal, population selection, motif likelihood and atom environment found [39398](2026-12-12_discovery_selection-prior.md), [39360](2026-12-12_discovery_selection-sample.md), [splice density](../ideas/splice-density.md), [same instrument gap](2026-11-29_ideate-chem_frozen-issued-cell-panel.md) and no direct matched motif test. Public popularity is a strong within-formula signal. Composition counts have lifted historical coverage across formulas but cannot order graph edits. Are there signs of likely acquisition in the structure alone?

[Source population selection](../ideas/source-population-selection.md). At a common nominal neutral mass, draw a structure from COCONUT or LOTUS and another from the eligible public complement. Estimate their log density ratio twice in one classifier, once from composition and then with the 1–3 bond distances between local chemical environments supplied. The graph correction measures evidence about how a formula was assembled. Keep the original full stoichiometry even on 48-site contracted graphs. Site ordering and padding, registry membership, literature, training spectrum, query, channel, beam and slot are unavailable to this classifier. Apply it to every offered graph including unindexed products.

Only 6,542 complete pairs survived [39436](../../data/tmp/discovery_prospective_selection_guard_20261212/receipt.json). No row in any rejected pair is usable. All historical public withdrawals hidden globally. Opaque direct denial against all open acquisition and historical identities, skeletons, nonempty Murcko scaffolds and Morgan ≥.65. Incomplete external canonical coverage was denied. No transitive or protected-population guarantee. Parent-authorized independent public chemical contrast only. No downstream training, protected comparison, model release or deployment. The signed guard and sample never authorize reuse. Reserve 1/8 of nominal masses by multiplicative hashing for a single discrimination read, including exact-formula cross-pairs. Use the remaining complete pairs only. Holdout measures chemical transfer across masses and does not estimate isolation across motifs.

Both formula and full logits learn balanced binary cross entropy. In an equal-mass mixture of the two sources relative to the public census add log[(1+exp(z))/2] − log[1−p+p exp(z)], with p the eligible census NP fraction. This assumes a common reference fraction across nominal masses and expresses ignorance about which candidate was actually measured. The two samples are conditional on the external mask, which can bias scaffold prevalence. Full applied to every structure is primary. Also score formula-only, full confined to isomer ordering by conserving the current total probability under each composition, the latter with the independent 39398 aggregate occurrence law, and full with the existing catalogued individual public contribution removed. This last arm tests standalone replacement on the issued support, preserving the writer's TRAIN prior. Do not reactivate absent keys. A withdrawn historical row that persists on the prospective control receives no chemistry or public intervention.

Expect held-out pair accuracy >.8 from formula and >.9 from graph, held-out BCE lower by >.04. The graph correction should distinguish exact-formula public pairs above .6. Predict primary writer +.006 historical, −.001 prospective, with heavy historical >+.01, C2 NP >+.008, Enveda-180 within .004 and novel within .004. Standalone replacement expected to trail by >.015. Direct formula-matched close rivals should show smaller improvements, conditional NLL over all reached decreasing .01–.03. Report same-formula and close structural separation, amount of mass assigned to writing vs realized unindexed wins conditional on reached truth, both menus (catalogue alone and writer), paired family intervals against every predeclared contrast on the signed 845 and 1,438, no leaderboard interpretation. Historical mixture remains .85/.15. Scores and decisions sealed before reading outcomes.

Costs. Input + profile + fixtures .011 CPU-h (floor .003, signed reader import, one pass over occupied public graph tiles and cached catalogue/writer sites, deterministic motif counts). 2 CPUs 4 GiB cap, expected 1.8 GiB anonymous and 3 GiB mapped, .8 and 1.5 GiB minimum. One mlq GPU profile+diagnostic 3 GiB device and 3 GiB host 1 CPU, expected 9 GPU-s (.002 CPU-h), floor ~.1 GPU-s for 0.25 TFLOP dense inference and 0.7 TFLOP learning plus ~1 GiB transferred, .9 GiB GPU and 1 GiB host expected, .3 and .6 GiB minimum including import. Four CPU fixtures and outcome processing .007 CPU-h, minimum .002 to verify and resample, 2 CPU 4 GiB cap, 1.4 GiB anonymous and 2.2 GiB mapped vs minimum .6 and 1.2 GiB. Retain compact motif representation and released scalar diagnostics only. No learned parameters exported.

### 2026-12-12 · Frozen public features

39513–14 five passing fixtures. The first exact equality assertion for independent GEMM rows differed in roundoff and now uses torch.testing.assert_close. [39516](../../data/tmp/discovery_selection_chemistry_20261212/inputs/receipt.json) input c5184844, 574,295 distinct graph positions, costs 13.34 CPU-s (7.66 fetch including compressed catalogue, 1.10 count catalogue motifs), 2.17 GiB RSS and 1.29 anonymous. 215,243 eligible historical offers including 107,147 written, 355,806 prospective including 175,247 written and excluding 21 masked addresses from changes. Across the two menus, 79 and 111 public sample addresses independently coincide with catalogue offers among 69 and 96 owners. These are competitors, never the protected acquisition identities. Report a secondary analysis removing these owners entirely.

Exactly 5,693 complete eligible public pairs fit, 849 held at disjoint nominal masses. One 128-unit SiLU map for formula and one 128-unit residual map with full chemistry, no graph gradient into the autonomous formula head. Inputs are log elemental counts, normalized counts and presence, log counts of 15 environment classes, unordered class pairs at 1–3 shortest bond steps, charge and ring topology. 28 complete passes in shuffled 1,024-pair batches with a final wrap. Fused AdamW .003 learning rate .01 decay. BFloat16 tensor operations on GPU, stable loss and optimizer accumulation. No outcome-dependent stopping or checkpoint selection.

### 2026-12-12 · Chemical discrimination

[39534](../../data/tmp/discovery_selection_chemistry_20261212/diagnostic/receipt.json) public-only contrast e9e51b40, held 849 matched pairs. Pairwise accuracy .8092 formula and .9199 full, balanced BCE .53341 and .37025. On all 321 held positive-negative cross-pairs with identical formulas the accuracy is .5000 and .8474. The latter 321 pairs share structures. The sign test at zero on individual graph logits gives .8834 sensitivity and .7668 specificity. These measure source membership on masked catalogue samples.

156 steps at 1,024 matched pairs per step. 153 CUDA graph replays took 21.9 ms. Host preparation .69s, training and graph capture 1.27s, projection over 574,295 graph positions including host copies .49s, allocated 250 MB, reserved 432 MB. The large gap between the replay and projection indicates the cost of staging the feature array. Peak RSS 1.85 GiB and .90 anonymous, 2.95 CPU-s. Only logits remain, no deployable weights.

[39548](../../data/tmp/discovery_selection_chemistry_20261212/issue.json) 8adb8a5c locked both widths per role independently with no change to a single admissibility decision and identical formula-only logits within all compositions. 7.53 CPU-s, 1.53 GiB RSS and .76 anonymous. 39562 six fixtures pass, including masked duplicate writer aliases. For matched-rival analysis a close pair shares at least .70 of combined motif count mass (sum of minima / sum of maxima), with formula already identical. Similarity uses the diagnostic's own descriptor space. This is not a claim about an external similarity metric.

### 2026-12-12 · Public selection and measured acquisition select different isomers

[39565](../../data/tmp/discovery_selection_chemistry_20261212/grade.json) signed 06bbd2ae used 10.43 CPU-s, 1.60 GiB RSS and .76 GiB anonymous. Primary writer combined gain +.00672 historical, −.00563 prospective, with simultaneous 95% [−.00211,.01555] and [−.01267,.00141]. Removing all owners with any incidental sampled catalogue address gives +.00576 and −.00459. Repeated development only.

| Prior | Historical catalogue | With written | Prospective catalogue | With written |
|---|---:|---:|---:|---:|
| Existing | .48120 | .49273 | .71807 | .72018 |
| Full | .48795 | .49945 | .71426 | .71455 |
| Formula alone | .48571 | .49803 | .71749 | .71962 |
| Within formula only | .48278 | .49407 | .71678 | .71705 |
| Within and 39398 extra abundance tilt | .49159 | .50351 | .70971 | .70962 |
| Replace catalogued individual metadata | .34317 | .34286 | .59276 | .57681 |

| Full writer | n | Δ RR | Firsts gained/lost | Reached composition NLL | Reached isomer NLL |
|---|---:|---:|---:|---:|---:|
| Historical unweighted | 845 | +.00533 | 8/5 | .578→.512 | 2.450→2.434 |
| C2 NP | 381 | +.01215 | 6/3 | .915→.804 | 2.311→2.269 |
| C2 other | 178 | −.00058 | 1/1 | .102→.092 | .787→.816 |
| np250 | 99 | +.00847 | 3/3 | .612→.500 | 2.000→1.955 |
| Heavy 550 | 79 | +.02184 | 1/0 | 1.682→1.355 | 1.826→1.885 |
| tims | 496 | +.00033 | 4/4 | .216→.186 | 2.491→2.496 |
| Other | 349 | +.01243 | 4/1 | 1.027→.916 | 2.400→2.356 |
| Visible | 599 | +.00841 | 8/5 | .670→.593 | 1.836→1.812 |
| Masked | 238 | −.00226 | 0/0 | .072→.064 | 5.842→5.867 |
| Prospective | 1,438 | −.00563 | 17/30 | .145→.150 | .894→.943 |
| tims | 738 | −.00492 | 8/12 | .047→.039 | .784→.836 |
| NP examples | 38 | −.04342 | 3/5 | .716→.585 | 1.703→2.205 |
| Enveda-180 | 700 | −.00283 | 5/7 | .009→.008 | .733→.760 |
| MassBank | 300 | +.00316 | 6/4 | .224→.259 | 1.266→1.315 |
| GNPS | 400 | −.01351 | 3/14 | .306→.317 | .864→.908 |
| Visible | 1,349 | −.00565 | 17/29 | .143→.148 | .843→.891 |
| Unindexed | 89 | −.00526 | 0/1 | .313→.260 | 4.623→4.718 |

The public-domain contrast transfers to some composition decisions. Conditional on the same formula, the top K2 competitors are hard even in the domain where public NP recognition was strong. Pairwise accuracy below averages competitors per owner, then owners equally. Close means ≥.70 shared local count mass. Selections count ties as half. Generated correctness refers to the physical alias actually priced after deduplication.

| Same formula | Owners | Pairs | Selection alone | Public alone | Existing→full |
|---|---:|---:|---:|---:|---:|
| Historical catalogue | 511 | 45,849 | .598 | .808 | .951→.953 |
| Close catalogue | 434 | 10,060 | .512 | .814 | .905→.907 |
| Written truth, close rival | 94 | 7,164 | .493 | — | .851→.848 |
| Incumbent best rival ±2 nats | 200 | 200 | .543 | — | .570→.595 |
| Prospective catalogue | 1,211 | 126,945 | .520 | .722 | .983→.984 |
| Close catalogue | 1,014 | 14,094 | .493 | .770 | .959→.958 |
| Written truth, close rival | 16 | 555 | .611 | — | .873→.875 |
| Incumbent best rival ±2 nats | 392 | 392 | .506 | — | .615→.615 |

**Calibration of the written source.** Restrict to menus with a true key actually offered. Historical binary event of a written truth 94/613 vs 29.08 predicted under the current softmax. Of 464 below 1% estimated, 38 occurred vs .90 expected. Full chemistry predicts 27.90, event NLL .55936→.55901. Prospective 17/1,250 vs 29.50 predicted. Among 963 below 1%, four occurred vs 2.23 predicted. Full chemistry predicts 30.69, NLL .05840→.05934. Masking and complete-roster frequency differ, and a constant reweighting cannot fit both readings. Removing metadata shifts predicted counts to 84 and 135, with substantial rank damage. Do not deploy or transfer weights. The objective needs a contrast between plausible observed competitors that can identify a *particular* selected isomer.
