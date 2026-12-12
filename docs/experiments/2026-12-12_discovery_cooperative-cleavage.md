---
date: 2026-12-12
line: discovery
arm: cooperative-cleavage
status: running
result: unknown
topics: architecture, training-recipe, inverse, dev-panels
code: src/casmi/inverse/cooperative_cleavage.py, scripts/discovery/cooperative_cleavage_fit.py
scratch: data/tmp/discovery_cooperative_cleavage_20261212/
---

## 2026-12-12 · Which cuts are compatible?

Records searches for joint propensity, separable rate, cooperative cleavage, through-bond, Protenix, triangular and pair integral found the [full path integral](2026-12-12_discovery_path-reader.md), [39431](2026-12-12_discovery_path-multiplicity.md), [Protenix critique](../protenix-review-2026-12-11.md) and [39981–39993](2026-12-12_discovery_trajectory-site-context.md). No record found for complementary latent-role propensities within the physical integral. Pair updates should represent an actual conditional relation. 39981 single shared propagation and segment geometry .74822 vs .74194 supplied. 40099 and 40137 [conditional cleavage](2026-12-12_discovery_conditional-cleavage.md) found most gain in the neutral transition marginal, with posterior directions nearly interchangeable. Select the factor response as the chemistry baseline. The integral in path_reader includes every valid pair but is separable. The observed mark has an MLP that can mimic pair-dependent compatibility, with no matching change in the probability assigned to missing ions.

[Joint compatibility](../ideas/cooperative-cleavage.md). The site representation follows six directed message passes with shared weights before observations. A fresh fit combines these updates and central distances with cross-formula training, observed quality and internal-transition evidence (geometry). Its K2 integral still uses r_i r_j. New response assigns every edge two distributions u_i,v_i over d=8 latent chemical roles. Multiply r_i r_j by d/2 times (u_i dot v_j + v_i dot u_j). Both orientations share one compatibility. The bridge integral is one half the sum of each weighted u_i times all weighted v in its drawing excluding its own v_i. A ring group needs both arcs. All reductions in FP32. Initialize one role uniform, exactly recovering independence. Compare free complementary roles (affinity), shared roles (like, agreement only), and affinity multiplying the observed term but leaving opportunity unadjusted (mark). The matched gate is evidence for the effect of joint rates under this architecture, with the mark treatment a diagnostic of the normalization.

40046 and 40101 geometry and 40000 transition moments. 70,902 blind FIT menus, four passes, 39845 control loss and offsets. Primary affinity vs geometry, then geometry vs 40077 factor, affinity vs factor, like and mark. At fixed weights remove the interaction, local segment, or all learned geometry. Restore 40077 factor and 39845 cross on every measured support. Predictions on raw products 1,438 and 845, respectively: geometry .738/.518, affinity .743/.526, like .740/.519, mark .741/.515. Supplied joint geometry .789, affinity .793, strongest gains on equal K1 occupancy with different central connections. Calibration risk on heavy sparse chemistry. Directionally ambiguous weak supervision could leave roles unused. Additional full and supplied controls and simultaneous intervals. No reserve, no generalization claim, no model fusion.

CPU tests and plan .007 CPU-h vs .002, .8 GiB vs .5. Profile B128 × 96 × four arms with live FIT. 40101 B128 .00642s/step plus transitions, calibration and segmented integrals, expect .007–.009s. Profile 20–32 GPU-s vs 15s input plus 3s updates, 22–25 GiB device vs 20, 2.7GiB anon vs 1.75 plus 1GiB mapped. Four complete fits 88–110 GPU-s vs 76 for preflight and actual replay. 3GiB anonymous vs 2.3. Two independent releases ~21s each vs 12s preflight and replay, 4GiB host vs 2, 11GiB VRAM vs 8. CPU grades .025 CPU-h vs .006, 3GiB vs .9.

### 2026-12-12 · Exact partition and gradient checks

40172 passed 14 tests, one unrelated GPU test deselected. 40178 all seven focussed tests including registry and controls passed. Both used .52 GiB anonymous. 40173 signed plan. Partition and derivative agree with explicit unordered pairs, including singleton components. Complementary roles can prefer crossed assignments at fixed per-site rates. 40176 profiled the real FIT stream, .344/.428/.419/.424s for 48 warm steps. Geometry costs .82ms above the 40101 reference. The new role and pair reductions add 1.75 ms. Expected four-arm replay 74.5s plus 16s preflight and receipt. Profile 17.15s, 1.81 GiB anon, 2.81 RSS, 21.01 allocated 23.48 reserved. 4G host / 25GiB VRAM, 139s wall guard with cold-start and disk-load variation.
