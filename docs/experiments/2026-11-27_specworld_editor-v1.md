---
date: 2026-11-27
line: specworld
arm: editor-v1
status: stopped
result: "Superseded by one-shot supervised generation before the editor RL fit or held read."
topics: writer, generation, training-recipe, metric-key, c3-absent-truth, eval-protocol
scratch: data/tmp/specworld_editor_20261127
---

## 2026-11-27: editor-v1 (specworld)

### Prediction and protocol

`records find SpecWorld Editor` found the [design](../specworld-design.md). The [SpecRefine V3 record](2026-11-27_specrefine-rl_grpo-v3.md) found fewer extra wrong repeats but one fewer W1 disjoint hit at 16 draws. The [shared-trunk fit](2026-11-27_specworld_core-v1.md) measured weak fixed-slate scores without analog context and left analog localization untrained. The editor tests whether localized atom and peak evidence makes exact-key reach learnable when the policy ranks explicit, chemically supported seed edits.

Predict greater W1 and NP500 small-budget reach when the target edit exists in the signed seed menu and the unexplained peaks identify its attachment site. Score all signed queries as the primary read. Report the legal-menu reach ceiling, raw recall at 16 and 48 draws, plus distinct issued keys and target reach under the 24-candidate cap before DB novelty filtering. Use W1 donor-disjoint parent-absent (439), NP500 (500) and z_np (204), alongside the archived V5 SFT prefix controls. Reuse the SFT blind formula menus and the original envelope of up to nine physical acquisitions. NP500 has 88 queries beyond that width. The writer retains its own adduct filtering. The editor chooses how to allocate its own draws across the same formulas. NP500 and z_np each have one missing menu and retain that query as a miss. Keep exact label keys outside held generation. H2 remains sealed.

Fit only on measured signed V4 queries and leave-self-out donors with owner, metric-key and scan checks. Freeze the compatible upstream shared state producers and verify each offered group against the DB frontier using shared MolTrunk, HybridFragPhysics and ComplexJudge, with all-zero source features for generated graphs. Sample 16 raw actions per fit prompt, giving every exact-key hit +1 and charging later wrong-key occurrences −.25. The verified judge posterior only supplements exact-hit credit. The initial component fit leaves its upstream modules frozen to isolate the editor.

### Compute prediction and current dependency

A four-query update needs at least one shared spectrum/seed encode, one score per legal edit, 64 samples, at most 64 new unique graph encodes plus joint physics and judge over up to 72 candidates per query, and one editor backward pass. Reuse DB states and the existing signed graph/acquisition stores. At 1,000 updates this bounds raw fit draws at 64,000 and held draws at 54,864. Profile the representative signed path with its actual legal-action, fragment and peak widths before fit submission. Use priority 2 and expandable segments; derive memory admission and full GPU seconds from that profile. Exact CPU chemistry work is once per distinct supported structure per menu and the held paired read is on keyed output only.

The available Physics and Judge component fits use the standalone bond-message and peak adapter. Their weights have no common trained-latent binding to the shared MolTrunk and SpecAnalogTrunk. The editor driver therefore requires an in-tree provider and digest-bound compatible shared trunk, physics and judge artifacts. It verifies V4 owner and acquisition roles and will not substitute the isolated component adapter for a shared-state release. The W1 packed SFT acquisitions and signed physical scan lists matched exactly for all 439 queries. The three held read ledgers were reconstructed at 439, 500 and 204 queries; this verifies the evaluation population and menus. No GPU fit or model-performance read is registered yet.

### Implementation verification

Job 28057 passed 38 editor, shared contract, trunk, physics and judge tests. Independent fixtures cover positive and negative formula deltas, same-formula relocation, changed atom-error site selection, changed peak-residual substituent choice under autocast, and a mixed DB/generated bag with unequal graph and fragment widths. The current editor policy samples a bounded menu of local grafts, relocations and bond-order changes. Unreachable truths remain misses. Sparse menus can yield fewer than 16 distinct candidates under the same draw budget. Held reach is unmeasured until the compatible bound provider is available.

### Writer RL objective amendment

Use [MaxRL Eq. 9 and Theorem 2](https://arxiv.org/html/2602.02710v3) for exact-key correctness. The behavior group contains 16 independent draws with replacement over latent editor actions. If K draws hit the exact key, each contributes 1/K to the correctness term. An all-miss group contributes zero to that term. At the behavior policy this estimates the order-16 harmonic mixture of pass gradients, whose population weight is the geometric sum in the failure probability. Average across queries after summing within each group. Keep the wrong-repeat and invalid penalties and the detached joint-judge preference as separate per-draw auxiliary coefficients.

Apply [RIPO Eq. 11 and Eq. 15](https://arxiv.org/html/2607.10169v2) to the complete categorical edit action, with delta .05. Freeze actions, behavior log probabilities, chemistry and judge coefficients for two optimizer passes. The first pass is on-policy. The second re-scores those actions after the update and uses the probability-dependent clipped surrogate. This adapts the paper's clipping equation and uses no additional experimental dual clip. The second pass needs one extra editor forward/backward with the same already-encoded evidence and judge output, and uses no extra draws. The compatible provider and checkpoint dependency still applies.

### Centered MaxRL directive

Use the centered [MaxRL Algorithm 1](https://arxiv.org/html/2602.02710v3) estimator in place of Eq. 9. For groups with at least one exact hit, assign each active draw the binary advantage `r / mean(r) - 1`, divided by the active draw count before summing the surrogate. Drop the exact-hit term on an all-miss group. There is no standard-deviation normalization. Appendix D shows that this choice has effective order 15 on the on-policy pass with 16 draws. The auxiliary chemistry and judge coefficients stay separate. RIPO still applies to each complete categorical edit action using its frozen behavior probability on two optimizer passes.

### Superseded before training

The user switched Module 4 to purely supervised one-shot generation. No editor-v1 RL fit or held performance was measured. The active comparison moved to [generator-v1](2026-11-27_specworld_generator-v1.md).
