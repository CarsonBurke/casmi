---
date: 2026-11-28
line: ideate-prior
arm: release-attribution
status: completed
result: "Exact v7-fix TreeSHAP sums match W1/H1 raw scores to <2e-14. Half-damping catalogue gives W1 −.02371 [−.03469,−.01297], H1 −.03333 [−.05934,−.00972]. W1 top-five damping oracle +.00900–.01125 after absence sensitivity."
topics: catalogue-prior, popularity, ranker-gbdt, dev-panels
---

## 2026-11-28 · What the deployed GBDT assigns to catalogue evidence

The [old TreeSHAP decomposition](2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence.md) prices catalogue attribution before v7-fix and the [far-rival analysis](2026-11-23_farrival_far-rival-loss-anatomy.md) uses the older feature-family anatomy. The old contribution matrix has the same drawing coordinates and a different score sum from the exact .518 W1 release archive. This test asks about actual v7-fix assigned feature margins and the room to shrink those margins on the expensive end of the ranked list. It differs from a per-feature refit or broad contrary-score consensus.

Freeze the global top five native distinct metric keys for W1 and H1, then group comparable formula slots inside them. Read LightGBM prediction contributions from the actual shipped five boosters and the original deployed feature matrix. W1 uses only each query's exact archived held fold. H1 projects features from the exact v7-fix dump with the frozen feature builder and averages the same five boosters. Require the raw sum to reproduce the stored score at 2e-6 or better on every retained drawing. The catalogue grouping uses the preexisting feature names and excludes spectrum similarity features. Read a second grouping of just the 28 features excluded by the deployed nopop fit. Wholly missing feature support remains a failed parity check. A decomposition is an accounting distinction inside the observed decision function. Interactions allocate to more than one family, and removing an attribution is neither an interventional effect nor a calibrated likelihood.

Price half-damping and full-damping of the learned catalogue contribution on the fixed formula slots. Give each query an optimistic choice of any attenuation between zero and one. Compute the exact minimum available rank by testing signed score crossings. Include all owners and leave truth ranks outside five unchanged. For pairs including the global winner measure the share of losses and rank-one controls where the catalogue allocation alone supports the winner. Label exact catalogue margin opposition and any C3 dependence. NP500 does not have the parity-compatible released features for this exact attribution read.

**Before scoring.** I expect H1 and W1 half-damping to lose or have positive net under +.005 (P=.8). I expect <+.02 same-formula top-five W1 oracle after applying the zero-transfer sensitivity at .27 hidden absence (P=.6). If the oracle is larger, the fixed gate still requires independent evidence useful for reaching that oracle in both panels. If exact parity fails, keep the parity result with no inference about the deployed attribution.

Performance floor is the same-sort signed lookup and a few thousand TreeSHAP paths in already fitted trees. The previous full 1.37M row report took 507.2 s, including output. Here project at most ~8,565 W1 held drawings and ~770 H1 candidate drawings times five fold readouts. Forecast 20–90 CPU-s, floor about 10, <1.8 GB anon, floor .6. Two CPUs and 2.5 GiB through cpujob at priority 2. All computations are fixed predictions, with no optimiser, new data exposure or GPU.

### 2026-11-28 · Read

Exact shipped contributions sum to W1 and H1 raw scores at worst 1.62e-14 and 5.55e-15. In W1, 130/215 same-formula losses with the truth in the top five give the winner more catalogue contribution, while 173/903 incumbent-correct controls give the first same-formula alternative more. H1 gives 13/36 losses and six of 63 controls. This association answers which rows the model allocated catalogue credit to. It does not establish how much of the rank difference was caused by a catalogue feature alone.

| Frozen catalogue attribution change | W1 class mix [95%] | H1 [95%] |
| --- | ---: | ---: |
| Half damping | −.02371 [−.03469, −.01297] | −.03333 [−.05934, −.00972] |
| Full damping | −.07111 [−.08710, −.05650] | −.11623 [−.15761, −.07792] |
| Truth-aware best damping in [0,1] | +.01765 [+.01192, +.02496] | +.00649 [.00000, +.01656] |

At zero genuine-absence transfer, the W1 best-damping oracle yields +.00900–.01125 with no harm. Damping just the features removed in the nopop release gives an even smaller +.00853–.01079 oracle. The predictions held. Close attenuation of catalogue attributions as a route to +.02 within the top five. It acts on the displayed attribution of a mixed GBDT and cannot constrain a posterior trained on new independent likelihood information.

CPU job 29922 used 29.08 scoped CPU-s and 1.35 GB anon. It hashed the release inputs and read only affected top-five features from the frozen 963 MB W1 matrix. H1 used the light ranker feature projection over the full native slate with original query and formula aggregates. No weights were fitted.

[Code](../../data/tmp/ideate_prior_20261128/release_attrib.py) · [Exact parity receipt](../../data/tmp/ideate_prior_20261128/release-attribution.json)
