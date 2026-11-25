---
date: 2026-11-25
line: c3-iterate
arm: formula-loss-graph
status: completed
result: "The observed neutral-loss graph adds +4.9/+4.1 pp Recall@5 over single-peak complements. Reserving the guarded top formula gives 159/204 z_np and 406/534 z_other at five."
topics: formula-adduct, spectrum-density, c3-absent-truth, eval-protocol
code: scripts/editsearch/c3_formula_rank.py
scratch: data/tmp/c3_formula_rank_20261125/loss
---

## 2026-11-25 · Observed fragment links and a reserved incumbent

The [first score](2026-11-25_c3-iterate_formula-ms2-rank.md) retained measurable right-spectrum evidence under controlled permutation but missed the absolute top-five gate. Its enforced complement tests a single peak and adds little over density normalization. Test an additional conditional emission from the other observed peaks. Keep exactly the previous menus, matched foreign pairs and precursor likelihood.

For each view build at most two higher-mass parent peak options per child using common exact neutral losses and the combined mass uncertainty. When a parent's most credible subformula is assigned, check that deleting the loss gives a feasible child and precursor complement under the same ion carrier. Mix the resulting mass density into the child's existing composition density using at most .35 signal weight, scaled by the probability of the parent assignment. The child still contributes once. Parent and child both use their own observed masses. Use fixed loss definitions and no fit. [Fragmentation-tree precedent](https://arxiv.org/abs/1412.1929)

Also test a fixed-budget ranking policy that promotes the already issued guarded formula when it belongs to the common candidate menu, then fills the other slots from the graph-ranked hypotheses. The right and foreign fit no parameters and use the same incumbent reserve. This follow-up is motivated by observed first-panel performance and should receive independent confirmation before deployment. Predict +0–5 points Recall@5 from the graph alone and +3–10 points from incumbent reservation, relative to the graph. Require a positive matched right-minus-foreign value at top five under both policies.

Minimum work is the previous 81.8 million heavy combinations plus one sparse edge projection for under 7,000 views, and a shared histograms and readout pass, around 12 CPU-s and .55 GiB resident. Forecast 18–70 CPU-s and 1.0–1.6 GiB anonymous, with separate one-time Numba fixture compilation. Use four CPUs, 2.5 GiB and zero VRAM.

### 2026-11-25 · Results

CPU 26165 reproduced the first experiment's non-graph scores exactly and sealed the same raw peak bytes and foreign-pair ledger. The new graph adds +4.9 points top-five for z_np [1.1, 8.8] and +4.1 points for z_other [1.7, 6.8] over the per-peak complement. Its standalone top-one adds 14 and 52 correct formulas over that complement. The matched right-minus-foreign top-five gaps grow to +18.1 [8.6, 28.6] points for the 149 z_np bags and +20.4 [15.3, 25.7] for the 504 z_other bags. Intervals use signed scaffold families.

| Arm | z_np @1 / @5 / @10 (204) | z_other @1 / @5 / @10 (534) |
| --- | ---: | ---: |
| Guarded incumbent | 105 / 105 / 105 | 234 / 234 / 234 |
| Per-peak complement | 77 / 127 / 148 | 145 / 369 / 430 |
| Graph | 91 / 137 / 154 | 197 / 391 / 444 |
| Reserved incumbent plus graph | 110 / 159 / 166 | 240 / 406 / 449 |

The reserved policy reaches 77.9% and 76.0% at five and 81.4% and 84.1% at ten. Its top-five matched right-minus-foreign advantage is +6.0 [1.4, 10.9] and +13.1 [9.1, 17.2] points. The reserve visibly carries a large part of the absolute accuracy. In matched z_np its top-one fallback does slightly worse with right spectra than with foreign spectra in the subset where the incumbent slot is unavailable. This read stays below the registered 80% top-five gate. Conditional common losses add evidence, and many true hypotheses still need better ranking.

The stage used 11.55 scoped CPU-s and 1.04 GiB sampled anonymous peak. The wrapper used 47.19 CPU-s and 46.67 wall s including both cold Numba test variants. GPU and VRAM were zero. [Loss and reserve rank tape](../../data/tmp/c3_formula_rank_20261125/loss/stage/stage.json) · [Late paired read](../../data/tmp/c3_formula_rank_20261125/loss/read/read.json)
