---
date: 2026-12-11
line: discovery
arm: pair-objective
status: completed
result: "38204. Pair .531558 vs catalogue .528454, Δ+.003104 simultaneous [−.001296,+.007504] on 18,038 TRAIN with formula. Both correct 129 vs 118 of 438, matched 49 vs 46 of 169."
topics: inverse, training-recipe, neural-ranker, eval-protocol
code: src/casmi/inverse/pair_objective.py, tests/test_inverse_pair_objective.py
---

## 2026-12-11 · Improve both individual choices in one paired contest

[38151](2026-12-11_discovery_isomer-weights.md) correctly assigned 130/175 matched measured pairs, yet solved both independent choices in only 47. [38161](2026-12-11_discovery_stem-scale.md) and [38072](2026-12-11_discovery_isomer-mechanism.md) found little justification for removing the normalizations. [V33 paired exchange](2026-12-11_v33_paired-exchange.md) tested an assignment loss and separate mean single-query CE on fixtures. The [new objective](../ideas/two-sided-isomer-loss.md) couples the cost of independently getting each endpoint right.

For a pair of different measured keys i and j at the same formula, let u = Sii − Sij and v = Sjj − Sji. The assignment gap is u + v. With e = (u + v)/2 and h = (u − v)/2, both choices are correct exactly when e > |h|. Define rᵢⱼ = max(−u, −v) = |h| − e. Add the following per live owner i to the unmodified [38057](2026-12-11_discovery_isomer-fit.md) catalogue inverse objective.

    log(1 + sum over live same-formula rivals j of exp(rᵢⱼ))

The diagonal supplies the one. Each measured pair appears once in each endpoint's denominator with its own competing rivals. A singleton contributes zero. Under the loader each live target key occurs once in a batch. Ordinary catalogue negatives without their own measurements retain their original role in the corrected expanded denominator. Do not invent a reciprocal spectrum for them.

For two measured keys the added sum is 2 × softplus(−min(u,v)). The auxiliary sends all its gradient to the weaker direction, splitting ties symmetrically. Holding u + v fixed, increasing the imbalance always costs more. Independent pair CE gives two separate gradients and pure assignment is invariant to imbalance. The full loss also retains the 64 × averaged bits BCE, symmetric retrieval and existing sampled catalogue cross-entropy at their original weights. The trainer still reports their original four diagnostics in slots 1–4. The auxiliary is slot 0 minus 64 × slot 1, slot 2 and slot 4. No new parameters, score paths or samples. Formula chunks split across batches never create extra pairs. This is an auxiliary preference for balanced decisions and may shift a calibrated posterior when the evidence is inherently ambiguous.

**Forecast before measurement.** Same 70,902 training owners, 424,020 physical scans, schedules, catalogue correction, 24 passes, 1,680 updates. Conditional on the shared round's standard input, predict .531 RR@25 vs [38066](2026-12-11_discovery_isomer-grade.md) .52845 on the same 18,038 TRAIN fold-0 receivers including all catalogue misses. On the [38122](2026-12-11_discovery_isomer-exchange.md) 169 acquisition-matched catalogue pairs predict about four additional pairs with both decisions correct, +.025. Report the assignment outcome as well. Improvement in only the latter would not validate the mechanism. An observational improvement on the measured subset establishes no benefit against unseen rivals. Compare full catalogue grade and nearest rivals with family or connected-component uncertainty on identical support. The coefficient is one unit of listwise loss per live owner. Pairing changes both weighting and local competition. Attributing a change specifically to the maximum would require an additional matched-CE control. No protected material or leaderboard inference.

**Cost.** The implementation record covers one synthetic file only. Tests via cpujob, 1 CPU, 3 GiB cap, 28s, 0 GPU-s. Expected 2–5 CPU-s (.0014 CPU-h), .75 GiB peak RSS versus 1.5 CPU-s and .4 GiB minimum for PyTorch import and gradients. Reuse all model scores. At 1,024 owners the local calculation needs one square of 1,048,576 entries with no new model call. Expect under .3 ms per step incremental GPU time from masking, max and reduction, about .5 GPU-s for 1,680 steps versus a memory-traffic floor around .07 GPU-s at 1.5 TB/s and 60 MB per step. Peak incremental scratch forecast under .10 GiB vs ~.012 GiB for three float matrices. Full fit and grading are owned and budgeted by the round's trainer and independent judge.

## 2026-12-11 · Fixture results, 38172

[Seven checks](../../tests/test_inverse_pair_objective.py) passed in 1.52 pytest seconds under cpujob. The job ran three seconds with .37 GiB resident and .37 GiB sampled anonymous, .84 GiB including file cache. Zero GPU. The explicit two-by-two construction matched the matrix implementation on unequal contests and masked rows for values and gradients. A positive exchange with one lost direction pushed only the losing side in the auxiliary. Ties split its gradient, with perfect zero loss and derivative on singletons. All four baseline diagnostics matched bitwise in FP32 and CPU BF16 autocast synthetic fixtures. Joint gradients matched the independent FP32 reference and were finite in both cases. Ruff passed. [Full round](2026-12-11_discovery_round-fit.md) owns the real profile, training and comparison.

Run the fixtures with `scripts/host/cpujob --threads 1 --mem 3G --time-limit 28s --name pair-objective -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_inverse_pair_objective.py`.

## 2026-12-11 · Shared round read

[38204](2026-12-11_discovery_round-grade.md) measured RR@25 .531558 vs .528454, paired Δ+.003104 simultaneous [−.001296,+.007504]. The forecast .531 missed by .000558. On 169 matched catalogue pairs the arm assigned 133 vs 126 and got both right on 49 vs 46, Δ+.01775 [−.05410,+.08960]. This was one fewer gain than predicted. On all 438 close pairs, assignment rose 313 → 327 and both 118 → 129, Δ+.02511 [−.01963,+.06986]. Nearest-rival pair-win differences on the wider population were +.00536 [−.00579,+.01651] at ≥.65 and −.01163 [−.04335,+.02009] at ≥.80. A positive general effect or improved discrimination among the closest pairs remains unresolved.

[38078](2026-12-11_discovery_isomer-coverage.md) identified just 1,723 training pairs ≥.65 and 155 ≥.80. All of them co-occur in a fitting batch at some point in this schedule. Limited coverage of catalogue rivals is a different constraint, addressed by the [rotation](2026-12-11_discovery_rotation-support.md). Carrying the best measured treatment into that comparison uses exposed development outcomes.
