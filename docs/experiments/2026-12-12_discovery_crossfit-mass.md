---
date: 2026-12-12
line: discovery
arm: crossfit-mass
status: running
result: unknown
topics: inverse, training-recipe, neural-ranker, eval-protocol
code: scripts/discovery/crossfit_mass.py, scripts/discovery/crossfit_mass_bank.py, scripts/discovery/crossfit_mass_train.py, scripts/discovery/crossfit_mass_fit.py, src/casmi/inverse/crossfit_mass.py
scratch: data/tmp/discovery_crossfit_mass_20261212/
---

## 2026-12-12 · Train against the strongest independent rivals with calibrated pressure on the residual tail

Records searches for sampled softmax, rival replay, cross-fit negatives, control variates and exact denominators found [38318 and 38328](2026-12-12_discovery_risk.md), [38350](2026-12-12_discovery_adaptive-fit.md), [38104](2026-12-11_discovery_isomer-hard-fit.md), and no matching independent head experiment. On inventories above 10k a uniformly sampled model supplied under 1% of the strongest rival's full pressure at the examined checkpoint. Amplifying rare impulses increased variance sharply and lost .01387 RR@25. Replaying earlier sampled leaders in a different fit moved by −.00093. Neither treatment ever identified the strongest rival outside its draws. The [family-blind models](2026-12-12_discovery_fit-structure.md) and [complete 39580 search](2026-12-12_discovery_fit-structure-issue.md) now give [a different training signal](../ideas/crossfit-catalogue-mass.md).

### FIT diagnostic before training

Use only 39580's 360,990,403 signed prices, FIT physical intervals and witnesses. Remove all direct positives of the ensuing 70,902-owner fit from the unmeasured catalogue. For each indexed answer, hold its price fixed as measured positive and measure the complete competing mass. For H=0,1,2,4,8,16,32 keep H leading unmeasured alternatives exactly. Compare the mass and its true conditional sampling variance on the rest. Exact-recall misses cannot be normalized by a missing target price and are counted separately. The ensuing optimizer still trains on every measured positive. The diagnostic approximates the denominator's measured part by just the target because it measures a single frozen search. Include broad arrays (at least 10k eligible rivals), small arrays (under 2,048), wrong leaders and paid answers. Distinguish a full inventory proxy under an independent model from the learned ranking after refit.

Take a shared uniform draw of m=min(N,32) from N eligible unmeasured representatives per formula. Given j overlaps with h=min(H,N) measured-exact head positions, the remaining k=m−j are uniform without replacement on M=N−h. Estimate their total by M/k times the sampled sum. If M>0 and h≤8, k≥1 and either k=M or k≥24. Use the finite-population variance M²(1−k/M)S²/k, S² with denominator M−1. Average analytically over the hypergeometric overlap, without drawing scores. Measure relative variance with the known full denominator and exact strongest-rival gradient. Predict H=8 captures >70% of unmeasured mass in aggregate over indexed owners and reduces the median relative variance by at least 8x on broad arrays, but >10% of broad arrays retain relative variance >.1 under this independent ranking. Measure residuals including singleton and empty inventories. No evaluation panel, numerical prior optimization or per-owner diagnostic product.

### Decision experiment

Use a new independent proposal domain for all arms to avoid sharing a random draw with the head selector. Keep exact original network, owner order, physical observations, measured-pair, retrieval and Bernoulli losses, AdamW and 24 complete passes of 70,902 FIT owners. Uniform is ordinary rotation with the new proposal. Leaders adds eight exact unmeasured positions per owner using the conditional population adjustment above. Uncertainty also accounts for residual variance via .5 log(1+V/Z²) added to log Z, with V using the unbiased sampled variance of the residual conditional on k. Differentiate through all terms. The log form retains nonnegative rival derivatives even in nearly degenerate samples. An [independent audit](2026-12-12_discovery_catalogue-uncertainty-audit.md) tests this choice against the simpler V/(2Z²) expansion. Exact enumeration and empty tails must give zero adjustment and the native exhaustive gradient. No numerical teacher outputs or rank features enter any network. All heads are individual identities, not target labels. At inference each network is standalone.

Predict uniform .577, leaders .585 (+.008), uncertainty .587 (+.010) supplied-formula RR@25 on the already-exposed 18,038 TRAIN development panel. Anticipate the largest gains (+.015) on inventories at least 10k if independent rivals transfer. Risks include memorizing the fixed head or drowning out measured pairs. Also compare both treatments directly to the archived 38360 Structure. Use a separate issuer and family-level simultaneous intervals. No claim about the leaderboard, no reserve or protected populations.

### Cost before diagnostic

CPU through cpujob. Small fixtures 1 CPU 3 GiB 21s, predict 2–4 CPU-s and .8 GiB RSS vs .45 GiB imports. Full one-pass diagnostic 2 CPUs 4 GiB 44s, predict 8–23 CPU-s, 2.5 GiB RSS and 1 GiB anonymous, total <.01 CPU-h. Minimum 1.444 GB price authentication and one numerical pass over 361M float32 prices, their first two moments and the top 32 unmeasured entries per query, ~3 CPU-s and .85 GiB RSS plus mapped input. No GPU or chemistry precompute. Register training and storage costs separately below before issuing.

### 2026-12-12 · Saturation convention

At h=32 and N>32 the diagnostic-only overlap j=32 would leave no residual observation with probability 1 / choose(N,32). Count one additional random draw on that event to retain an unbiased residual sum. h=8 never needs such a fallback. Define wrong leader and paid by the target's full native price rank counting strictly higher prices, report miss count separately, and keep the head restricted to unmeasured positions.

### 2026-12-12 · Frozen independent mass and variance

39672 uncovered a fixture-only zero-head partition endpoint error. After correction 39678 passed all seven fixtures against literal finite subset enumeration in 2.13 pytest seconds and .43 GB peak sampled anonymous. 39682 used 4.270 process CPU-s, 2.161 GiB peak RSS including mapped tape, .464 GiB sampled anonymous. Of 70,902 owners, 69,112 had a native representative. Among these, 23 had no unmeasured alternative.

| Frozen search | Indexed | Fraction of rival mass in eight leaders | Median relative variance at H=0 | H=8 | H=32 | Fraction above .1 at H=8 |
|---|---:|---:|---:|---:|---:|---:|
| All | 69,112 | .6351 | 3.847 | .0576 | .00339 | .425 |
| At least 10k alternatives | 11,551 | .5596 | 18.655 | .5639 | .05856 | .760 |
| Below 2,048 | 27,600 | .7087 | .943 | .00722 | .00020 | .126 |
| Wrong leader | 44,527 | .6365 | 6.969 | .1230 | .00902 | .535 |
| Paid | 57,141 | .6865 | 3.798 | .0320 | .00147 | .352 |

The head concentration forecast was high. The 33-fold drop in broad median variance passed forecast, but a majority of broad inventories still had substantial residual uncertainty. This measures frozen-model overlap. It cannot establish how well the same alternatives anticipate the new network's logits.

### 2026-12-12 · Proposal commissioning

Issue the alternative map and head identities through cpujob 2 CPUs 4 GiB 32s, expected 4–12 CPU-s, 1.6 GiB peak RSS, 1.15 GiB sampled anonymous vs ~3s and ~.9 GiB for imports, owner and role authentication, 18,957 independent formula permutations and 14.1M compact addresses. Fixtures via cpujob 1 CPU 3 GiB 24s, 2–5 CPU-s and .8 GiB RSS vs .45 GiB minimum. Under .01 CPU-h. Expect exact 38515-era owner groups, 31,766,682 eligible rivals after excluding 69,112 measured witnesses, 9,808,756 distinct uniform rows, zero direct contacts, full 24-pass coverage of each measured owner, 54,002,784 sampled query-rival pairs. Select only the first unmeasured native positions from 39594 by candidate ID and stable price order, falling back to 39580 if censoring at 128 predecessors leaves too few. Store compact physical indices. The full Structure trainer will never access the search prices. Verify no supervised producer ancestor sees the recipient pair or any development owner.

### 2026-12-12 · Cover a less concentrated head at the same projection budget

Because 39682 found residual variance above .1 for 76.0% of broad inventories, register a fourth matched arm. Use OOF ranks 1, 2, 3–4, 5–7, 8–11, 12–16, 17–23 and 24–31. Each stratum contributes one position with weight equal to its width, starting from an independent uniform offset and cycling through all entries. Adjust shared uniform counts against the whole exact prefix of 31. At least one random residual is observed whenever residuals exist. Use no log correction in this arm. For N≤32 every arm preserves the complete exhaustive denominator and gradient, bypassing additional scores. The partition sum is unbiased conditional on fixed scores, with a separate variance audit and explicit logarithm-bias caveat. These arms train against the same objective at distinct levels of approximation. Predict stratified .590 RR@25 and +.020 vs fresh uniform on broad inventories. Report all ten paired contrasts among four arms and the archived release. No repeated population for arm selection outside exposed TRAIN.

### 2026-12-12 · Proposal and variance audit

39721 passed 11 sampling and pressure fixtures in 2.08 pytest seconds at .44 GB sampled anonymous. 39727 sealed [the bank](../../data/tmp/discovery_crossfit_mass_20261212/bank/receipt.json) SHA-256 `4844f878aef79e616aa4232ab80f1d664e03f8911e7a8eb476d794d2313c976a`. All population forecasts held exactly. There were 10,857,045 distinct public rows in the joint cache, 565,851 valid top-eight entries, 2,180,268 valid top-31 entries, 1,078 exhaustive owners and zero truncated searches requiring the fallback. Process 5.738 CPU-s, 1.295 GiB RSS and .768 GiB sampled anonymous.

[39691](2026-12-12_discovery_catalogue-uncertainty-audit.md) found negative weak gradients under the linearized correction in 84/919 synthetic inventories and zero in the log form. The log form reduced error of the expected gradient on all 919 while increasing expected squared gradient error. [39728](2026-12-12_discovery_catalogue-strata.md) measured mass parity to 3.33e−16 on the frozen search and median relative variance .057631 to .006434 for stratification vs eight exact positions. Broad inventories .563928 to .063429. The 33–64 group was worse in 674 of 753 cases, median .000029 to .000719. The expected log partition remains biased. Disjoint deterministic epoch reuse also changes correlations between passes as the model moves.

### Cost before objective validation and training

CPU through cpujob, 1–2 CPUs and 3 GiB, 24s per invocation. Forecast 2–6 CPU-s per fixture group or physical rebind at .9–1.5 GiB RSS, .6 GiB minimum and 1.5s imports, .01 CPU-h total. Test exact denominator and gradient parity at full coverage, overlap removal, all-empty, short-tail, padded and saturated rows, stable sampled gradients, private matrix products and held-out ancestry checks. No GPU outside gpuscope.

Profile via priority 2 mlq and gpuscope, 2 CPUs, 5 GiB host, 26 GiB device, limit 40s. Forecast 25–35 GPU-s, .009 CPU-h, 3.5 GiB RSS, 2.8 GiB sampled anonymous, 20–25 GiB device reserved. Measure the real physical projection, compact 10.86M-row cache, complete batch shapes, all four trainers with two epochs each. Floor 8.8s input as measured 39573, ~12 GiB packed cache, 1.6 GiB model and optimizer, gradients and activations, four base 140-step runs at ~.61s/35 steps plus additional 3×140×8,192 candidate projections. Exclude profile checkpoints. Full estimate 145–204 GPU-s with 6,720 updates at baseline .0175s/step plus extra head projections and hashing. Refine after profile. Hold all public and evaluation scores apart from TRAIN.
