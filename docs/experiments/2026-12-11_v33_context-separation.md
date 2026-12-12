---
date: 2026-12-11
line: v33
arm: context-separation
status: completed
result: "35964 tied-physics refit on 5,355 training and 2,951 development owners. New head vs source_odds on 1,353 simulated reversals .6903 vs .4597, generated MRR@25 +.02633, catalogue −.00824, overall −.00327 [−.00688,+.00060]. Source calibration cost .12183 of .13378 excess NLL."
topics: architecture, neural-ranker, catalogue-prior, c3-absent-truth, shortcut-leakage
---

## 2026-12-11: context-separation (v33)

### 2026-12-11 · Mechanism and prediction

The [trained context audit](2026-12-11_v33_context-weights.md) found that averaged over opposing pairs on 1,353 mixed formula occurrences, the 35964 head respected a simulated +.5 physical margin in both directions only 12.13% of the time with priors cleared. Relative seed similarity carried a strong source preference. Its ordering among generated answers was still informative. The earlier [source odds](2026-12-11_v33_source-odds.md) head ties each source's mass to its strongest physical hypothesis and an expectation of learned evidence. Its evidence can explicitly read seed scores. Its rival features cross sources and its source normalization pools different formulas. Changing one route can change the other source's conditional ordering and a particular formula's source odds.

Implement [source-conditioned context](../ideas/source-conditioned-context.md) under a new flag. Retain the existing local network and detached physics. Compute every raw context margin against candidates of the same source. Calibrate generated versus catalogue log odds with a learned positive slope on the physical maxima difference and an explicit additive offset. Predict both from the four unexplained summaries, precursor survival, two posterior-weighted physical deficits and three posterior-weighted direct catalogue reference measurements. Exclude seed scores, route tags, prior fields, library density, precursor prior, candidate order and counts from this calibration. Give each source its calibrated mass, each formula its share under that source's physical posterior, then distribute the resulting mass by a context-adjusted conditional softmax within the source and formula. Define probabilities at temperature one. A seed can change its own conditional rank. No context residual can change the total assigned to a source or to any source-formula cell. The outside event remains separate.

Use CPU fixtures for agreement with a literal conditional probability oracle, gradients under the real joint loss, a real optimizer update of calibration and conditional readouts, permutation, shifts, singleton and missing-source cases, prior and proposal perturbations, live versus OOF scoring and legacy behavior. Require graph capture of the isolated normalization and fail-closed checkpoint mismatches. Expect 5–22 CPU-s, 1.3 GiB resident, minimum ~3 CPU-s and .6 GiB imports with tiny tensors. Use 3G cap, two CPUs and 58s.

### 2026-12-11 · Development study before fitting

Use the exact failed 35964 EMA and the signed 5,355 fold-1 training owners, 2,951 fold-0 development owners and 1,232 swap-eligible destinations from the context-weights record. No other data. Keep stored formula IDs, full slates and legacy mask. No inference from historical retrieval logits or fitted physical model. Use tied physical logits and .5 bag summaries to isolate context. Compare original, existing source odds and new separation at identical inherited local weights and again after one epoch of real listwise training on the 5,355 training bags with these controls. Each new module starts at its declared initialization. AdamW at .001, default decay, batches of 64 in the same independently shuffled owner sequence, .5 prior dropout, same-formula loss weight .5 and .001 residual penalty. No search, no selection, no persistence of fitted weights. Compare development negative log likelihood, exact tie-averaged MRR@25, source mass and within-source same-formula AUROC. Measure full and cleared. Estimate paired uncertainty by resampling formulas on matched development owners. Expect improved source calibration relative to either untrained factorization at the cost of reproducing some training prevalence bias. Tied physics alone cannot train the physical slope. Exercise that gradient explicitly in fixtures.

On every mixed formula occurrence, select one catalogue and one generated candidate by a fixed random draw independent of truth. Give each a simulated physical lead of .5 in turn, recompute all ten spectral comparisons with other scores tied and check correct order in both directions. Report cleared source odds before and after zeroing route fields 19–22, and check the same-formula mass as well as whole-source mass. Predict the new model at zero steps more than doubles the old reversal rate without losing >.08 within-generated AUROC. After fitting, expect source odds from the new head to be invariant to route perturbation within 1e−5 even if source prevalence hurts the symmetric stress test. This is an architecture diagnostic. The incumbent failed all three gates and every restriction remains. No holdout, release path or promotion.

CPU only. Minimum two verified shard streams, one checkpoint map, 3 × 5,355 gradient examples and the matched evaluation calls. Estimate 35–125 CPU-s including pinned reads, .95 GiB resident floor, 1.3–2.4 GiB peak RSS. Use 4G cap, two CPUs and 168s for import and allocator overhead. Store no candidate rows or model files. Keep the aggregate read here.

### 2026-12-11 · Controlled fit and source interventions

[The new option](../../src/casmi/v33/source_odds.py) adds 22 calibration parameters to the inherited local network. For detached physical scores e and local adjustments d, the odds of generation are exp(offset + positive scale × (peak generated e − peak catalogue e)). Within each source a formula receives its share under softmax(e). Conditional on both, keys receive softmax(e + d). The source offset starts at zero and scale at one. Only the local path can read seed similarity. Its two context margins compare against same-source rivals across the bag and within formula. The existing `--source-odds` option derives a source update from a learned per-key score, which can read these seeds, and pools conditional adjustments across formulas. `--source-conditioned` is a separate, mutually exclusive opt-in. A legacy checkpoint loads the original path. Cross-architecture loads fail strictly.

CPUjob 36751 passed 84 tests including the [new fixtures](../../tests/test_v33_context_separation.py) in 18.05s with .73 GB anonymous peak. Job 36756 ran [the matched fit](../../scripts/v33/context_separation.py) from the repository root on two CPUs, 40.96 CPU-s, 1.14 GiB peak process RSS and .71 GB anonymous peak. Hash checks matched the training and development archives, 35964 checkpoint, summary and EMA context digest `83dca410cd3ee1f783b6df53104f617702ecb5113169e9969b4918ab7d92b6f3`. All three heads took 84 gradient steps each. Mean training losses were 6.2972, 6.4402 and 6.5247 in table order. No persistent weights or candidate outputs.

**Simulated physical leads with priors cleared.** One opposing pair drawn per mixed formula occurrence, 1,353 pairs from 1,232 destinations. Each direction promotes one key by .5 with everything else tied. Last two columns give the largest absolute change in generated versus catalogue log odds after removing route channels 19–22, over both directions.

| Head | Stage | Catalogue lead respected | Generated lead respected | Both | Formula odds shift | Bag odds shift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Inherited | .9778 | .1390 | .1168 | 1.811 | 1.811 |
| Source odds | Inherited | .9209 | .9638 | .8847 | 2.759 | .0000012 |
| Conditioned | Inherited | .9180 | .9704 | .8884 | .0000015 | .0000014 |
| Original | Fitted | .9719 | .0761 | .0480 | 3.735 | 3.484 |
| Source odds | Fitted | .9645 | .4952 | .4597 | 3.800 | .5515 |
| Conditioned | Fitted | .9571 | .7332 | .6903 | .0000017 | .0000017 |

Both factorizations more than doubled the original reversal rate at initialization. They were close to each other then. Existing source odds starts with zero source updates, yet its global normalization already allowed large formula-specific shifts. The new formula normalization met the 1e−5 tolerance after learning. Reversal rates reflect the response to imposed scores. They cannot establish that the actual physical model picks the correct leader.

**Tied physical scores on the retained development roster.** 2,527 catalogue answers and 424 generated. MRR@25 averages exact tie breaks. NLL uses all valid candidates. The within-source term includes formula selection. The last column is macro AUROC against generated rivals of the same formula on the 423 eligible generated answers.

| Fitted head | Priors | MRR | Catalogue MRR | Generated MRR | Mean generated mass | NLL | Source NLL | Within-source NLL | Generated AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Full | .22853 | .25653 | .06159 | .20022 | 3.89356 | .43921 | 3.45435 | .66235 |
| Source odds | Full | .23066 | .25285 | .09838 | .31193 | 3.93094 | .48621 | 3.44473 | .66118 |
| Conditioned | Full | .22739 | .24461 | .12471 | .43462 | 4.06472 | .60803 | 3.45669 | .65543 |
| Original | Cleared | .05975 | .04601 | .14163 | .24796 | 4.61529 | .45148 | 4.16381 | .65908 |
| Source odds | Cleared | .05802 | .04176 | .15492 | .31193 | 4.64554 | .48621 | 4.15933 | .66118 |
| Conditioned | Cleared | .04147 | .01566 | .19530 | .43462 | 4.78970 | .60803 | 4.18167 | .65543 |

Before fitting with priors available, the three MRRs were .23133, .21665 and .21957. Generated AUROC was .66446, .65971 and .65971. Source NLL on both factorizations started at .69291. Tied scores, constant bag summaries and masked reference observations leave the new calibrator only a constant offset to learn on mixed bags. Its fitted generated mass on those bags was .43477. Generated answers represented .30812 of training and .14368 of development. Even the training share was much lower than the assigned mass. This confounds a partially learned intercept, an objective including conditional same-formula loss and real prevalence shift. The physical slope was exercised only in fixtures.

Paired formula bootstrap, 2,048 draws and marginal 95% intervals. Full MRR difference versus original −.00114 [−.00579,+.00354] and versus source odds −.00327 [−.00688,+.00060]. Versus source odds the generated change was +.02633 [+.01610,+.03646] and catalogue −.00824 [−.01201,−.00416]. Within-source generated AUROC moved −.00576 [−.01801,+.00581]. Cleared MRR versus original moved −.01828 [−.02043,−.01585]. The opposing gains and losses give no evidence of better ordering among generated rivals.

**Post-fit accounting.** Full NLL decomposes exactly into source NLL and NLL conditional on that source. Assign all three fitted heads the same source probability on each owner, keeping conditional distributions fixed. The .13378 excess versus source odds [.12376,.14389] falls to .01196. Versus original it falls from .17116 [.15054,.19180] to .00233. For example, using training prevalence on the 2,950 mixed bags and probability one on the sole catalogue-only bag adds .48445 to each conditional NLL. This accounting makes no rank prediction. Separately, reweighting only the two observed MRR means to the training mix gives .19647, .20526 and .20767. Conditioned overtakes original above .15887 generated and source odds above .23841 if both stratum means stay fixed. Neither this assumption nor the generated share is established for the board.

The opt-in head prevents seed-driven shifts of source and formula probability. Its intercept needs actual independent acquisition evidence and calibrated training under catalogue coverage variation to test the intended source decision. No joint-model win, promotion or gate exception.
