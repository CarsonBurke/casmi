---
date: 2026-12-11
line: v33
arm: context-weights
status: completed
result: "35964 cleared Stream B on 1,232 swap destinations with physical ties yields .6730 AUROC, .5252 [.5193,.5315] within source. At a simulated +.5 physical lead, generated beats catalogue 14.26% and converse 97.87%. Real CPU swap n=4 gained .0945 entirely across sources."
topics: architecture, checkpoints-ema, eval-protocol, shortcut-leakage
---

## 2026-12-11: context-weights (v33)

### 2026-12-11 · Prediction before measuring the trained EMA

[35964](2026-12-11_v33_joint-forward-pairformer-factorial.md) failed the swap test at .545 physical and .623 total same-formula AUROC after prior clearing. On the identical destinations a catalogue indicator reaches .6569. The [rival balance study](2026-12-11_v33_rival-balance.md) shows that comparison groups differ in their catalogue share. The [proposal intervention](2026-12-11_posterior_proposal-intervention.md) finds that route zeros reveal source on a different population. None measures how much of 35964's own decision survives removal of the source flag or rival-relative comparisons. Test [source-conditioned context](../ideas/source-conditioned-context.md) without training, promoting, relaxing any gate or opening reserved bags.

Bind the failed epoch-five step-3350 EMA, development manifests and source code at 15e36b13b, with the same hashes as the [reciprocal diagnostic](2026-12-11_v33_reciprocal-score.md). Use every retained development bag with a same-formula rival and separately use the 1,232 destinations in 491 formulas from the swap. Every one appears three times with identical live destination features in the cleared test. At the physical-tie intervention each is therefore counted once. Supply no truth position, source label of the answer, or query identity to the head. Assign labels only at grading. The trained head takes ten comparative physical summaries, four unexplained-peak summaries, precursor survival and three copies of each context feature (absolute, compared with all rivals, compared within formula). The masks on 35964 leave the generated bit, proposal route indicators, seed similarity and eleven clearable catalogue priors.

First isolate what this fitted context network can do with real candidate inputs and **no candidate-specific physical preference**. Set every physical logit to zero, retaining exact formula counts, ties, margins, entropy and the learned gate. Use 0.5 for all five bag-level summaries and check 0 and 1. These are interventions, not estimates of the observed .623. Compare all eight combinations of explicit source, routes and catalogue priors. Measure joint absence of source and route after clearing as a null, drop each live channel in turn, and separately remove relative or absolute comparisons at the hidden input. Verify the replay against the original head on both the intact and cleared inputs. Preserve the entire source pattern and candidate values in a second control that rotates complete context rows within formula and source independently of truth. This tests within-group assignment while keeping source proxies alive.

Primary read is equally owner-weighted, tie-aware same-formula AUROC, then the same with rivals restricted to the answer's source and the opposite source. Also measure mean answer minus rival logit and, in mixed formulas, mean catalogue minus generated logit. Show generated and catalogue answers separately. Split logit and AUROC changes between the three inputs by averaging marginal effects over orders. Give formula-clustered paired 95% uncertainty on main contrasts. Predict cleared context reaches >.60 on the eligible swap destinations with tied physics. Expect most of that excess on the other-source comparisons, within-source ≤.54. Expect route-only >.55 via source proxies, adding priors gains >.03 among same-source catalogue rivals, and at least one prior group changes mean gaps more than the explicit source bit. Physical ties, constant bag summaries and channel zeroing may be atypical. Any live-state replay must hold physical summaries and candidate sets fixed and verify the restored score before attribution.

Floor one 456 MiB checkpoint hash, 215 MiB development shards, imports and one comparison transform for ~378k candidates, ~4 CPU-s and .85 GiB resident. Replay the small trained decision network repeatedly with the static comparisons shared. Expect 9–25 CPU-s, 1.2–1.8 GiB peak RSS, two CPUs and 3G under cpujob, 58s cap. Fixtures ~4–9 CPU-s, .55–1.1 GiB. CPU only. No persistent candidate scores. Retain aggregate counts and contrasts in this record.

### 2026-12-11 · Real CPU subset before any score read

The saved checkpoint has no per-candidate development logit tape. Run the actual EMA on a deterministic subset of original and first-permutation swap acquisitions, retaining every candidate on each destination slate. Use one owner per formula with both views single-scan, ordered by SHA-256 of owner ID, without ranking by source or outcome. A first permutation preserves the exact swap construction at seed 2111. Resolve owner labels only when grading. Mimic the cleared comparison on swaps. Restore original catalogue columns in a separate intervention there to measure how strongly they would bias that diagnostic if enabled. Recheck intact and cleared outputs against independent native head calls on both sides. Grade within- and opposite-source effects and the net change in catalogue preference on identical structures. Predict source plus route gives a positive mixed-rival AUROC change on the actual swapped physical state versus unchanged physical logits, within-source change below .03, and catalogue priors improve within-catalogue preference on original acquisitions. Small conditional read, CPU FP32 and a selected set of paired scans, no gate reinterpretation.

Minimum two full Forward calls per pair, no gradient build or disk score cache. Execute first four pairs as the real-path cost sample inside the same queue process. Continue that ordered prefix up to 48 distinct formulas, bounded using the first four pairs' measured CPU-s for a 260 CPU-s inference target. Selection uses resource cost only. Expect 60–320 CPU-s (.017–.089 CPU-h) including pinned manifests, amortized imports and checkpoint. Historical CPU K4 read and K128 GPU timing give little information about large CPU costs, so allow 275s wall on 4 CPUs. Estimated floor 1.6 GiB resident with stores mapped and packed inputs, predicted 2.3–4.7 GiB RSS. Use 6G cpujob and one owner in memory at a time. No additional draws or ranking-based stopping.

### 2026-12-11 · Fitted 35964 Stream B

36588 imported main's trainer with old model code. Running Python with `-P` and the pinned tree before main fixed this. 36592 passed four fixtures with direct masked-head comparisons, exact rotation, tie handling, paired uncertainty and a synthetic full Forward call. CPUjob 36598 ran [the context reader](../../scripts/v33/context_weights.py) on 377,728 development candidates. 19.44 CPU-s, 1.20 GiB peak resident, .79 GB anonymous. All restored scores matched intact and cleared head calls bitwise. Checkpoint SHA `4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c`. EMA Stream B parameter-name and tensor digest `83dca410cd3ee1f783b6df53104f617702ecb5113169e9969b4918ab7d92b6f3` matched both paths. The 6,888-parameter head has 64 hidden units, residual clip 8, bag centering and training prior clearing probability .5. The gate multiplies the context score before clipping. Its median was .9685 at bag summaries .5. Zero and one gave .9831 and .9282.

**Physical logits tied** and all bag summaries .5. All 1,232 swap destinations had both kinds of rivals, 1,064 catalogue answers and 168 generated. The last column averages catalogue minus generated logits within the answer formula, independent of which row is correct. The first three columns give the AUROC against the indicated rivals. “Source” is the generated bit with its two rival comparisons. “Route” includes analog, BRICS, other-route count and seed similarity.

| Context available | All | Same source | Opposite source | Catalogue gap |
| --- | ---: | ---: | ---: | ---: |
| None | .5000 | .5000 | .5000 | .0000 |
| Source only | .6569 | .5000 | .8636 | +.1145 |
| Route only | .4447 | .5255 | .3546 | −.2447 |
| Source and route, priors cleared | .6730 | .5252 | .8681 | +.9710 |
| Cleared, records rotated within source and formula | .6504 | .5001 | .8478 | +.9710 |
| Priors only | .8044 | .7359 | .8852 | +.7586 |
| Full | .8110 | .7597 | .8786 | +1.3673 |
| Full, records rotated within source and formula | .6240 | .4967 | .7850 | +1.3673 |

The route-only prediction failed in sign at .5. The catalogue logit gap contains a +1.1012 source × route interaction beyond additive singleton effects. Changing all five summary values from 0 to 1 moved the cleared catalogue gap from +1.8745 to +.4180, while cleared AUROC ranged .6737 to .6595. A source-only effect can almost saturate the pair ordering even with a small logit gap when physics ties. Averaging AUROC effects over all insertion orders attributed +.08858 to source, −.00810 to routes and +.23053 to priors relative to .5. These are interventions on a fitted network with feature correlations and nonlinear interactions.

At .5 the cleared change against neutral was +.02521 [.01934,.03154] within source and +.36806 [.35019,.38523] across sources. The same comparison against source alone was +.02521 [.01934,.03154] and +.00442 [−.00464,.01338]. Whole-record rotation removed .02511 [.01712,.03319] within source. Intervals use 2,048 paired bootstrap draws of formulas, marginal and conditional on the roster. On the swapped destinations, cleared discrimination among catalogue rivals was exactly .5. Among generated rivals it was .6849. Across all retained development cases within-source counts were 2,526 catalogue and 423 generated. With tied physics, adding priors gained .29899 [.28993,.30812] within catalogue and .00476 [−.01029,.02126] within generated. The context-free physical network remains outside this contrast.

Individual knockouts on the swap destinations make the distinction sharper. Removing seed similarity from cleared context cost .3191 against the opposite source and .0004 within. Removing BRICS cost .0004 across and .0200 within. Removing only same-formula relative columns cost .3153 across and .0005 within. Removing absolute context columns cost −.0011 across and .0053 within. With full priors, removing synonym counts cost .1235 within and .0283 across. Removing literature counts cost −.0005 and −.0008. Removing the explicit source flag cost .2283 overall when priors were cleared and .0017 overall with priors, yet shifted the full catalogue gap by .8860. NP likeness was identically zero. These effects can overlap.

### 2026-12-11 · Real spectra on four pairs

36596 used 249.85 CPU-s, 3.64 GiB resident, 3.00 GB anonymous, zero GPU. Of 48 eligible single-scan formulas the first four cost 245.13 CPU-s, reaching the registered sample limit. All four answers were catalogue, all 128 candidates per owner retained. Every native intact or cleared score on these eight acquisitions was reconstructed bitwise. Gate medians were .9953 original and .9966 on the swaps. This small CPU subset is unusually easy. Even swapped physical preference was .7520 against .5450 over the complete historical swaps.

| Input | Same-formula AUROC | Within catalogue | Against generated | Catalogue gap |
| --- | ---: | ---: | ---: | ---: |
| Original, physical | .9783 | .9725 | .9883 | +.0011 |
| Original, cleared | .9783 | .9725 | .9883 | +1.2511 |
| Original, full | .9823 | .9716 | .9961 | +1.0970 |
| Swap, physical | .7520 | .7546 | .7621 | +.1736 |
| Swap, source only | .8504 | .7546 | .9673 | +1.1167 |
| Swap, route only | .8012 | .7546 | .8626 | +.5071 |
| Swap, cleared | .8465 | .7546 | .9539 | +1.7381 |
| Swap, cleared and rotated | .8445 | .7546 | .9528 | +1.7415 |
| Swap, catalogue priors restored | .9508 | .9109 | 1.0000 | +1.3202 |

The .09449 swap gain [.03937,.16929] over physical came entirely from cross-source preference. Clearing still added +1.5645 [1.3849,1.7440] to mean catalogue logit advantage. Rotation changed it by .0034. Real original priors raised the within-catalogue mean answer margin from 3.0266 to 4.8599, with a small rank loss of .00084 [−.01190,+.00937], contrary to the predicted gain in discrimination. Four formula clusters cannot support population inference. No fraction of the historical .623 is identified by this subset. The off-policy restored swap exposes how much confounding the recorded prior mask already prevented.

### 2026-12-11 · Mechanism prediction

The large non-additivity and negative route-only effect warrant a closer look at actual fitted weights. On every mixed candidate formula in the 1,232 destination slates, use no target identities. Decompose the score at tied physics into direct contributions of each RMS-normalized input at its observed nonlinear activation. Split the first-layer bias and each weighted input through the observed GELU factor Φ(z), apply the output weights and bias, gate and common tanh multiplier, and check reconstruction. These additive accounting identities at a fixed activation need not equal knockout effects. Predict explicit source and relative seed columns dominate the cleared catalogue logit gap.

Independently assign each candidate in turn a physical advantage of 0, .125, .25, .5, 1, 2, and 4 over all other candidates. At each level ask how often a generated candidate outranks a catalogue rival, and conversely, and how often both directions are correct. Keep bag summaries .5 and recompute the ten physical stats. Under the tied-loser construction, winner and same-formula rival states apply to every prospective winner of the same formula by permutation symmetry. Share their computation, require score differences to match literal full-head calls on small fixtures. Predict at .5 that generated winners have at least .25 lower ordering accuracy than catalogue winners under clearing. A failure would distinguish high context bias at exact ties from bias that survives spectral separation. This control has synthetic logits throughout. Expect 8–25 CPU-s at two CPUs, 3G and 55s for repeated comparisons on one verified pass, ~4 CPU-s minimum import plus hashes and a read of every mixed formula. Forecast 1.2–1.9 GiB resident (.85 GiB minimum). Extra synthetic checks ~4–8 CPU-s and <1 GiB resident.

### 2026-12-11 · The same physical advantage produces asymmetric decisions

36652 on the pinned tree and 36658 on main passed all five tests. Every promoted-rival contrast on the tiny test slates agreed with direct calls through the complete head. 36654 ran [the fitted path calculation](../../scripts/v33/context_weights_paths.py) in 10.98 CPU-s, 1.19 GiB resident, .78 GB anonymous. Among 1,232 destination lists there were 1,353 mixed formula occurrences with 4,611,900 opposing pairs. Average pairs equally per occurrence, then occurrences equally. This weights all mixed formulas, unlike grading the answer formula above. No answer positions in this diagnostic.

Each pair is considered twice. Promote one candidate over every other candidate by the specified physical logit margin and ask whether it outranks the rival. Then promote the rival. The first two columns count ties half. “Both” requires strictly correct order in both directions on the same pair. The scores include recalculation of physical gaps, ranks, entropies and the context gate.

| Physical advantage | Generated wins, cleared | Catalogue wins, cleared | Both, cleared | Both, source flag alone | Both, full |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | .02867 | .97133 | .00000 | .00000 | .00000 |
| .125 | .05514 | .97734 | .03249 | .98004 | .06109 |
| .25 | .06209 | .97808 | .04018 | .98004 | .10151 |
| .5 | .14259 | .97870 | .12129 | 1.00000 | .20699 |
| 1 | .58919 | .98356 | .57275 | 1.00000 | .38991 |
| 2 | 1.00000 | .99959 | .99959 | 1.00000 | .71515 |
| 4 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | .98564 |

At tied logits the direct paths below account for the mean catalogue-minus-generated score gap in the cleared model. The observed gate, RMS scale, GELU factors and residual limiter all enter the calculation. The common centering term cancels. The largest absolute reconstruction error on any candidate was 1.19e−6. Although the physical summaries are identical within each formula, their contextual projection varies by candidate because learned nonlinearities and normalization depend on the complete input.

| Active input | Raw | Relative to all | Relative to same formula | Sum |
| --- | ---: | ---: | ---: | ---: |
| Generated flag | +.4120 | +.3634 | +.3712 | +1.1466 |
| Analog | −.0206 | +.0564 | +.0040 | +.0398 |
| BRICS | −.1667 | −.0638 | +.0091 | −.2215 |
| Other | +.0535 | −.0050 | −.0074 | +.0411 |
| Seed similarity | +.1043 | +.3017 | +.2900 | +.6960 |
| Context inputs | +.3825 | +.6527 | +.6669 | +1.7021 |

The physical summary paths contributed −.7625 and biases +.0242, net +.9637. With source alone the direct source path was +.7027, offset by −.5720 through physical summaries and −.0077 through biases for a net +.1230. With the full context, the net gap was +1.3772. The largest direct paths were source +.8384, synonyms +.5385, CID count +.4558 and seed similarity +.3261. Patents and BRICS contributed −.1667 and −.2669. Literature contributed +.0673. This arithmetic is local to each activation. Zeroing a column recomputes the normalization and activation factors and therefore measures a different intervention.

The generated flag can almost perfectly segregate sources under ties yet has little power against an explicit physical margin on its own. Adding generation-route evidence enables a much stronger source preference, particularly through comparative seed similarity. A useful next intervention would normalize the conditional ranking head within each source and estimate source odds separately from acquisition-level evidence. Preserve the route evidence that distinguishes generated candidates. Challenge a new gate on both the real spectra and the symmetric promotion grid, keeping training, candidates and physical scores matched. The current intervention does not establish how often true physical margins lie on this grid or how a replacement would score.

### Reproduction

From main with the 15e36b13b checkout present, run only the commands corresponding to a needed aggregate. The two CPU scripts verify the development and checkpoint hashes before scoring. No prediction files are created.

```bash
P="$PWD/.worktrees/v33-attribution"
pinned=(env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 CASMI_SRC="$P/src" PYTHONPATH="$P:$P/src:$PWD:$PWD/tests" "$PWD/.venv/bin/python")
scripts/host/cpujob --mem 3G --threads 2 --name ctx-weights-tied --time-limit 58s -- "${pinned[@]}" scripts/v33/context_weights.py tied
scripts/host/cpujob --mem 6G --threads 4 --name ctx-weights-live --time-limit 275s -- "${pinned[@]}" scripts/v33/context_weights.py live
scripts/host/cpujob --mem 3G --threads 2 --name ctx-weights-paths --time-limit 55s -- "${pinned[@]}" scripts/v33/context_weights_paths.py
```

The fits and selected rosters remain untouched. The paired CPU prefix length depends on first-four compute. Check its reported size before comparing repeated means.
