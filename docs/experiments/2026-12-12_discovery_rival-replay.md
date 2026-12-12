---
date: 2026-12-12
line: discovery
arm: rival-replay
status: completed
result: "38364 TRAIN supplied inventory 18,038. Replay .560745 vs .561678, Δ−.000933 simultaneous 95% [−.005828,+.003962]. Matched both 57 vs 45 of 169, full-list double firsts unchanged 20."
topics: training-recipe, inverse, retrieval-recall, eval-protocol
code: src/casmi/inverse/replay_rivals.py, tests/test_inverse_replay_rivals.py
---

## 2026-12-12 · Revisit real mistakes of one changing model

[38114](2026-12-11_discovery_isomer-hard-grade.md) found a −.09239 loss overweighting structurally similar rivals, including damage on distant competitors. [38232](2026-12-11_discovery_rotation-grade.md) gained .00979 as 24 original batches introduced more distinct competitors. [38318 and 38328](2026-12-12_discovery_risk.md) found a large gradient distortion and a −.01387 loss amplifying sparsely observed alternatives. Search for dynamic mining and catalogue replay did not reveal this online denominator design on the TRAIN split.

The [proposal](../ideas/rival-replay.md) stores one current strongest alternative per training owner across an online tournament. At every appearance compare its current score to all new draws, repeated draws and one uniformly selected historical residual. Keep only addresses for the next encounter. Preserve the 32-way packet and all 24 original epochs. Repeated draw addresses are seen exactly once in that step, even if they are the stored winner. Account for the full measured set as before.

Given each owner's prior history, partition the unmeasured candidates into previously unseen addresses, old addresses in the current packet, a surviving winner outside that packet, and the old remainder. Charge old packet entries and a surviving winner individually, expand fresh draws to the previously unseen population, and expand one uniformly sampled old entry to the remainder count. On a uniform rotating permutation this estimates total mass conditional on the past and the repeated overlap. The log and softmax gradients still carry sampling bias. Population recovery from the signed log weights is rounded to integer. Keep the fit roles isolated, inactive tail rows write only to separate scratch, no stale energies enter the loss, no memory enters inference.

Predict paired replay .548 vs .54135 supplied-formula TRAIN RR@25 on all 18,038, +.011 on lists ≥10k, nearest ≥.80 win .595, 53 of 169 matched double wins. The transfer question concerns active hard competitors on the same fixed candidate universe. All 446 misses retained. Predecessor scores are exposed and adaptive. Use the lead's common simultaneous family comparisons. No protected grade or leaderboard claim.

Cost via lead's profile, no GPU launch here. Forecast .72s warm per pass vs .545s for risk, under 19 GPU-s per full 1,680-step model plus shared startup. Two new projections per live owner cost at least one present draw block per 16 historical comparisons, roughly 23% extra candidate projection count before bit and model sharing. Additional persistent history ≤.22 GiB over 70,902 owners with one scratch row per batch slot, ~14.5 GiB allocated device and ~2.7 GiB worker RSS vs 13 GiB and 1.4 GiB before shared setup. Fixtures via cpujob 1 CPU 3 GiB 32s, forecast 2–8 CPU-s .0023 CPU-h and .8 GiB peak RSS vs 1.5s/.4 GiB minimum.

### 2026-12-12 · Treatment registration and historical diagnostic

38340 passed six fixtures, 1.20 pytest seconds and .35 GiB sampled anonymous. All 24 passes at widths 0, 1, 16, 31, 32, 33, 60, 64, 95, 112, 767, 768 and 12,505 respected total mass, individual addresses and per-owner history with repeated padding. A separate fixture enumerated all draws from the old residual. The [implementation](../../src/casmi/inverse/replay_rivals.py) has SHA-256 7a0a6d77ed24dc17ffaea062003c6792a97308c472e072abd55836d3274afa94. Each new model receives completely new state. The lead selected [38328 Tower](2026-12-12_discovery_tower.md) for the matched capacity. Relative to its .561678 I predict .56833 (+.00665), +.011 on 10k+, .584 nearest win at ≥.80 and 49 matched double wins. Forecast .95s warm per epoch, 24s per full replay, peak 15.8 GiB allocated against 18.62s/14.35 GiB of the Tower without memory.

Records search for ordered tournament found no exact historical exposure bounds. On [38231](2026-12-11_discovery_rotation-issue.md) reuse the [38318 diagnostic](2026-12-12_discovery_risk.md). Assume the checkpoint scores never change, a uniform permutation of the N non-targets with cyclic 32-way packets, only the target exact and a unique highest rival. Exclude tied maxima and singleton candidate sets from this survival argument. The network in actual training changes at every update. This diagnostic tests how much pressure the address mechanism can recover even under stationary ordering.

After b distinct prior observations the top rival is already in the tournament with probability b/N. It then receives unit mass. Otherwise f fresh alternatives meet the model and the probability this is the first discovery of that particular rival is f/N. Its weight then is w=(N-b)/f. If it was already known the mean estimated denominator equals the full one. Conditional on fresh discovery, the remaining total weight N-w has expected contribution equal to (N-w) times the mean remaining mass. The old and new strata are estimated separately and the old winner is charged exactly. For both cases bound the expected gradient from below by Jensen and above by dropping remaining rival mass. Average over the 24 steps. The same bounds squared within each conditioning event bound the second moment. Predict 3–8% of full strongest-rival gradient on paid queries of size ≥10,000 with upper second moment below .04. Predict >40% on the full unique-maximum panel. Compare to the same bounds with the old sampling scheme.

Use cpujob 1 CPU 3 GiB 31s for this historical fixed-tape read, 2–8 CPU-s (.0023 CPU-h), 1.3 GiB peak RSS vs 1.65s / 1.13 GiB as in 38318. Fixtures via cpujob 1 CPU 3 GiB 27s, expect 2–6 CPU-s (.0017 CPU-h), .9 GiB RSS vs 1.5s/.4 GiB. No new fits and no persistent intermediate.

### 2026-12-12 · 38354 and 38355, before the adaptive grade

38354 passed 4/4 fixtures in 2.14s and .44 GiB sampled anonymous including all 720 permutations of a six-rival inventory through repeated wraps. 38355 applied [stationary bounds](../../scripts/discovery/replay_bounds.py) to the same 38231 TRAIN row as 38318, 1.837 CPU-s, 1.149 GiB process RSS and .392 GiB sampled anonymous. Of 17,592 represented answers, seven were singletons. No exact ties for highest rival. Ratios below compare the sum of expected strongest-rival gradient to the sum of the corresponding exhaustive gradient. They are deterministic intervals at fixed energies.

| Set | Owners | First pass | Mean of 24 | Last pass | Mean second moment |
|---|---:|---:|---:|---:|---:|
| Indexed non-singletons | 17,585 | 10.93–12.67% | 31.98–57.73% | 45.67–87.56% | .04398–.12193 |
| All ≥10,000 | 2,809 | .920–.928% | 3.626–7.411% | 6.332–13.894% | .00496–.01514 |
| Paid ≥10,000 | 2,377 | .906–.913% | 3.623–6.557% | 6.339–12.202% | .00508–.01276 |
| Below 2,048 | 7,250 | 22.52–26.51% | 61.97–110.12% | 84.25–158.24% | .08755–.24059 |

The lower and upper bounds support both forecasts on paid wide lists. They do not settle whether all-owner pressure exceeds 40%. This proxy says replay has a second moment at most 5.1% of that for the [conditional correction](2026-12-12_discovery_risk.md) on paid wide lists, yet recovers at most 6.56% of the full strongest-rival gradient. At that width the model must find high-scoring rivals it has never seen before. At narrow widths the retained high scorer could instead receive excess pressure. The actual measurements include changing parameters, repeated partial observations and exact alternative positives, which the stress test intentionally fixes or omits.

### 2026-12-12 · 38350 training and active-replay parity

[38350](2026-12-12_discovery_adaptive-fit.md) completed replay in 20.543s summed device timers over all 1,680 updates, .8433s per warm epoch vs .7741s in 38315 (+8.94%). Final catalogue diagnostic .02788 versus .02959, measured retrieval .00797 versus .00812 and auxiliary bit BCE .04580 versus .04576. The distributed denominator terms changed, so direct catalogue training loss comparisons need care. The adaptive combination ended at .01547 catalogue and .03070 bit BCE under multiple changes. Both fitted models verified exactly 24 visits per training owner and no visits to padded scratch.

Add a separate parity fixture of the currently re-encoded champion and historical residual against individual graph scores and direct gradients, complementing the earlier state and census checks. Same CPU fixture envelope (1 CPU 3 GiB 32s, predicted 2–8 CPU-s, .8 GiB RSS vs 1.5s/.4 GiB imports).

38362 failed in the new test's hand-built input. The network normalizes candidate vectors in FP32 even when given double weights. Make the synthetic query FP32 to match the real input. No model source changes. Repeat within the same fixture budget.

38363 passed 7/7 tests in 1.25s and .35 GiB sampled anonymous, including active champion plus historical residual logits and every participating parameter's derivative against direct current-model scoring.

### 2026-12-12 · 38364 adaptive grade

[Independent grade](2026-12-12_discovery_adaptive-grade.md), verified SHA-256 `7c281b00b9a57b41fc7ced5066d4c9c1d3e2a8038f509707439d4dd49a660755`. Replay .560745 RR@25 versus .561678 on 18,038 repeated TRAIN controls with inventory supplied. Δ−.000933 simultaneous 95% [−.005828,+.003962]. First .437105 vs .438879, recall@25 .859131 vs .860849. The .56833 forecast overestimated replay and the projected +.00665 increment exceeds the interval. On ≥10,000 candidates replay lost .006245 [−.019843,+.007353]. The ≥.80 nearest win was .584787 versus .578973 [Δ−.031925,+.043553]. Matched assignments rose 132→133 of 169. Matched double decisions rose 45→57 (21 gains, 9 losses), +.07101 [−.00703,+.14904], yet double firsts in the full inventories remained 20. The larger adaptive combination .564441 versus Tower, +.002763 [−.003020,+.008547], changes other inputs and capacity too.

The direct replay comparison does not support selecting this treatment for overall score. A winner among previously sampled mistakes remains a small subset of the hard competitors on large catalogues. Wider discovery with [current-model mining](../ideas/self-mined-hard-negatives.md) is untested by the replay comparison. A score refresh over the entire fitting catalogue could expose those cases while preserving the candidate mixture through a separately estimated residual.
