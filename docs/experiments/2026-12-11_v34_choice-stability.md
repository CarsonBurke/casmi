---
date: 2026-12-11
line: v34
arm: choice-stability
status: completed
result: Strictly defeated rivals can reverse 222/843 least-squares top pairs, 57 with Bradley–Terry and zero with strict blocks. On 845 Direct owners strict_bt RR25 .41465 vs .41583, paired Δ−.00119 [−.00628,+.00374].
topics: shortlist, likelihood-q, eval-protocol
code: scripts/v34/choice_stability.py
scratch: data/tmp/v34_choice_stability_20261211/
---

## 2026-12-11: choice-stability (v34)

### 2026-12-11 · Freeze the intervention before new reads

The [signed geometry](2026-12-11_v34_calibration-geometry.md) archive 36873 has 49 of 1,639 scans with at least one direct loss by the conditional least-squares leader, and 1,565 with some numerical drift after changing the support. [Strict overrides](2026-12-11_v33_physical-transfer.md) harmed mixed RR25 on selected cross-source duels. A records search for Bradley or Condorcet found no study of the [stability requirement](../ideas/stable-choice.md). Measure whether plainly defeated options can decide between contenders. Make the same physical evidence yield an order provably immune to such removals.

For signed conditional margins D(i,j) on every pair, positive for i, compute the published [least-squares](2026-12-11_v34_slate-model.md) row mean. The second rule fits Bradley–Terry to every soft label sigmoid(D(i,j)) with equal weights. Its gradient equation equates each expected win total with the fitted total. Comparing two fitted totals including self at 1/2 is strictly monotone in their fitted utilities on a complete slate. Therefore ordering expected wins gives the exact ranking without iteration. Use log odds of average wins excluding self for numerical stability. Retain exact ties. No temperature tuning.

For strict_bt split at every cut where every candidate above defeats every one below. These cuts are nested. Sorting by total wins with half credit for ties places any such prefix first. A length-k prefix has k(k−1)/2 total internal wins, so equality to k(k−1)/2 + k(n−k) proves the cut. Apply the same probability rule only inside each remaining block. Distinct blocks retain their strict order. Deleting any subset of the defeated tail of any cut preserves all cuts and internal evidence within the retained prefix. This does not ensure immunity to removal within a cycle. The model emits ordinal scores with ties for this arm.

Read signed transfer inputs only first, scoring every [archived](2026-12-11_v33_issue-physical.md) scan once via the calibration geometry helper and matching all 9,212 prior direct votes. Repeat on the full signed [845-owner projection](2026-12-11_v34_slate-inputs.md) by averaging edges over acquisitions first, including global contributions from empty scans. This order of operations reproduces the published conditional least-squares scores. Verify parity, slot identity, coverage and signs. No labels, formula constraints, priors, channel identity or incumbent Direct scores enter the issuers. No protected data, GPU, promotion or submission.

Primary counterfactual starts with the unique least-squares top two. Find their smallest enclosing strict prefix above. Of *all* subsets of the remaining tail, count cases where some deletion strictly reverses the two retained candidates. For least squares and probability pooling the comparison numerator is additive over opponents. Remove the largest same-sign contributions first to certify the smallest number needed. Exclude ties and changes within 1e−10 summed-margin or summed-probability units for this certificate. Strict pooling has zero reversals by construction. Also measure the weaker condition that just both leaders beat a removable candidate, direct contradictions, unique winner disagreements, and late restriction to the least-squares top eight with cutoff ties. Report same-formula top pairs separately where available. These diagnostics concern support sensitivity, independent of correctness.

Predict at least 10 reversible least-squares top pairs under the strict cut on 845 owners, fewer for probability pooling, positive counts of conflicting leaders, and less than .01 absolute weighted RR25 difference for strict_bt versus least squares. Issue bt and strict_bt for the [separate judge](2026-12-11_v34_slate-judge.md) on all 34,615 positions, conditional as the main control, raw and Direct secondary, fixed .85/.15 mixture, all misses, paired family resampling. The reused development roster gives no estimate of blind performance.

Use cpujob, two CPUs, 2G, 31s per read and 0 GPU-s. Tiny exhaustive fixtures cost ~.5 CPU-s/.15 GiB minimum, 1–5 CPU-s/.4 GiB expected. Archive minimum one 46 MB read, 33,166 edges and one sort per scan ~1 CPU-s/.15 GiB from 36873, estimate 2–7 CPU-s/.4 GiB. Full path one signed conditional edge read (~15 MB), indexed acquisition means, validation and ranking ~.7 CPU-s/.15 GiB minimum, estimate 1–6 CPU-s/.45 GiB. Each <.002 CPU-h. Record timing and retain aggregate diagnostics, two candidate vectors and receipt.

### 2026-12-11 · Signed decisions without answers

36985 passed [five fixtures](../../tests/test_v34_choice_stability.py), including numerical Bradley–Terry fitting, an explicit counterexample, cycles, permutations, exhaustive removal and interleaved acquisitions, in .28 s of pytest. [36987](../../data/tmp/v34_choice_stability_20261211/archive/receipt.json) reproduced every arm on all 9,212 old votes exactly. Among 1,639 distinct scans and 33,166 unordered comparisons, a unique leader lost at least one direct comparison 49, 16 and 2 times under least squares, Bradley–Terry and strict_bt. 1,582 of 1,606 unique top pairs had a strict tail. Some subset reverses 89 least-squares and 24 probability comparisons, including 35 and 15 single deletions. Cost 1.28 CPU-s, .166 GiB peak RSS, .092 GiB anonymous.

[36988](../../data/tmp/v34_choice_stability_20261211/model/receipt.json) used only the [signed physical model](../../data/tmp/v34_slate_20261211/model/receipt.json) 0f796d60 and projection 7bf65f43. The [issuer](../../scripts/v34/choice_stability_issue.py) aggregated 1,681,201 acquisition edges to 691,871 fixed comparisons and matched every conditional control within 7.11e−15. It issued [both vectors](../../data/tmp/v34_choice_stability_20261211/model/scores.npz) bc171115 on all 34,615 slots under receipt 2867897c. Family, truth and exposure were unavailable to the issuer. Cost .54 CPU-s, .077 GiB peak RSS, .033 GiB anonymous. Sharing the calibrated edge tape avoided a second physical pass.

| Event | Least squares | Bradley–Terry | Strict blocks with Bradley–Terry |
|---|---:|---:|---:|
| Unique leader loses a direct comparison | 75 | 33 | 9 |
| Unique leader differs from least squares | 0 | 55 | 70 |
| Direct pair reversed in final order | 11,752 | 6,601 | 4,312 |
| Leader changes on late restriction to top eight | 55 | 16 | 0 |
| Removable strict tail reverses top pair | 222 | 57 | 0 guaranteed |
| One strict-tail deletion suffices | 14 | 7 | 0 guaranteed |
| Same-formula top pair reversible by strict tail | 211 | 49 | 0 guaranteed |

834 of 845 owners have a candidate defeating every rival. Each method ties twice for first. All 843 unique least-squares top pairs have a strict tail, 804 share a formula and 62 contradict their direct edge. Restricting to both leaders defeating a removable candidate, instead of requiring a whole dominant prefix, gives 223 and 58 possible reversals for the first two methods. The strict guarantee applies only to a whole prefix. The algorithm rechecked every discovered minimal deletion against a fresh ranking. The least-squares witnesses required 3,834 deletions in aggregate across 222 reversible slates. These are worst cases over subsets, not a frequency under deployment. Even a consistent winner can be wrong. Keep the independent [grade](2026-12-11_v34_slate-judge.md) separate.

### 2026-12-11 · Independent whole-roster grade

[37006](../../data/tmp/v34_slate_judge_20261211/physical.json) graded the frozen candidates with 8,192 common resamples of 581 families. The full-support mixture of 607 members and 238 masked cases gave RR25 .393795 for raw, .415834 for conditional least squares, .414414 for Bradley–Terry and .414648 for strict_bt. Relative to conditional the latter two have paired changes −.001420 [−.006388,+.003063] and −.001186 [−.006276,+.003743]. The simultaneous 95% interval over the judge's menu for strict_bt against conditional was [−.009732,+.007360]. Its gain over raw was +.020853 [+ .007653,+.035743] with simultaneous interval [−.002849,+.044556]. The historical Direct baseline at .787209 remains much stronger.

With strict exposure constraints only 15,027 slots can move, 247 owners have every slot eligible and 466 have none. The same strict_bt contrast is −.001140 [−.004383,+.001614] on the full denominator, retaining Direct scores on excluded slots. Reused development answers and upstream exposure limit inference. 37011 passed six tests in .22 s of pytest, adding exhaustive checks of every strict cut in all 729 four-way tournaments with ties.

Do not switch ranking rules for score gain on this evidence. The direct comparisons themselves miss strong alternatives. A consistent ranking can faithfully reproduce those errors. Compute decisions on a fixed support before late filtering and keep strict blocks as a diagnostic for the effect of the opponent pool. The ordinal strict_bt scores and Bradley–Terry expected-win statistic carry no calibrated additive log-odds interpretation.
