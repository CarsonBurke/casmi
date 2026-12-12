---
date: 2026-12-12
line: discovery
arm: unified-opportunity
status: completed
result: "38378 1,470 TRAIN supplied formulas. At illustrative 15% missing, RR regret gains .005666 [.002782,.008550] family and .003533 [.001379,.005688] held libraries over DB. No resolved gain at 2.47%, or over status supervision."
topics: generation, writer, inverse, training-recipe, eval-protocol, dev-panels
code: scripts/discovery/unified_opportunity*.py
scratch: data/tmp/discovery_unified_writer_20261212/
---

## 2026-12-12 · Train a single choice head on realizable exchanges

Search for winner source displacement found [the earlier issued lists](2026-11-19_legacy_issued-list-ranking-budget-and-reader.md), where apparent gains failed source transfer. [38331 and 38337](2026-12-12_discovery_unified-conditional.md) isolated 37 possible firsts on actual indexed misses and 440 at risk on controls. Fixed conditional logits protected all 440 while winning none. Relative leader strength AUROC was .774 on those opportunities versus .564 for absent vs present. This motivates [the exchange objective](../ideas/winner-rank-regret.md). All aggregate measurements have already been inspected. This is adaptive head development on one frozen spectrum network with **no promotion or independent score inference**.

**Data and design.** Reconstruct 38295 rot_pair and its signed DB prices and answer witnesses on all 1,470 TRAIN queries with a supplied formula. Recover every 38298 raw order credit and previously verified overlap. Retain empty menus and all 446 missed and 1,024 hashed represented owners. Condition the assignment of source odds on one network's own score lists, using per-source peak energy, peak conditional log probability, runner gap, entropy, log support count, plus cross-route verified repeated proposal fraction. No second model, library identity, family, labels or answer frequency as features. Keep the within-source log-softmax, ranking and exact drawing deduplication. One learned linear residual to the fixed log prior odds, with one unit Gaussian quadratic penalty on each coefficient including intercept. Center and scale features on the head's fit complement only. Fit at each exogenous scenario p from 38331, .15 illustrative and 446/18038 TRAIN. Weight each training owner from its own training stratum only to recover p. Apply every head to every relevant held query, no overrides.

**Objectives.** The control learns missing status by weighted cross entropy. The new head learns the sign of each change to RR@25. With fixed within-route orders, swapping adjacent DB rank i with new rank j affects positions r = i+j−1 and r+1. If neither earlier prefix is correct, its absolute reward is d(r) = RR25(r)−RR25(r+1) whenever exactly one of those two items is correct. Otherwise zero. This counts every potentially decisive cell once, including jumps at the paid boundary. Weight each logistic choice between the two conditional log scores by d(r) times the owner weight. This is a convex surrogate for exact regret. No gradient comes from absent answers outside the offered lists. No utility by fiat for status accuracy. Stable within-route ranking for training. Preserve tie-corrected RR and rank-25 credits for the grade.

**Exclusion.** Five deterministic family groups by cryptographic owner-family hash, one fold held at a time. Separately hold every exact acquisition-library set in turn, excluding any head-training owner sharing any of its libraries or any family with the receivers in that group. Keep libraries from signed authorized physical scans only. If an entire source stratum disappears in a complement, use the fixed prior there and report it. No trainable parameters, balancing or standardization cross receiver boundaries. The frozen spectral parent excludes every one of the 1,470 families but was not trained with a library embargo. Whole-library transfer here probes only the new head.

**Predictions.** Five-fold regret vs DB −.0003 at TRAIN frequency and +.0035 at .15, with 3 new and 1 lost first at .15. Status training changes +.0007 versus DB at .15, transfer regret gives −.001 at .15. I expect uncertainty to dominate the difference. Compare both heads vs DB and conditional, and regret vs status, on both axes at both priors using 4,096 paired family resamples, simultaneous RR intervals across all 20 comparisons conditional on fixed fits. Report member and missing changes, firsts and top-25. Do not select any treatment by results.

**Resources.** CPU only via cpujob. Tests 1 CPU 3 GiB 32s, forecast 3–8 CPU-s ≤.0023 CPU-h and 1.1 GiB RSS vs 1.7s/.46 GiB imports. Grade plus low-dimensional convex optimization 2 CPUs 5 GiB 62s, forecast 6–22 CPU-s ≤.0062 CPU-h, peak RSS 2.25 GiB and 1.15 GiB anonymous vs 3.6s and 1.72/.48 GiB known signed I/O and family reductions from 38337. Share the physical projection across all refits, keep only compact held decisions, fit parameters, eligibility and aggregate grade. No changes to any upstream logits, role or publication.

### 2026-12-12 · 38372 and 38378

[Five tests](../../tests/test_discovery_unified_opportunity.py) passed under 38372 (.45 GiB sampled anonymous). They compare the [regret implementation](../../scripts/discovery/unified_opportunity.py) against literal reward differences for all 20 placements including missing or doubly offered answers on short menus. They include a rank-25 loss of .04, an empty menu, purging all libraries and siblings, changing receiver labels without changing any fitted coefficients, and a source-balanced sample where missing answers never appear. In the last case status supervision is indifferent and regret learns to suppress unproductive offers.

38378 [judgement](../../scripts/discovery/unified_opportunity_grade.py), [aggregate](../../data/tmp/discovery_unified_writer_20261212/opportunity.json) `661b2cc227e28f01b013e2033c24ee5ba5be19307c015ed87c3448b87c592d79`, [decisions](../../data/tmp/discovery_unified_writer_20261212/opportunity.npz) `b18f1daee8e971b43b67db99d20a371627f95f82162f8c7286690c672fed2f7f`. Process 5.62 CPU-s, 1.770 GiB RSS, .505 GiB sampled anonymous. The file's scores axes in physical order are owner, **population then illustrative**, family then library, DB then fixed then status then regret, RR@25 then first then paid. The JSON object's alphabetical key order does not specify physical order. Features, head shifts including prior odds, exact training and receiver indices, fit-only standardization and learned coefficients are retained. All raw per-owner counts and fixed-prior stratum scores replayed. One learned decision had an expected-credit tie. There were 22,758 decisive crossings on 1,043 owners, 3,009 with the novel candidate preferred. The 427 remaining owners still contribute to missing-status supervision and the full evaluation.

| Missing frequency | Head holdout | Regret − DB | Regret − fixed | Regret − status | Status − DB |
|---|---|---:|---:|---:|---:|
| 2.47% | Family | +.000280 [−.000168,.000728] | +.000557 [−.000256,.001369] | −.000019 [−.000254,.000216] | +.000299 [−.000188,.000786] |
| 2.47% | Library | +.000030 [−.000447,.000508] | +.000307 [−.000472,.001086] | −.000190 [−.000536,.000156] | +.000220 [−.000253,.000694] |
| 15% | Family | +.005666 [.002782,.008550] | +.004022 [.001832,.006211] | +.000332 [−.000882,.001546] | +.005334 [.002128,.008540] |
| 15% | Library | +.003533 [.001379,.005688] | +.001889 [.000137,.003641] | −.000804 [−.003049,.001441] | +.004337 [.000992,.007682] |

All intervals simultaneous at 95% over the 20 RR@25 contrasts including the four status-minus-fixed comparisons retained in the aggregate. Applying the sampled change to 38232 anchors the TRAIN estimate at .541630 for the family regret arm and .541380 for its library variant. The analogous illustrative estimates add the changes to .471813. The aggregate's weighted means are directly measured on the sampled 1,470 and its 1,024 indexed owners were slightly easier than the full 17,592.

| Head | Holdout | 1,024 indexed RR | 446 missing RR | New firsts | Lost firsts | New paid | Lost paid |
|---|---|---:|---:|---:|---:|---:|---:|
| Regret at 2.47% | Family | .55920 | .02380 | 0 | 0 | 72 | 3 |
| Regret at 2.47% | Library | .55914 | .01611 | 0 | 0 | 63 | 4 |
| Status at 2.47% | Family | .55917 | .02562 | 1 | 0 | 74 | 5 |
| Status at 2.47% | Library | .55914 | .02387 | 0 | 0 | 70 | 5 |
| Regret at 15% | Family | .55786 | .04715 | 3 | 0 | 111 | 11 |
| Regret at 15% | Library | .55768 | .03395 | 0 | 0 | 105 | 12 |
| Status at 15% | Family | .55632 | .05366 | 4 | 0 | 121 | 22 |
| Status at 15% | Library | .55530 | .05279 | 4 | 0 | 120 | 25 |

The regret head protected more already-correct answers at the cost of some reach inside the first 25. None of the four comparisons resolves an advantage of regret over status. My forecast underestimated the simple status learner, particularly on transfer. Never infer the prevalence of test misses from these two externally specified scenarios.

**Mechanism.** At .15, across the five family fits the mean standardized coefficients of DB peak and generated peak were −1.468 and +1.125 for status, −1.279 and +1.115 for regret. Residual intercepts were −.122 vs −.735 and repeated-offer fraction +.023 vs −.566. These are conditional on the other ten features, many of which correlate. The greater suppression on regret was strongest on transfer. Of 16 held library signatures, Enveda alone comprised 1,143 recipients, leaving just 275 training owners (73 missing) after library and family exclusion. Regret weights on the two peaks there contracted to −.240 and +.247 while status weights were −1.220 and +.821. The smallest complement comprised seven indexed and four missing owners. No fallback fired. All Enveda and GNPS aliases were excluded jointly by those two library families, other labels lowercased. This is evidence that the opportunity signal is sparse on transfer. The new objective still assumes that a fixed rank order within each source should survive. Altering that order would require a more expressive decision function and newly issued comparisons.

Reproduce with `scripts/host/cpujob --mem 5G --threads 2 --time-limit 62s --name opportunity-choice -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.unified_opportunity_grade` at an unpublished destination. No new inverse checkpoint or score against unmeasured competition queries was produced. The cumulative development bias from earlier passes through the same 1,470 is outside the conditional intervals.
