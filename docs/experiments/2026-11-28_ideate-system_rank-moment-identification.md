---
date: 2026-11-28
line: ideate-system
arm: rank-moment-identification
status: completed
result: 'Historical W1 MRR .484 and hit@1 .417 imply sharp issued R@25 interval [.551,1.000]. Archived .510 interval [.77374,1.000], actual .89818. A hypothetical uniform tail reorder identifies reach in expectation but has 41.4% power against exact .62 for +.05 at n=133, or 23.9% against independent probe.'
topics: board-probes, eval-protocol, decision-layer-2q
---

## 2026-11-28 · Prediction before calculating rank moment bounds

Use the archived .484 W1 total and its .417 top1 public probe, plus complete .510 and W1 issued validation RR tapes. On each pair of known means, solve the exact 26-state linear program allowing an arbitrary distribution of rank 1..25 and miss. Calculate feasible Top25 support, perfect order on issued keys and rank loss headroom. Do not constrain unobserved ranks to follow the dev profile. Compare historical W1 observed .62 inferred support as a transferred-rank-shape scenario. The exercise holds MRR and hit@1 constant, without identifying why keys are absent from an issued list.

For a hypothetical diagnostic preserving rank one and uniformly permuting ranks 2–25 once per owner from a frozen list, derivation of expected score is head credit plus tail reach times mean reciprocal rank across slots 2–25. Assume full 25 keyed slots or equivalent unscored vacancies with known handling. Compare original full MRR, opposite tail order and uniform tail order as linear reward vectors. Compute conditional randomization noise for a fixed 133-owner roster and population sampling SD separately. Evaluate a .05 difference in support under nominal .62 and .67 scenarios using a one-sided normal power calculation against both the .62 expected score and an independent equally noisy assay. No actual competition run, score probe, or assessment of submission authorization.

Predict moment width ≥.20 on the archived .510 validation outcomes (P=.65), conditional randomization SD above .03 for reach near .62 (P=.80), and lack of 80% power for a .05 difference at n=133 (P=.90). Kill the hypothetical one-shot diagnostic as a .05-resolution selector if even the single-exact-baseline power falls short. It can still distinguish very different accounts of the same public level if permitted and justified separately. This is instrument design, not a forecast of a score gain.

Floor one small outcome projection and several 26-variable linear programs. Forecast 1–5 CPU-s and <.4 GiB process RSS. Zero fits/GPU and H2 sealed.

## 2026-11-28 · Identification and measurement cost

| Frozen scope | Known MRR / hit@1 | Sharp R@25 interval | Observed R@25 on available labels | Perfect issued-key order headroom allowed by moments |
| --- | ---: | ---: | ---: | ---: |
| Archived W1 | .57237 / .47891 | [.66584,1.00000] | .76473 | [.09347,.42763] |
| Archived .510 | .66360 / .55345 | [.77374,1.00000] | .89818 | [.11014,.33640] |
| Public old W1 | .484 / .417 | [.55100,1.00000] | — | [.06700,.51600] |

Ranks beyond 25 and unsupported truths are both the miss state. The minimum support follows from allocating every non-first credit at rank two. The maximum allocates all remaining mass among appropriate lower ranks. For public old W1, support missing from the list can therefore contribute any amount from zero to .449 headroom under the same observed totals. The historical .62 estimate relies on the transferred mean RR of a supported non-first truth. It supplies a narrower scenario with +.136 ordering and .380 missing support under that assumption. The range says nothing about what is already on a wider slate.

Reverse tail ordering with unchanged head can produce any expected score from .42236 to .66482 consistent with the two public moments. It does not by itself supply a rank-shape-invariant coverage statistic. Uniformly order the 24 tail slots and keep the head. The expected reciprocal reward for a tail truth is the mean of the reciprocals from 2 to 25, **.117332**. If the two scalar scores use identical owners and the original hit@1 is known, subtract head credit and divide by .117332 to estimate the tail reach. Add head reach back to get Top25. This argument requires a genuine randomized order of all 24 distinct slots with specified treatment of vacancies.

On the two fixed-set sensitivity points .62 and .67 reach, conditional randomization standard deviations of the reach estimate are .03566 and .03981. Including population sampling gives .05517 and .05699. Conditional one-sided normal power for .05 separation is .414 against the exact .62 null and .239 against an independent equally noisy .62 assay. These optimistic conditional powers reject the single-probe .05-resolution hypothesis. The exact-snapshot range is nevertheless large enough that broad hypotheses can differ substantially. There is no new public measurement or submission recommendation.

All three forecasts held. Brier .058 for this cycle. The analytic tape read took .45 CPU-s and .142 GiB RSS. [Historical assumptions and masks](2026-11-20_kaggle_board-probes-for-the-hidden-population-cpu-only.md) · [Code](../../data/tmp/ideate_system_20261128/rank_moments.py) · [Receipt](../../data/tmp/ideate_system_20261128/rank_moments.json)

Failure locus: budget. A single randomized tail order identifies a useful independent moment in expectation but cannot resolve a .05 support difference at the nominal 133 public owners with acceptable power.
