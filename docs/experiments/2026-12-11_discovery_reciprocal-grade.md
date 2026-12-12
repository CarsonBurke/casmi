---
date: 2026-12-11
line: discovery
arm: reciprocal-grade
status: completed
result: "37807. Of 839 owners only 22 eligible pairs in 17 family components. Uniform V5 native assigned 21/22 correctly, both directions 13/22 vs 6/22 original. Local AUC .74311 → .58467 on swap."
topics: writer, generation, likelihood-q, shortcut-leakage, eval-protocol
code: scripts/discovery/reciprocal_grade.py
scratch: data/tmp/discovery_reciprocal_20261211/
---

## 2026-12-11 · Independent V5 exchange judge

Records search found [36550](2026-12-11_v33_reciprocal-score.md) with 31/35 two-way assignments correct but only 22/35 pairs ranking the right answer first in both directions, and [37753](2026-12-11_discovery_density-grade.md) with substantial library transfer loss on Direct plus native density. Neither establishes that the decoder can discriminate two retained isomers at a fixed formula. No prior V5 reciprocal grade found. Use the separate [reciprocal issue](2026-12-11_discovery_reciprocal.md) with both [original](2026-12-11_discovery_density-input.md) and [uniform](2026-12-11_discovery_uniform.md) serializations.

Before answers, independently rebuild every directed slot and lowest supported peer address from the signed 34,615 Direct owner-key axis and 16-element composition vectors. Require exactly 82 unordered owner-formula pairs and 2,891 directed comparisons before exclusions. Preserve rows unsupported on the new traversal. No answer, score or favorable spelling can choose the peer. Open the public development ledger only after the signed input and support checks. No fitting, reranking, reserved queries, private data or promotion.

Primary population is the 839 owners remaining after removing all three V5 contact families as in [free pricing](2026-12-11_discovery_free-pricing.md). Both endpoints must remain. Require two distinct retained canonical answers at the identical recorded neutral composition, readable in both spellings. Count all 839 owners, missing answers, same-composition opportunities regardless of retention, proposed pairs and support losses. The original 845 and member/masked partitions are descriptive. Pair weight is one regardless of candidate count. Multiple peers at a formula remain, with formula-equal sensitivity.

Primary outcome is uniform native (N) correct joint assignment credit against .5. Let u be A minus B on A's bundle and v be B minus A on B's bundle. Use summed log probabilities including EOS. Joint credit is one for u + v positive, half at a tie. Report strict both correct, both wrong, ties, same winner and its overlap with correct assignment. Exchange is (u + v)/2. The absolute intercept is |u − v|/2. Score original and uniform N and donor-free F, formula prior P, N−P and F−P on identical rows. P must always tie assignment and subtracting it must preserve the exchange. Report paired changes including gains and losses for spelling, native versus donor-free, and prior subtraction. Whole acquisition bundles move together with available context. This test cannot separate acquisition, spectral and donor effects within N.

Directional controls use the same canonical answer against every other supported retained same-composition candidate on its own menu. Hold candidate identities fixed and replace the bundle with the peer's. Compute answer-versus-rival AUC with half tie credit within each direction, then average both directions per pair. Separately exclude the peer answer, and restrict to common negative keys on both menus. Count empty rival sets and omit incomplete comparisons only for each corresponding AUC. Compare each head to its own swapped AUC. A fixed candidate preference alone cannot change AUC. The reciprocal two-answer margins above also measure discrimination against the other true key even when absent locally.

Use 8,192 paired component bootstrap draws. Join edges transitively through either endpoint's historical merged family. Give pointwise percentile intervals only with at least 20 components. Secondary reads are diagnostic, conditional on fixed proposals and adaptive research. Predict 25–55 eligible pairs, uniform N assignment .70–.90, strict both .40–.63, positive AUC drop under swap and weaker assignment for F than N. A gap above .10 between assignment and both correct would motivate testing whether a candidate-only preference can be reduced without weakening spectral evidence.

CPU only. Synthetic fixtures via cpujob 2 CPUs 3G 29s. Import floor .5 CPU-s and .15 GiB, forecast 1–5 CPU-s (.0014 CPU-h upper) and .55 GiB RSS. One authorized signed grade via cpujob 2 CPUs 4G 38s, floor 1 CPU-s and .4 GiB for authenticated projections and small paired arrays. Forecast 2–12 CPU-s (.0034 CPU-h upper) and .95 GiB RSS. Save only aggregate grade and bindings under the issuer directory. Wait for explicit authorization and a pinned receipt.

## 2026-12-11 · 37805 and 37807

Only 22 pairs qualified after the family exclusions. Uniform native V5 correctly assigned 21, yet ranked the correct answer above its counterpart in both directions on only 13. Of the nine pairs where both bundles favored one structure, eight had positive exchange. This is a .36364 gap between assignment and strict two-direction success. All 22 compositions and 44 owners were distinct. The 17 connected family components include one with four pairs. No interval meets the preregistered minimum.

| Support | Exposure-closed | All development |
|---|---:|---:|
| Owners | 839 | 845 |
| Absent from Direct | 52 | 53 |
| Retained, original unreadable | 8 | 8 |
| Readable answer at recorded composition | 779 | 784 |
| Pairs at any common proposed composition | 80 | 82 |
| Pairs at the same recorded composition regardless of proposals | 26 | 27 |
| Recorded composition proposed on both sides | 25 | 26 |
| Both answers retained and readable in both spellings | 22 | 23 |

All 2,891 directed offers at shared proposed compositions had matched serializations. Of 25 common proposals at the recorded answers' actual formula on 839, one had neither answer, two had only one and 22 had both. No readable answer disagreed with its recorded composition. On all 845 the additional pair was wrong in both directions under uniform native, giving 21/23 joint and 13/23 both. The eight member-only pairs in the primary sample gave 8 joint and 3 both, ten mixed pairs gave 9 and 6, and four masked-only pairs gave 4 and 4.

| Score on 22 pairs | Joint wins | Both win | Same winner | Median exchange | Median absolute intercept |
|---|---:|---:|---:|---:|---:|
| Original N | 20 | 6 | 16 | 19.75 | 38.67 |
| Original F | 20 | 6 | 16 | 16.05 | 36.62 |
| Original N−P | 20 | 15 | 7 | 19.75 | 6.64 |
| Original F−P | 20 | 15 | 7 | 16.05 | 6.91 |
| Uniform N | 21 | 13 | 9 | 25.93 | 11.65 |
| Uniform F | 21 | 12 | 10 | 23.46 | 12.65 |
| Uniform N−P | 21 | 15 | 7 | 25.93 | 11.67 |
| Uniform F−P | 21 | 15 | 7 | 23.46 | 10.01 |

All P assignment margins were exactly zero. Uniform versus original N gained seven dual decisions and lost none. Subtracting P from original N gained ten and lost one. Subtracting P from uniform N gained four and lost two. The two N−P serializations achieved the same total through three gains and three losses. Changing the serialization also affected exchange, with one assignment gain under both N and F. These are separate interventions on spelling and candidate preference.

| AUC on local supported rivals | Own | Peer | Drop |
|---|---:|---:|---:|
| Original N | .65249 | .60200 | .05049 |
| Original F | .66262 | .59999 | .06263 |
| Uniform P | .57879 | .57879 | 0 |
| Uniform N | .74311 | .58467 | .15844 |
| Uniform F | .72771 | .59227 | .13544 |
| Uniform N−P | .69036 | .49424 | .19612 |
| Uniform F−P | .68963 | .50731 | .18233 |

All 44 directions had rivals. The 1,493 candidate comparisons are weighted within direction. Excluding 13 comparisons against the opposite answer barely changed uniform N (.74336 to .58705). Only nine pairs had shared non-answer keys on both menus. On their 232 directional comparisons N went from .66878 to .47557 and P stayed at .50464. The effect survives excluding the opposite answer. Holding the query's original proposals fixed can favor its original spectrum. Shared keys still need not share exactly the same drawing.

The count missed my 25–55 forecast and the issuer's 52. Even perfect retrieval could give only 26 pairs on this cohort. Uniform N joint .955 exceeded .70–.90 and the issuer's .79, both .591 was inside .40–.63 and above .52. F tied N in assignment, exceeding the projected .76. The native spelling change in assignment was .04545, below .10. The predicted swap AUC drop occurred. Formula-prior subtraction improved two-answer decisions but reduced native AUC on local rivals by .05275. A next test should learn which candidate preference transfers across actual nominated rivals, keeping spectrum contrast as a separate control. These selected reciprocal pairs cannot estimate full-panel ranking changes or board gains.

37805 passed 16 [synthetic tests](../../tests/test_discovery_reciprocal_grade.py) in .44 s. Cpujob's .01 GiB anonymous sample missed the short fixture peak. Ruff checks passed. 37807 consumed .425 process CPU-s and .386 GiB peak RSS, with .226 GiB dedicated scope peak anonymous. Projected columns and the lack of eligible bootstrap intervals made the 1 CPU-s floor an overestimate. The [judge](../../scripts/discovery/reciprocal_grade.py) SHA-256 was `7c7eee1acc63092b61ffcf3e588fa78a310f5fd2f6b953c7eb6df4e3e5261abe`. It authenticated 37801 `778d004f8a4b7cf0d7754b64cb96008fcbebba2dd11710b82267db16ba6cf6ff` bound to uniform `f5fac7d74c7af97d65100ec5e306edfad50f1833feab610f8df05a2b0355aaad`. Aggregate `grade_778d004f8a4b7cf0d7754b64cb96008fcbebba2dd11710b82267db16ba6cf6ff.json` is 43,628 bytes with SHA-256 `e6819771df188234608bdc38ab58794e37ee2c6008e97d374c62da2202ce98b9`.
