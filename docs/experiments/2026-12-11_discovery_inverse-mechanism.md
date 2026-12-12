---
date: 2026-12-11
line: discovery
arm: inverse-mechanism
status: completed
topics: writer, metric-key, eval-protocol, neural-ranker
result: "Panel Direct−Global +.01281 masked Enveda (92% writer-only), +.00564 masked NP (zero first flips). 42 of 43 shared NP first misses lost to catalogue. Held libraries +.01039 and +.01914."
---

## 2026-12-11: inverse-mechanism (discovery)

### 2026-12-11 · Registered frozen analysis

[Choice](2026-12-11_discovery_choice.md) found +.00347 for Direct over Global on the exact .85 member / .15 masked mixture and −.00230 holding out acquisition libraries. Its attribution covered rival counts. The [loss atlas](2026-12-11_board_loss-atlas.md) found +.06345 Direct vs exposed v13 for 141 masked Enveda-180 and −.25334 on 97 masked NP. [Writer complement](2026-12-11_discovery_writer-complement.md) found highly unequal coverage. Does the new spectrum evidence explain the split, or is it already in the search and writer ranks? In all five saved panel fits, the shared interaction on retrieval is more negative than the common retrieval coefficient is positive. This can reward low retrieval on a shared key. The embedding and bit heads are also used in that retrieval score. Check the net term on actual pairs before interpreting any sign in isolation.

Reproduce frozen Global and Direct at fixed current shortlists, panel and leave-library fits, 845 and 839. No new fit, holdout, tuning, per-owner export or acquisition input to the policies. Include misses and ties. Partition all changes by true route, shared, search only or writer only, and by generated vs catalogue competition. For the Direct minus Global transition, replace changed coefficients on the six inherited terms, common Spec2FP terms, measured physical terms and route interactions in all 24 orders. Average their marginal RR changes using 16 subsets. This is finite score accounting, sensitive to grouping and fit, with no causal interpretation. Examine actual feature distributions, pairwise signs and logit margins against the strongest incorrect Global rival and the strongest incorrect Direct rival. Keep v32 and the exposed historical v13 raw window as fixed descriptive references.

Test three fixed interventions under both split policies. Preserve Global channel mass with Direct ordering and vice versa, using all retained keys in each generated or catalogue channel. Give unmeasured writer-only physical support the average base physical contribution under Global's conditional search probabilities instead of the implicit maximum. For shared keys only, clamp the effective retrieval coefficient to zero when negative, keeping the separate embedding and bit coefficients unchanged. Each intervention uses only measurements available before judgement. Read paired family intervals from 8,192 draws, conditional on the existing fits. Predict that NP will lag chiefly on shared truths due to inherited catalogue preference, that new writer-only evidence will help Enveda more than NP, and that clamping will improve the masked shared NP case at risk to supported member answers. Require positive movement on both split policies and no systematic member loss before suggesting deployment. All results exploratory on reused development.

Budget no GPU. One projected read, 34,615 scored keys, 16 subsets per split and roster and shared cluster draws require ~2 CPU-s, .5 GiB resident floor. Estimate 5–20 CPU-s (<.006 CPU-h), .9–1.6 GiB RSS, cpujob 4G / 2 CPUs / 62s. Synthetic tests estimate 6–12 CPU-s (<.004 CPU-h), 1 GiB RSS vs ~3 CPU-s and .3 GiB import floor, 3G / 2 CPUs / 40s. Run python -m scripts.discovery.inverse_mechanism. Save aggregate data/tmp/discovery_20261211/inverse_mechanism.json.

### 2026-12-11 · Initial read and follow-up

36562 reproduced every historical arm and common cell checked for both fits and both rosters in 3.16 CPU-s, .858 GiB peak RSS, .68 GB peak anonymous. [Signed aggregate](../../data/tmp/discovery_20261211/inverse_mechanism.json) contains 34,615 keys reduced to coefficients, route totals, paired quartiles, signs, family intervals and contrasts. The 71 shared NP answers accounted for 18.594 of 24.575 RR points behind the exposed v13. Of 43 that missed first, 42 lost to a catalogue key. The 28 writer-only Enveda answers made up 1.656 of 1.806 RR points of improvement over Global. None reached first.

The best wrong candidate alone does not explain lower-rank movement. Count each sign crossing vs every rival at the same fixed Global and Direct fits. Report both raw pair counts and crossings on owners with nonzero RR shift, including ties and accounting for candidates below rank 25. Check change in sign of the common inverse, total inverse including retrieval interactions, physical and changed rank terms. Expect the writer-only Enveda gains to pass search-only rivals with a favorable inverse gap. Count how many of the coefficient clamp's changes are independent owners and how much comes from each route. All label use remains external after scores are fixed. No new policy. One projected read and O(number of keys) reductions per split, ~1.5 CPU-s / .6 GiB floor. Estimate 3–8 CPU-s (<.003 CPU-h) and ~1 GiB RSS under cpujob 4G / 2 CPUs / 42s, zero GPU. Save aggregate data/tmp/discovery_20261211/inverse_mechanism_crossings.json.

### 2026-12-11 · Where the new signal acts

36582 stopped at the digest check before any data evaluation because the check received a file record instead of its hash. Corrected that argument. 36587 [crossings](../../data/tmp/discovery_20261211/inverse_mechanism_crossings.json) took 1.99 CPU-s, .860 GiB RSS and .50 GB peak anonymous. 36599 passed six fixtures, including all 24 permutations against a tie at rank 25, empty truth, sign crossings, large offsets, held weights and fallback. 2 s wall and .10 GB peak anonymous as measured by cpujob. No GPU. The scripts are [initial accounting](../../scripts/discovery/inverse_mechanism.py) and [pair movements](../../scripts/discovery/inverse_mechanism_crossings.py).

**Two different effects matter.** Almost all of the difference against the exposed v13 was already present under Global. Masked NP had Global −.25898 and Direct −.25334. Masked Enveda had Global +.05065 and Direct +.06345. On Enveda, the advantage against v13 came from answers that both systems of proposal found. The marginal Direct gain over Global came predominantly from writer-only answers. V13 had [downstream exposure](2026-12-11_discovery_historical-exposure.md) to these targets.

| True key on the current retained lists | n | Global | Direct | v13 raw | RR up / down | First gained / lost | Direct−Global across pool | Direct−v13 across pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NP shared | 71 | .58993 | .59654 | .85842 | 10 / 3 | 0 / 0 | +.00484 | −.19168 |
| NP search only | 13 | .50058 | .51050 | .66026 | 3 / 2 | 0 / 0 | +.00133 | −.02007 |
| NP writer only | 4 | .18452 | .17158 | .35256 | 0 / 2 | 0 / 0 | −.00053 | −.00746 |
| NP absent | 9 | 0 | 0 | .36780 | 0 / 0 | 0 / 0 | 0 | −.03413 |
| Enveda shared | 101 | .88168 | .88234 | .76555 | 2 / 1 | 1 / 1 | +.00047 | +.08366 |
| Enveda search only | 4 | .56250 | .58333 | .32500 | 1 / 0 | 0 / 0 | +.00059 | +.00733 |
| Enveda writer only | 28 | .13782 | .19696 | .31777 | 18 / 3 | 0 / 0 | +.01174 | −.02399 |
| Enveda absent | 8 | 0 | 0 | .06250 | 0 / 0 | 0 / 0 | 0 | −.00355 |

The first three score columns use each row's denominator. The last two use all 97 NP or 141 Enveda questions including missing answers. Route refers to overlap of search and writer. Catalogue refers to a key having any primary catalogue drawing, independent of the route.

**The inherited ordering differs far more than the inverse evidence does.** For shared truths versus Global's strongest incorrect key, the NP and Enveda medians of paired raw retrieval differences were +.355 and +.382. Median predicted bit-score differences were +7.62 and +5.68. The median raw writer ranks for the correct key were both 1. Search put the answer at median rank 3 on NP and rank 1 on Enveda. The rival was a catalogue candidate on 65/71 NP and 23/101 Enveda. Global median truth-minus-rival margins were −1.16 and +3.37. Added inverse contributions, including both interactions with retrieval, had medians +.15 and +.12.

Among 43 shared NP answers behind the final leader, 42 lost to catalogue, 33 to a key also proposed by both routes. Here median search ranks were 5 vs 1 and the paired raw retrieval gap was −.151 [−1.23,+.61 interquartile]. Retrieval favored the answer on 17/43, predicted bit scores on 21/43 and agreement on 17/43. Net inverse supported the answer on 24/43, median +.06 against an inherited median −2.53. The final median was −2.27. Moving up against weak rivals is easier. On questions with any RR movement, 30/33 passed rival pairs had positive net inverse and 29/33 passed rivals were catalogue keys. On the four NP writer-only answers the median raw retrieval deficit to the leading incorrect Global rival was −2.00 and none received positive net inverse. Interpret small counts accordingly.

The 28 Enveda writer-only answers had median paired retrieval gap +.088 [−.77,+2.13 interquartile] against Global's strongest wrong key. Predicted bit score and agreement favored 18/28. Only 9/28 received positive total inverse against that rival. The median Global margin −4.64 became −3.60 and no answer reached first. Of 126 pairs passed on 19 questions with RR change, 101 were search-only rivals. Net inverse helped on 97, physical terms helped on 105 and inherited coefficients on 126. These benefits can coincide. There were six crossings in the wrong direction. Pair counts are descriptive and several can come from one question. Missing writer physical values map to zero relative penalty, which can favor unmeasured keys. In the JSON, raw_ahead counts raw greater-than values, so a larger numerical search or writer rank means worse placement.

### 2026-12-11 · Coefficients and interventions

The five saved fits assign relative retrieval an effective coefficient of +.47 to +.94 on search-only, +2.76 to +3.41 on writer-only and −.43 to −.06 on shared keys. The other common coefficients are −.70 to −.42 on embedding cosine, +.60 to +1.06 on bit score and +.42 to +.93 on predicted overlap. Features are half the inverse hyperbolic sine of each deficit to the query maximum on its own scale. The retrieval score itself combines cosine and bits. An isolated coefficient therefore does not measure the net preference for better spectral matching. When excluding NP the shared retrieval coefficient is +.40. When excluding Enveda it is −.39.

| Mean change over all questions in the row | Reweighted inherited | Common inverse | Physical | Interactions | Total, paired family 95% |
|---|---:|---:|---:|---:|---:|
| Masked NP | −.01321 | +.00991 | −.00326 | +.01219 | +.00564 [−.00267,+.01395] |
| Masked Enveda | +.00091 | +.01086 | +.00689 | −.00585 | +.01281 [+.00021,+.02554] |
| Members | +.00162 | +.00059 | −.00107 | +.00120 | +.00234 [−.00299,+.00829] |

These are exact averages over coefficient replacement orders. Interactions group writer-only retrieval, shared retrieval and shared physical E. For the separate pair sign summaries, shared E counts toward physical. The ordinary-fold attribution of Enveda writer-only truths alone was +.00458 inherited, +.00554 common inverse, +.00429 physical and −.00268 interactions across all 141. Holding whole libraries out, Direct−Global is +.01914 [+.00093,+.04078] NP and +.01039 [−.00173,+.02308] Enveda. After exposure-family removal, the held-library differences are +.01967 and +.00452. There is no consistent Enveda advantage in the incremental effect of the new evidence. The 845 held-library member loss −.00517 includes 2.83 of 3.14 lost RR points on shared answers. The changed inherited coefficients contribute −2.68 points in that subset.

| Fixed intervention vs Direct | 845 panel | 845 libraries | 839 panel | 839 libraries |
|---|---:|---:|---:|---:|
| Global channel mass, Direct within-channel | −.00018 | +.00234 | +.00005 | +.00220 |
| Direct channel mass, Global within-channel | −.00334 | +.00159 | −.00116 | +.00159 |
| Search-weighted physical support for novel writer | +.00039 | +.00002 | +.00005 | +.00009 |
| Clamp negative shared retrieval weight to zero | +.00097 | +.00110 | +.00203 | +.00027 |

The clamp is a small portable candidate. Subtract min(0, shared retrieval coefficient plus common retrieval coefficient) times the shared retrieval feature from the Direct logit in each receiving fit. The full-panel net member gain is entirely five search-only answers, spread over five families. The two shared member changes cancel. Masked NP lost .00034 and the 839 panel masked NP lost .00425, contradicting the prediction. All four simultaneous exact intervals include zero, respectively [−.00004,+.00360], [−.00005,+.00378], [−.00024,+.00581] and [−.00080,+.00121]. They account for five contrasts within each analysis. The four analyses overlap. No promotion recommendation. The largest unresolved target remains the rank margin between shared generated and catalogue leaders on masked NP. A useful measurement for new independent evidence is whether it favors those shared truths against the leading catalogue rival at the scale needed to cross its logit. Merely winning against more tail candidates cannot answer that question.
