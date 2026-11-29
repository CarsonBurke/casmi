---
date: 2026-11-28
line: ideate-system
arm: joint-likelihood-finalists
status: completed
result: 'Exact K5 specialist oracle: W1 115/349 (.330 [.273,.389]), 115/153 covered; H1 12/51 and NP500 7/94. Duel 174/349. Count-conditioned PoE residual Δ W1 +.00202, H1 +.00241, NP500 −.00233. Pure PoE W1 −.05630.'
topics: forward-model, neural-ranker, eval-protocol, instrument-shift
---

## 2026-11-28 · Preregistered observation support and ensemble oracle

Price the independent native evidence of Forward-v4, three Physics lattice vintages, E2E v10.2, TreeCross v7b and CasReadout as exact-key preferences. Use the previous [W1 native shelf audit](2026-11-28_ideate-order_shelf-audit.md) and the 349 exact same-formula top-key misranks it found. Unlike the [historical fixed z-blend](2026-11-28_ranker-union_incumbent-shelf-replay.md), keep the published incumbent's exact keys, literal drawings, slots and hard-loss denominator, including unreachable owners. Score no new candidates. Inventory archived native right spectra on W1, H1 and NP500; do not pool contexts whose source acquisition, exact drawing or source receipt cannot be aligned. Record an engine absent where it cannot be certified.

Freeze the first five keys of each formula among the first 25 incumbent positions. Candidate generation and other formulas stay fixed. An engine can rescue a misrank only if it scores every finalist in that group and uniquely prefers the exact truth. A same-formula miss outside this horizon remains in the 349 denominator. Report the union on all misses, with family intervals, the covered-only rate and lenient pairwise truth-versus-champion coverage labelled separately. Compute binary error correlations on the pairwise finite common support and report its size, truth-first marginal win rates, and shared error. Preserve the incumbent score order for ambiguous source hits.

Predict the K5 any-engine oracle is under 40% across all 349 (P=.75), exceeds 40% on completely qualified W1 misses across at least one engine (P=.60), and positive error correlation for at least two thirds of support-qualified engine pairs (P=.75, at least 12 eligible owners per pair). Below 40% across all risks, the union count fails the lead's gate. Report exactly how much of that failure is archive coverage versus joint error. Oracle rank changes are truth aware and establish no release gain.

Cost forecast 8–45 scoped CPU-s, .6–1.6 GiB anon, floor ~5 CPU-s and .4 GiB for the score and identity projections and clustered rank reduction. Use two CPUs and a 2.5 GiB cap. No GPU or H2. Subsequent CPU scalar fitting is registered separately before looking at paired outcomes.

## 2026-11-28 · Preregistered family-held scalar calibration

For each formula group of two to five incumbent finalists, use only readers scoring every member on the same acquisition. An unavailable reader contributes zero to every key. Starting from native logits, center each available score within the group and divide by the median nonzero within-group scale learned only from the W1 training families. Fit nonnegative inverse temperatures by exact-key categorical log-loss. Use separate raw acquisition counts of one and two or more, with fixed quadratic shrinkage between the two weight vectors and to zero. Read a pooled-count arm as a prespecified control. Count distinct recorded collision conditions in W1 as an effect slice; no new regimen imputation.

The likelihood-only arm chooses descending tempered sum. The residual arm adds one nonnegative shared analysis coefficient on the frozen incumbent's within-formula inverse-log-position prior. Freeze the five folds by SHA of W1 family identifiers. Report W1 held-family performance across the full 1,713 owners, leaving noneligible groups alone. Then train on all W1 families to read H1 and NP500 without using their outcomes for calibration. Comparators are exact native orders and the unfit equal-weight PoE. Preserve every formula's original positional slots and leave keys outside the first five or outside the first 25 intact. Availability and nuisance-correlation gates still apply. Even evidence positive over this baseline is not a release when a signed fixed-finalist wrong-view guard is absent.

Before scoring any held delta, predict the pure pool loses versus v7-fix W1 overall (P=.85), acquisition-count-conditioned residual beats its pooled counterpart by less than .005 across W1 (P=.75), and any single-panel residual improvement greater than +.01 fails to replicate on another panel or loses its interval above zero (P=.75). Advance only with materialized exact support and a positive lower paired W1 interval plus nonnegative H1 and NP500 point deltas. Price the winner changes, gained and lost first places, RR and the C3 zero-transfer sensitivity. No new scorer training. Optimization is a ten-to-sixteen-parameter CPU calculation using only shortlisted held-family evidence. Estimate 2–30 CPU-s and .15–.6 GiB for the reduced tape, floor a few linked listwise reductions plus bootstrap. No GPU or H2.

### Before correcting the reader carrier join

The first replay attached v6/v8 by a row ordinal across two different physical graph stores. This incorrectly produced zero v6/v8 coverage on W1. Bind score row to its own signed evaluation witness, then align that witness against the incumbent by literal drawing, exact key and formula with the already signed acquisition bag. The prediction thresholds and finalist policy stay unchanged.

## 2026-11-28 · Results on the frozen candidate lists

| Native incumbent comparator | Same-formula first-key misranks | Complete K5 coverage | Any expert strict first | Rate over all misses [95% family interval] | Any expert beats the first key in the duel |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 held-family Stage 2, all C1/C2/C3 | 349 | 153 | 115 | .330 [.273,.389] | 174/349 |
| H1 actual v7-fix issuance | 51 | 18 | 12 | .235 [.118,.353] | 20/51 |
| NP500 actual v7-fix issuance | 94 | 13 | 7 | .074 [.022,.129] | 42/94 |

W1 conditional oracle is .752 [.680,.819] on its 153 jointly covered misses. Of the 234 misses without a witnessed first place, 196 are outside complete tape support or the finalist horizon and 38 defeat every expert in complete coverage. The pair duel often beats the incumbent winner but ignores the challenger's other rivals. It therefore does not clear the 40% exact listwise gate. The subset with a witnessed W1 first place carries +.03671 class-weighted top-one credit if every case moves to first with zero harm. Achieving +.02 needs 54.5% conversion at zero harm. At 70% conversion, at most .00570 aggregate RR can be lost to wrong moves, about 1.14% of board-weighted queries if each moves a true first to second. The result is for W1's .16/.45/.39 mixture and cannot identify transfer on genuine absences.

On 153 common W1 misses, truth-first wins per engine are Forward-v4 37, Physics-v5 42, Physics-v6 32, Physics-v8 47, E2E-v10.2 43, TreeCross-v7b 45 and CasReadout 51. Pairwise binary error phi follows.

| | Physics 5 | Physics 6 | Physics 8 | E2E | TreeCross | CasReadout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward 4 | .439 | .085 | .418 | .292 | .071 | .669 |
| Physics 5 | | .152 | .765 | .234 | −.043 | .311 |
| Physics 6 | | | .215 | .000 | −.015 | .011 |
| Physics 8 | | | | .246 | −.026 | .311 |
| E2E | | | | | .203 | .391 |
| TreeCross | | | | | | .122 |

W1 has 18/21 positive correlations, median .215. Conditional error phi varies from −.277 to 1.000 on 18 H1 and −.234 to 1.000 on 13 NP500 owners. The two external matrices are too small to distinguish strong shared effects from binary rank coincidences. All oracle forecasts held. The fitted-read forecast was sealed before measuring paired deltas.

| Fixed scoring policy | W1 weighted Δ [95%] | H1 exact issued Δ [95%] | NP500 exact issued Δ [95%] |
| --- | ---: | ---: | ---: |
| Equal uncalibrated pool | −.07834 [−.09260,−.06422] | −.07546 [−.11654,−.03377] | −.00985 [−.01879,−.00134] |
| Count-conditioned pure PoE | −.05630 [−.06949,−.04362] | −.04180 [−.07863,−.00323] | −.01291 [−.02369,−.00296] |
| Incumbent anchor plus pooled PoE | +.00288 [+.00038,+.00569] | +.00241 [−.01205,+.01682] | −.00267 [−.00561,−.00050] |
| Incumbent anchor plus count-conditioned PoE | +.00202 [−.00001,+.00420] | +.00241 [−.01205,+.01682] | −.00233 [−.00523,−.00033] |

Fit and evaluation hold W1 families disjoint and transfer a W1-only fit to H1 and NP500. The 925/58/35 eligible truth-containing groups exclude outside-coverage groups from log-loss. The paired RR numerator retains the complete 1,713/154/500 owner denominator. The residual keeps the incumbent's order as a prior with fitted coefficient about 2.0. Its final count-bin weights are dominated by E2E (.348/.385) and TreeCross (.390/.425), with smaller CasReadout (.060/.110) and Physics-v6 (.013/.012) after training-fold scaling. The other three coefficients converge to zero. With count conditioning, W1 gains 11 first places and loses 4. Pure PoE gains 47 and loses 190. W1 count-specific minus pooled −.00086 [−.00233,+.00048]. The count-conditioned residual gives +.00147–.00161 when zeroing .20–.27 absolute C3 transfer. The W1 multi-CE slice direction is preliminary because availability, acquisition count and chemical population shift together.

All fitted forecasts held. The exact K5 oracle fails the 40% gate, and the fitted effects give no path to +.01 for this arm. I put under 10% on another static temperature or count partition reaching +.01 on the board. The physically targeted candidate-pair posterior remains open if an independently qualified stop/override signal locates the winners the current model misses. H1/NP500 use the actual issued order; the W1 349 cohort is the native held Stage-2 prior to C2/C3 issuance. No fixed-finalist wrong-view guard was run, and historic reader exposures follow their original receipts. An archived score comparison is not a new zero-exposure fit certification.

The oracle used job 29982, .83 GiB peak anon and four wall seconds. Scalar temperatures took .49 CPU-s in a separate process with <.2 GiB process-scale anon. Both use existing scores. [Join and oracle code](../../data/tmp/ideate_system_20261128/joint_likelihood_tape.py) · [Per-panel coverage and error matrices](../../data/tmp/ideate_system_20261128/joint-likelihood-oracle.json) · [Scalar calibration replay](../../data/tmp/ideate_system_20261128/joint_temperature.py) · [Folds, logs and deltas](../../data/tmp/ideate_system_20261128/joint-temperature.json)

Failure locus: objective. Treating seven correlated score sources as independently reliable evidence demotes many more correct first places than it rescues. Temperatures can dial down that risk, but raw acquisition counts do not identify which expert is right at a hard decision. Fully matched source coverage is also sparse, especially on NP500 issuance.
