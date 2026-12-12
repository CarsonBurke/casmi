---
date: 2026-12-11
line: discovery
arm: decision-calibration
status: completed
result: "Three synthetic family folds on 1,200 constructed decisions. Source NLL 1.002595 with accurate tail, 1.088900 hidden, 1.360941 reversed. Maximum recovery error .0000953. No measured data."
topics: decision-layer-2q, shortlist, retrieval-recall, metric-key, eval-protocol
code: scripts/discovery/decision_calibration.py, scripts/discovery/decision_calibration_fit.py
---

## 2026-12-11 · Conditional probabilities at the Direct cutoff

[Wide training](2026-12-11_discovery_wide-rank.md) moved the forecast count of correct dropped keys from 60.0 to 30.9 against 23 observed, with +.000809 [−.001472,+.003562] mixed rank effect. [Source gate](2026-12-11_v35_source-gate.md) lost .001449 from a source shift alone. [Retrieved reader](2026-12-11_v35_retrieved-reader.md) saw 2.63% of generated rivals. [Source odds](2026-12-11_v33_source-odds.md) and [outside mass](2026-12-11_v33_outside-mass.md) covered separate neural components. [Live inverse](2026-12-11_discovery_live-inverse.md) preserves a shared key at search rank 27. These motivate [using discarded evidence](../ideas/precut-competition.md) in a separate supervised source calibration.

### Prediction before implementation

Implement a label-free constructor on all primary canonical keys and ordered writer offers. Canonicalize before measuring multiplicity and retain Direct's tied cutoff and shared keys. Mask structurally impossible branches exactly. Fit separate convex likelihoods for retained primary versus writer-only versus outside, omitted primary versus unknown conditional on outside, then distinct identities given each nonempty source. No fabricated candidates, hidden priors or implicit negatives for missing labels. Hold out entire connected families, also when a nominal library partition crosses families. Emit both the original retained universe and the wide universe plus an explicit absent event.

Synthetic recovery on paired menu types with identical retained evidence and differing omitted measurements. Allocate the answer to retained search, exclusive writer and outside at frequencies (.6,.2,.2) and (.2,.4,.4) respectively. Omitted versus unavailable conditional on outside is .25 versus .75. Predict class and key probability errors below .01 under weak ridge, exact mass conservation within 1e−12, and lower source log loss by more than .04 nats than the matched treatment that hides omitted evidence. Compare raw expected probabilities, per-owner log loss, Brier scores, paid top-25 ranks and the contribution of each decision. Also check analytic derivatives, unavailable branches, all-empty owners, ties, aliases, missing evidence, disabled tail control, malformed inputs, owner weighting and out-of-fold label perturbation. No empirical, board or release claim.

Only small synthetic fixtures. Each full fixture pass via cpujob 2 CPUs, 3G, 30s with one BLAS thread, zero GPU. Estimate 1.5–6 CPU-s (≤.0017 CPU-h per pass), .45 GiB peak RSS. Floor one NumPy, SciPy and test harness import and a few dozen ragged reductions over up to 35,000 slots, ~.7 CPU-s and .2 GiB. No historical data, private holdout, index, fitted assets or retained model outputs.

### 2026-12-11 · Recovery and first controls

37725 passed nine fixture groups. Total process .475 CPU-s (.000132 CPU-h), .100 GiB peak RSS, below the estimated import floor because the predictor and fitter only require NumPy, SciPy and the small Direct module. The one-second queue sample missed the transient peak. Synthetic designs used three distinct key spaces and one held family at a time, each with two exact frequency tables containing 200 decisions. The repeated decisions encode known frequencies, so confidence intervals on 1,200 independent observations would be misleading. In all, 34,800 candidate rows. Same first 25 primary keys, two writer keys and two hidden primary competitors in both treatments. Only the discarded retrieval evidence sign distinguishes the two profiles in feature space. Both treatments refit ridge .01 independently in every training partition. No pooled fit.

| Constructed comparison | Hidden discarded evidence | Full discarded evidence |
| --- | ---: | ---: |
| Source NLL | 1.088900 | 1.002595 |
| Outside subdivision NLL, owner average | .203758 | .168701 |
| Conditional identity NLL, owner average | 1.488294 | 1.488294 |
| Full NLL | 2.780952 | 2.659590 |
| Source Brier | .660000 | .600000 |
| Outside Brier | .210000 | .200000 |
| Truly absent Brier | .109375 | .108750 |
| Paid retained RR@25 | .318445 | .320231 |
| Paid wide RR@25 | .356362 | .367349 |

The largest absolute error over every prescribed event and within-source conditional probability was .000095232. The loss change was isolated to the source and outside factors. The implementation saves no output, candidate data or fitted coefficients. These arithmetic checks test identifiability on a constructed population, with no evidence of empirical transfer.

### 2026-12-11 · Registration before further falsification

Swap discarded evidence between the two otherwise identical synthetic menu types only after fitting, with the original answers fixed. Predict the full-context fit loses to the hidden-context fit in source NLL. The hidden fit must be invariant. Verify the raw retained observation and proof of winning drawing coverage before appending tail data, require exact score roundtrip through a schema-pinned numerical parameter packet, and check held owners with zero evidence cannot move an estimable conditional head. Synthetic cpujob 2 CPUs, 3G, 23s. Floor .4 CPU-s and .1 GiB per 37725, predict .5–2 CPU-s (.00056 CPU-h) and .15 GiB. No GPU, retained assets, real data or deployment.

### 2026-12-11 · Negative control and portability

37734 passed 11/11 [synthetic tests](../../tests/test_discovery_decision_calibration.py), .550 process CPU-s (.000153 CPU-h), .100 GiB RSS, no GPU. The tiny queue sample again underreported process RSS. Reversing which profile receives the discarded evidence after fitting worsened source NLL to 1.360941, compared with 1.088900 hidden and 1.002595 factual. The hidden treatment was bitwise invariant under the swap. Loading the signed coefficient bytes reproduced all predicted log key probabilities exactly. An altered depth, renamed field or repeated field failed even with a new digest. The original Direct handoff rejects incomplete winning-drawing coverage. Adding a menu with no candidate offers changed the outside event census but left the fitted coefficient packet unchanged. This fixes a nuisance effect from centering gate features on rows with no actual competing option.

### 2026-12-11 · Component interface and interpretation

[Proposal and score code](../../scripts/discovery/decision_calibration.py) consumes every distinct canonical primary key before any truncation, plus the original ordered writer keys. Supply an independently counted primary width and a measurement map for the entire union to `prepare`. `from_observation` additionally checks agreement with retained [LiveInverse](../../scripts/discovery/live_inverse.py) scores and rankings when given the omitted measurement map. The score column must use original primary search logits. Shared keys always remain search keys. Repeated aliases get one probability, tied search competitors remain eligible at the cutoff, and a shared writer proposal below the cutoff retains the full rank among all primary keys. A literal missing measurement is `None`, mapped to zero with a separate coverage or observation bit. Missing keys, empty training labels and nonfinite measurements fail.

On each group of keys, the estimator records log distinct count, coverage and the best and relative concentration of each available channel. Relative concentration is log mean exponentiated difference from the leader over measured values only. Estimate three classes for retained primary, writer-exclusive and outside. Split outside into pruned and never proposed. Mask impossible alternatives before normalization. Each local distribution normalizes over its own source. A key's final log probability is its event log probability plus its log probability conditional on that event. A new alias cannot change a denominator. A new key can alter both the competition and the observed event features. All unavailable keys together receive the explicit absent mass. Withholding tail context zeroes its 25 summary fields before fitting and reading while preserving the same opportunities.

[Convex fitting and grading](../../scripts/discovery/decision_calibration_fit.py) take mappings indexed by the same owner strings. `crossfit(menus, truth, family, fold=library)` trains one classifier per receiving library with the full connected family closure removed. Omitting the fold uses a deterministic five-way family balance. Every outcome requires a valid canonical truth key, including misses. Each eligible owner contributes one weighted log loss per decision and each coefficient vector receives a positive quadratic penalty. Default ridge is 1 on the summed likelihood, with optional positive owner weights renormalized to mean one inside each training partition. A head with no informative observations defaults to zero coefficients, yielding uniform probabilities among available alternatives. Inspect `Fit.events` and `Fit.competing` before interpreting any sparsely informed head.

`Calibrator.predict` uses numerical parameters only. `Forecast.log_event` stores the four unconditional probabilities in log space, ordered as retained primary, writer-only, pruned primary, never proposed. `Forecast.log_source` merges the final two branches. `rank()` emits retained keys by decreasing log probability and ascending key, while `rank(wide=True)` allows omitted keys. `grade` reports literal reciprocal ranks on each support and separates source, outside split and identity NLL. `pack_weights` and `load_weights` bind a canonical coefficient packet and its feature contract. Callers authenticate the packet digest, fitted owner exclusions, model source, key order and winning drawing provenance separately.

**Read still needed.** Use a new split with authenticated complete pre-cut primary offers, winning drawings and physical/inverse measurements on both sides of the cutoff, original writer order and support, externally verified absences, and upstream family/source exclusions. A supplied numeric count alone cannot prove completeness or the identity of a winning alias. Compare the same keys under untouched Direct, retained-context calibration, full-context calibration and a width-matched wrong-tail control. Publish retained and wide rank effects with family-paired uncertainty, held-library sensitivity, calibration at realistic source frequencies and harm to existing hits. The 77 owner-level fields and rare writer/absence events warrant explicit checks for overfitting. Synthetic identifiability does not resolve source drift or calibration on proposed structures.
