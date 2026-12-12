---
date: 2026-12-12
line: discovery
arm: inverse-conditional-view
status: completed
result: 40649–53. Physical 96-anchor discount vs half on 845 and 1,438 exposed products RR@25 +.00159 [−.00562,.00879] and −.00058 [−.00581,.00466]. Full anchor subtraction loses .02571 and .02828.
topics: inverse, forward-model, training-recipe
code: scripts/discovery/inverse_view_support.py, scripts/discovery/inverse_view_project.py, scripts/discovery/inverse_view_issue.py
scratch: data/tmp/discovery_inverse_view_20261212/
---

## 2026-12-12: inverse-conditional-view (discovery)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-12-12 · Distinctive evidence beyond the physical anchors

Search for native, conditional innovation, unexplained ions, occupancy and measurement loss found [40343/44](2026-12-12_discovery_prospective-native.md), [40482/83](2026-12-12_discovery_deployment-regate-reader.md), [40503/04](2026-12-12_discovery_prospective-regate.md), [the measurement loss census](2026-12-12_discovery_raw-measurement-loss.md), [measurement views](2026-12-11_discovery_view-spectra.md) and [full scan context](2026-12-12_discovery_path-scan-context.md). [The idea](../ideas/inverse-conditional-view.md) asks whether judging candidates against the measurements twice can be corrected more accurately than by halving all learned spectral evidence.

Frozen applications of a single production checkpoint, [40125 balanced Structure](2026-12-12_discovery_deployment-inverse.md), to the existing two exposed historical 845 and prospective 1,438 menus from 40232 products at 128. Use 40205 like with signed D and joint, with exact control hashes from [40486](2026-12-12_discovery_prospective-regate.md). No other roles, hidden folds, visible test, new slates or fits. The deployment exposure includes additional molecules and source contacts are possible. Only descriptive controls, no independent validation claim. Freeze scores in an outcome-free process, then issue release to a separate judge for RR@25, conditional NLL, and omitted-peak power strata.

Retain 40125's original 65,536-token vocabulary, the signed sparse support, and each occurrence's relative intensity, acquisition, precursor attenuation, fine and nominal weight. When two peaks share a token, split the token by contribution BEFORE the learned projection. Isotope interactions count as retained only when both peaks are physically retained. Let U be the existing full inverse price including its .90928030014 coefficient, A the price with the 96 retained occurrences or fewer, B with the complementary contributions including mixed interactions, and C with only the common precursor, polarity-via-adduct and acquisition context. Each restricted input keeps C and is L2-normalized. Measure residual power as the omitted share of the original signal dotted against the observed spectrum, before any new renormalization, excluding context. All prices use the same candidate projection and no information about labels or assigned structures. Compare reconstructed full to the signed value at every priced position within 3.1e-5 absolute plus 1e-6 relative. Reference every change to that reconstructed control and restore the signed value exactly where there is no contribution change. This intervention conditions on already admitted measurement bins. Remaining indirect information from spectrum normalization and feature selection, and the physical reader's extra scan summaries, mean it cannot identify a pure marginal likelihood.

Preserve the original log total in each owner-formula after every intervention. Subtract the following amounts from the unmodified joint+physical+D price.

| Variant | Subtraction | Purpose |
|---|---|---|
| unchanged | 0 | 40486 complete |
| half | .5 U | 40486 normalized |
| anchor | .5 A | Keep full strength on new spectral variation |
| exact | A | Stronger calibrated-subexperiment hypothesis |
| context | .5 C | Nuisance removal alone |
| tail | .5 B | Complementary evidence control |
| shapley | .25 (C+A+U−B) | Average anchor credit in both subset orders |
| orthogonal | .5 U − .5 perpendicular(U−A,U) | Remove the local native temperature component |

The perpendicular projection subtracts within-formula means and takes the weighted least squares residual against U for each owner, with weights from the corrected half probabilities. This isolates changes of direction to first order. Primary comparison anchor−half. Predict +.004 history and +.002 prospective, +.008 in the upper quartile of omitted power, and −.006 exact vs unchanged as explicit ions also carry useful inverse evidence. Expect the orthogonal comparison to retain half of anchor's effect if the mechanism is distinctive information. A failure of the inference-time projection does not answer whether training on masked acquisitions learns that conditional distribution.

Test sparse occurrence allocation, equality against the original normalization, repeated bins, isotope membership, empty support, formula invariance, Fisher projection, immutable bindings and real complete price parity. CPU fixtures 1 CPU 3 GiB 33s cap each, .001–.004 CPU-h/.9 GiB RSS and .6 anonymous vs .001 CPU-h/.5 imports. Prepare support CPU 4 cores 5 GiB cap 82s, .012–.019 CPU-h, 2.6 GiB RSS/1.9 anonymous. Minimum ~10 CPU-s for 40486 sources and public controls plus ~3s/GiB of intersected compressed blocks using [40075](2026-12-12_discovery_deployment-inverse.md), and only ~330 MB transient compressed-bit rows. Gather each affected block once via the existing sparse decoder and keep no duplicate bit store after use. Expected GPU unit 5–9s including setup and signing, 1 CPU 4 GiB host/3 GiB device with 25s cap, pending approval. Minimum ~.4 GiB model, .33 GiB packed rows, 4×2,283 query codes and bounded chunks of candidate projections, ~7 TFLOP for all candidates and all views combined. Profile first 128 real owners and carry forward only after price parity. Final CPU sign expected .004 CPU-h, 1.7 GiB RSS/.95 anonymous vs 40486 9.75 CPU-s/.89 anonymous, 2 CPUs 4 GiB and 42s cap.

## 2026-12-12 · Authorized projection

Combined profile and issuance approved at the registered cap, priority 2. Include conditional projection algebra in src/casmi/inverse/conditional_view.py. Use signed original occurrence addresses from 39839 to preserve the ion subset. The registered full-scan context and earlier view experiment are [scan context](2026-12-12_discovery_path-scan-context.md) and [view spectra](2026-12-11_discovery_view-spectra.md).

40610 passed eight original and new CPU tests in 8.68 pytest seconds with .73 GiB sampled anonymous. The tests cover tied intensities across shared channels and polarity, explicit mixed and retained isotope spacings, precursor attenuation, zero scan and repeated-group rows, masked identity exclusion, missing and nonzero padding, projected gradients and exact half-native equality for complete retained sets. The Fisher residual can still have a large finite displacement when a likely group has near-zero spread. Include observed slope range, largest absolute displacement and forward KL contributions in the independent grade without adjusting its coefficient.

## 2026-12-12 · Physical coverage

40615 [support](../../data/tmp/discovery_inverse_view_20261212/support.json) `c618e9fc8fde8f2ddf4bbe8e277ba03dd647ed6cdf9fc545667342c4653d73be`. 108,096 historical and 180,580 prospective products, 279,342 distinct drawings. Conditional sparse histories and prospective inputs held 389,815 and 1,454,249 supported occurrences including 68,673 and 121,718 retained anchors. Retention was exhaustive on 232 and 298 owner rows including empty rows. Mean omitted share of signed inverse signal 12.11% and 15.10%. Largest relative spectral-coordinate reconstruction error 1.35e−7. All 40486 controls matched before preparation. 3,700 signed public blocks covering 6,366,403,881 bytes read once in 7.61s. Total 28.33 CPU-s, 1.889 GiB process RSS and 1.171 GiB sampled anonymous, 4.752 GiB including file pages. The previously quoted 39839 was not used to select occurrence locations. The exact source is [the retained-ion archive](../../scripts/discovery/observed_ion_tail_release.py) with SHA `4c96ccc388c2e063b815332e695d085fb368042e92e04b48ea004e832b42dc95`. CPU fixture and GPU profile+issue commands retain original budgets.

## 2026-12-12 · One shared physical pricing pass

40637 CPU projection tests passed both cases with .58 GiB sampled anonymous. [40641 GPU projection](../../data/tmp/discovery_inverse_view_20261212/projection/receipt.json) `a19f3c4010cde7c3207a750b87618bd641e8cf659c9051594f414acc176fc8c6`. Profile first 128 owners and every reuse of those 16,301 drawings across roles, 17,685 scores in .097s with 3.81e−6 control error. Full 288,676 positions at four inputs, 1.777s encoding and transfer, 2.396s including all candidate contractions, 3.014s instrumented release and 7.41 CPU-s including imports. Peak 1.363 GiB device allocated and 1.783 GiB reserved. Host 2.452 GiB RSS including files, 1.344 sampled anonymous. Maximum control difference 1.24e−5. Recovered exact prices for identical full and anchor inputs. Add immutable binding and crossed role-control tests within previous CPU fixture budget.

## 2026-12-12 · Price release

40648 passed three projection and issuer checks, .54 GiB anonymous. 40649 [all 16 price digests](../../data/tmp/discovery_inverse_view_20261212/issue.json) `8a2ef5774a71a9023595bc8997fc141206ab23897b78c38c0fe01fa2ce6ce3f1`, original unchanged and half restored exactly. Projection and support checksums locked. 8.66 CPU-s and 1.352 GiB RSS/.901 sampled anonymous. `scripts.discovery.inverse_view_issue.load(pin)` reconstructs the released prices, supports and power summary, validating all signatures before returning.

## 2026-12-12 · Joint ranking diagnostic

[40653](2026-12-12_discovery_inverse-view-grade.md) reproduced 40503/04. Half discounts .56020 history and .75541 prospective. Anchor discounts .56179 and .75484, simultaneous paired differences +.001586 [−.005620,.008792] and −.000575 [−.005806,.004655]. Even the upper quartile by omitted power moved −.00584 and −.00054, contrary to the +.008 point prediction. Full subtraction lost .02571/.02828 against half. Discounting anchor prices beat discounting complementary prices by .01468/.01593 and precursor context by .01368/.01414. Redundant evidence is concentrated in the stronger measured inputs. It was not separable cleanly by this intervention. Within-composition conditional loss under anchor vs half changes .00212+.00862 history and −.01117+.01058 prospective, separating directional and step-size costs. One owner carried 52.8% of the total prospective KL under orthogonal, with maximum logit displacement 65.407. A local projection is unsuited to these unevenly concentrated likelihoods. No new public prediction or promotion.
