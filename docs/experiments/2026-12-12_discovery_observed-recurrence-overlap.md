---
date: 2026-12-12
line: discovery
arm: observed-recurrence-overlap
status: completed
result: "40498/96 differing omitted peaks in 632/1,227 prospective and 103/511 historical isomer pairs. Location favors truth .592 [.540,.643] / .553 [.427,.680] there, common penalty .364/.388. 57/69 and 17/18 improved wrong posteriors remain wrong."
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_recurrence_overlap.py
scratch: data/tmp/discovery_observed_event_20261212/recurrence_contrast_issue/
---

## 2026-12-12 · Do competing physical isomers support the same omitted signals?

Search for recurrence, observed-product-event and observed-tail-contrast found [40170 omitted recurrent routes](2026-12-12_discovery_recurrence-routes.md), [40259 grouping](2026-12-12_discovery_recurrence-batch.md) and [40405/08 products contrast](2026-12-12_discovery_observed-product-event.md). Centered scores gain little overall, although owners with 100+ opportunities gained .0069/.0067 RR against erasure. Test whether competition between high-ranked isomers leaves any usable location information, whether the model points the right way and whether existing margins overwhelm the change.

Use only the two exposed raw products populations. Verify 40380 prices, 40403 phase controls and 40405/08 grade receipts before loading the same outcome labels. No fitting, promotion or protected roles. Primary rivals are the strongest under either quality or conditional normalized within the answer formula, matching the prior read. Also show the fixed strongest catalogue rival and the strongest under quality alone. Verify the earlier primary selection numerically. Score every retained answer with at least one isomer, 1,227 prospective and 511 historical, one vote each. Other owners did not contribute such comparisons.

Follow signed 40170 virtual positions to each answer and rival and use 40259 candidate-by-component-by-window buckets to avoid route aliases. Report measured and displaced coverage, intersection, one-sided support and the measured count contrast after subtracting the average displaced contrast. At fixed 40362 parameters compare that count sign to the learned location score and the learned net change vs erasure. Use half credit on ties, absolute 1e−5 for scores, exactly zero for discrete count contrasts. Report sign preference, directional agreement, shifts vs erased physical and full posterior margins for all eligible, pair-exposed and measured-different cases. Include owners where an informative-looking score cannot overcome an opposing existing margin. Report paired 8,192-draw family bands on the primary preference contrasts. The choice of rivals using a learned decision can bias directional diagnostics. These are complementary controls on fixed scores, not measures of causal signal content.

Predict at least half of isomer pairs have no differing measured component, including those with no support. Among pairs with differing measured support, expect ≥55% preference for truth by count after displacement correction, and ≥60% directional agreement of count and learned location where both signs are nonzero. Expect at least 80% of wrong erased posterior preferences receiving a positive change remain wrong. The alternative is that measurement-specific evidence is too weak or noisy even to prefer the correct drawing.

CPU fixtures via cpujob 1 CPU 2 GiB 36s, .003 CPU-h .6 GiB anonymous vs 40371 9s and .55 GiB. Two cpujob reads, 2 CPUs 5 GiB 52s .006 CPU-h each, 3.2 GiB RSS 1.7 GiB anonymous vs grade 16–17 CPU-s 1.2–1.4 GiB anonymous and 40294 carrier projection 4.6 CPU-s both roles. Read only selected incidence addresses and their sparse support in memory, preserve the hashed source files. No GPU use.

### 2026-12-12 · Route multiplicity control before readout

The [reader](../../src/casmi/inverse/recurrence_contrast.py) sums over directed assignments within each component and window before taking logs. On identical signed opportunities also show displacement-corrected assignment count and distinct-bucket count divided by same-formula supporting candidates. Multiple assignments need not be independent. Compare their directional agreement with model location preference, and check how often the common penalty disfavors the drawing with more assignments across all three windows. Expect >60% such agreement where defined. These additional signs have no fitted parameters.

### 2026-12-12 · Learned location evidence points correctly more often than the combined update

[40495](../../tests/test_discovery_observed_recurrence_overlap.py) passed five fixtures, 8s .55 GiB anonymous. [40498 prospective](../../data/tmp/discovery_observed_event_20261212/recurrence_contrast_issue/prospective_overlap.json) 13c8f89657057e68832a9c7ea1a0dddbcc400ba59ef9b064fd0bc1cc74079060 used 14.70 CPU-s, 2.97 GiB RSS and 1.38 GiB anonymous. [40496 history](../../data/tmp/discovery_observed_event_20261212/recurrence_contrast_issue/history_overlap.json) 9d2e6f31d7606e923b811cc2e54933b199220cf86c0ecc0cfd6c25fcaff272db used 17.52 CPU-s, 3.00 GiB RSS and 1.33 GiB anonymous. Both matched 40405/08 exactly for all physical and posterior sign preferences and flips against the original and symmetric rivals. Saved only 123,599 bytes of aggregate diagnostics.

| Strongest symmetric isomer comparisons | Prospective | History |
| --- | ---: | ---: |
| Eligible owners | 1,227 | 511 |
| At least one support in any window | 847 | 169 |
| At least one measured support | 833 | 158 |
| Identical nonempty measured support | 201 | 55 |
| Differing measured support | 632 | 103 |
| Shared measured component count | 10,608 | 1,154 |
| Answer-only measured count | 3,129 | 295 |
| Rival-only measured count | 2,899 | 305 |

The prediction of identical or empty support on at least half the pairs held historically but narrowly missed prospectively (48.5%). Among differing measured supports, 632 / 90.7 effective families, the next table gives truth preference with half ties. Family bands in each role are simultaneous across eight signs in that stratum, separately from other strata. A preference of .5 is neutral.

| Sign of change | Prospective | History |
| --- | ---: | ---: |
| Measured component count | .552 [.502,.602] | .519 [.403,.636] |
| Count less mean displaced | .536 [.484,.587] | .553 [.433,.674] |
| Same corrected count weighted by inverse same-formula support | .505 [.452,.558] | .553 [.430,.677] |
| Corrected directed assignment count | .515 [.464,.566] | .553 [.431,.676] |
| Learned location | .592 [.540,.643] | .553 [.427,.680] |
| Learned common penalty | .364 [.313,.415] | .388 [.266,.511] |
| Net update vs erased | .568 [.516,.620] | .563 [.437,.690] |

The two learned components are correlated, so sign percentages do not add. Location agrees with the corrected component direction 463/601 and 70/95, with corrected path counts 446/599 and 68/97. The penalty disfavors the candidate with more total assignments 379/595 and 68/95 times. On the 201/55 comparisons with equal nonempty measured support, location preference falls to .507/.500. Base selection matters. Substituting the strongest frozen quality rival gives .608/.577 on differing support, and the strongest pre-reader rival gives .656/.680.

On differing measured support, mean absolute changes .515/.473 compete against mean absolute erased margins 7.26/6.27 and mean absolute pre-reader margins 3.48/3.87. Of 126/32 wrong erased posterior choices, 69/18 move toward the answer and 57/17 of these remain wrong. Posterior flips were 12 wins to six losses / one win to three losses, physical flips 19 to 14 / three to six. The base price can help. It overturns wrong conditional physical evidence on 76/11 pairs while reversing correct evidence on 42/10.

Thus the added location signal is often in the right direction on prospective, but concentrated in a subset and usually smaller than existing margins. Inverse support counts alone are a poor explanation. [40474/40519](2026-12-12_discovery_recurrence-link.md) independently find more retained-peak collisions in displaced windows than at center. Since censoring retained peaks is part of the omitted-signal definition, the displacement arms need an eligibility-matched check before attributing a penalty to physical absence. Selection and repeated exposure limit transfer claims. None of these reads fit a scale or change scores.
