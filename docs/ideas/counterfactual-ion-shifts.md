---
idea: counterfactual-ion-shifts
title: Use paired ion shifts to test where a mobile group is attached
status: open
since: 2026-12-11
pitch: Infer attachment sites by predicting which fragments gain or lose an intact group when the site changes, then measuring the direction of spectral support at both predicted masses.
topics: forward-model, generation, architecture
---

# Use paired ion shifts to test where a mobile group is attached

## Claim

Pair alternative attachment sites on the same graph. Each path separating them predicts the mass of the same broken core under both attachments. For an intact moved group, the attached residue replaces one hydrogen. This fixes a signed mass shift without a reference spectrum or the identity of the answer. Model the responses jointly at both masses including competing paths, the precursor spectrum, intact group losses, complementary fragments, acquisition energy and carrier. Infer the direction from the observed peaks and from the expected peaks that are absent. Marginalize over alternative alignments and site assignments. Calibrate on both correct incumbents and justified replacements.

A writer can score where to attach a copied group before enumerating products. A judge can compare the resulting complete structures at the same sites. Generalize with several coupled site moves, substitutions and ring edits via an aligned common core. Learn from genuinely paired measurements matched by acquisition, and score each single acquisition in isolation.

## Attempts

### 2026-12-11: Exact bridge shifts and paired log-ratio calibration

[Endpoint choice](../experiments/2026-12-11_v33_endpoint-choice.md) aligned both graphs by capped bridge components. Predicted displacements with one intact group and shared ion channel were checked on each acquisition in isolation. On 126 held training pairs a signed path model reached .56746 vs .57341 local. Adding shared-anchor and displaced companion log ratios to a calibrated intensity model reached .77183 vs .80754, −.03571 [−.06202,−.01172]. The contrast was smaller on 537 cross-fitted training moves at −.00652 [−.01772,.00378].

Failure locus: inputs. The per-site evidence uses eligibility masks and total predicted intensity, so a single peak can support multiple incompatible reaction assignments. Only 106/252 directions had a co-predicted observed companion. Test allocation of competing paths and missing products before inferring a limit on site evidence.
