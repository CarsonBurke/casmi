---
date: 2026-11-28
line: ideate-system
arm: recurring-incompatible-peaks
status: completed
result: 'Cross-family frequent peaks cover 466/1,713 W1 (27.20%; placebo mean .98%) and 61/154 H1 (39.61%; placebo 7.47%) at ≥2% TIC. Zero W1 and H1 owners have ≥2% recurring TIC that fails the isotope-capable formula box. No score lever on this support.'
topics: instrument-shift, spectrum-density, forward-model, eval-protocol
---

## 2026-11-28 · Prediction before replay

Reuse the signed W1/H1 physical scans under their verified in-window preprocessing. Divide distinct physical owner families into two fixed hash halves. In each half and known (domain, library source, polarity) block, find the eight most common .01-Da rounded bins of bright (≥5% base peak), below-precursor (−3 Da) peaks, requiring at least ten distinct owners per bin. Each held owner sees only bins selected from the other half. Compare exact matches within .006 Da and four controls shifted ±.027 and ±.039 Da. No truth formula or rank enters this selection. Report missing acquisition blocks.

After selecting recurrence, read the matched owner’s true formula and the exact generous isotope-capable lattice from the ceiling audit. Consider only scans whose observed precursor and recorded adduct agree with that formula to native tolerance. Report whether an admitted scan has at least 2% TIC at recurrent peaks and whether that mass survives as incompatible with the broad box. This is a truth-side audit of possible contamination, not a deployable detection policy. It can also identify unmodeled states, reported metadata errors or unsupported isotope orders. Price perfect W1 C1/C2 promotion from ranks 2–5 for owners with ≥2% incompatible recurrence. Compare the unchanged H1 K128 as an acquisition sensitivity.

Predict true-window recurrence occupancy exceeds sidebands on W1 (P=.95), that ≥2% of W1 owners show at least one qualifying incompatible scan (P=.40), and that W1 weighted top-five eligible regain is under .01 (P=.80). If the upper bound is below .01, kill the dedicated hard-masking route at this fixed bank size. A live masking study would require independent permitted witness data, validated domain transfer and a counterfactual actual score read.

The analytic floor is the original scans plus per-source eight sorted bins and a small subset of isotope-lattice lookups. Forecast 6–50 CPU-s, .55–1.1 GiB process RSS, one CPU, 3.5 GiB cap at priority 2, no training or GPU. H2 sealed.

## 2026-11-28 · In-window background test

| Panel | Recurring signal ≥2% of scan TIC | Shifted control coverage | Recurring formula-incompatible signal ≥2% of scan TIC |
| --- | ---: | ---: | ---: |
| W1 disjoint, 1,713 | 27.20% [24.72,29.72] | .98% [.74,1.23] | 0/1,713 |
| H1, 154 | 39.61% [30.87,48.43] | 7.47% [5.12,9.97] | 0/154 |

Twelve W1 condition/fold cells and two H1 cells supply an opposite-half frequency bank. Of 4,046 admitted W1 scans, 2,748 see a bank and 2,718 also pass observed precursor compatibility with the truth formula. The H1 denominators are 1,668 and 1,023 for both the bank and mass consistency. Outside the broad isotope box, no admitted target scan in either panel meets the true-offset TIC trigger. H1 shifted controls average 0.32% owner coverage for incompatible recurrence. The W1 class-weighted top-five promotion from this trigger is exactly zero on the tested archive.

Frequent peaks are physically compatible with the truth's elemental envelope in this aggregate sense. A compatible mass can still have a nuisance origin. The evidence does rule out this fixed, stringent recurrence-as-incompatibility filter as a +.01 intervention. The density enrichment and small regret predictions held, while the ≥2% incompatible owner incidence missed. Cycle Brier .068. MLQ 29915 used 5.44 CPU-s, 1.27 GiB process RSS, .57 GiB scoped anon and 1.71 GiB including cached files. Process RSS exceeded the 1.1 GiB estimate, while the shared host cap held. [Code](../../data/tmp/ideate_system_20261128/recurring_peaks.py) · [Archive binding and data](../../data/tmp/ideate_system_20261128/recurring_peaks.json)

Failure locus: inputs. Physical compatibility and recurrence offer no independent positive-control evidence of nuisance attribution for the selected peaks. Dropping recurrent peaks would discard likely useful chemistry and has no supporting rank result here.
