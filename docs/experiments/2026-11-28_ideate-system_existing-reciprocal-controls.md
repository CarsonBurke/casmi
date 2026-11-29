---
date: 2026-11-28
line: ideate-system
arm: existing-reciprocal-controls
status: completed
result: 'W1 28, H1 2, NP500 0 owner-disjoint exact-formula shared-adduct reciprocal pairs on identical nominated ik14 drawings. Requiring both drawings in both top 25 nominations gives 8, 1, 0. All below the 72 error-pair design before method and copy guards.'
topics: eval-protocol, shortcut-leakage, decision-layer-2q
---

## 2026-11-28 · Prediction before archive census

Find distinct held owners with the same neutral formula, at least one shared adduct, and each owner's true metric key present in both frozen candidate lists as a shared literal ik14. Count maximum owner-disjoint pairs separately in the W1, H1 and NP500 lists. The pairs measure an optimistic archive inventory. Observation availability, exact shared processing, independence from copy closure and competitor severity still restrict eligibility. Use no score to establish the pair roster. Compare to published TRAIN-only coverage, 21 fit and 2 read pairs after identical-acquisition filtering, and to the projected 72 error pairs plus 138 first-correct controls for certifying +.01. [Prior guard census](2026-11-20_legacy_symmetric-two-owner-isomer-coverage-and-natural-admission.md) · [Design sizing](2026-11-28_ideate-system_reciprocal-challenge-size.md)

Predict fewer than 30 disjoint pairs in each archive under the literal guard (P=.75), at least one W1 pair surviving it (P=.80), and fewer than 10 H1 pairs (P=.85). Kill archive reuse for the powered decision if all archives individually have under 72 pairs before severity and acquisition guards. Continue to distinguish physical identifiability from an inadequate archive.

Minimum work is three passes over formula/owner metadata and six narrow key columns, plus matching in small formula groups. Forecast <10 CPU-s and <.6 GiB RSS. No scoring, fits, GPU or H2.

## 2026-11-28 · Measured archive inventory

| Primary candidate tape | Owners | Formula only | Common adduct, disjoint raw scan IDs | Mutual exact keys | Mutual shared ik14s | Both top-25 by nomination |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 all archived primary | 2,750 | 290 | 228 | 32 | 28 | 8 |
| H1 K128 | 154 | 11 | 5 | 2 | 2 | 1 |
| NP500 K128 | 500 | 0 | 0 | 0 | 0 | 0 |

Each column is a maximum-cardinality owner-disjoint matching, recomputed after the indicated filter. Table W1 is the larger available archive, giving additional latitude to the ceiling; it is not the 1,713-owner W1 disjoint serving contrast. The two exact candidate keys must occur in both lists in the observed formula lane, with common ik14 for each key. Exact ik14 is a connectivity-level drawing identifier, not a stereochemical identity or a common energy/instrument certificate. No fit-closure or physical copy-independence claim follows from unique IDs. All 28 W1 mutual pairs can already be matched inside a recorded family; H1 has one such pair. NP500 primary contains no two distinct measured truths with the same formula at all. NP500's zero under official permutation in cycle 16 is structural to this roster, not an unfortunate draw.

All preregistered events held. Brier .042 on three calls. Even pooling all three vintage ceilings gives at most 30 owner-disjoint pairs before guard, severity or family deduplication. The hypothesis that the current tapes can power the reciprocal release decision is killed. A deliberately chosen, acquisition-certified W1 subset can still expose large reversals as a pilot. The experiment measures inventory and provides no board gain estimate. Measured .43 CPU-s and .188 GiB RSS. [Code](../../data/tmp/ideate_system_20261128/reciprocal_inventory.py) · [Digest bindings and matching inputs](../../data/tmp/ideate_system_20261128/reciprocal_inventory.json)

Failure locus: inputs. Existing primary panels lack enough separately measured same-formula owners with both exact drawings in both candidate lists. Guaranteed eligibility is lower still after independent acquisition and copy closure.
