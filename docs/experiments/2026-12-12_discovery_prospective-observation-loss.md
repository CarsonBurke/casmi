---
date: 2026-12-12
line: discovery
arm: prospective-observation-loss
status: completed
result: "400 visible inputs. 96 slots preserve 8.74% of reciprocal energy pairs. Extra events separate 8,378/27,297 tied same-formula binary signatures, only 0.288% of all pairs."
topics: architecture, inverse, speed, eval-protocol
code: scripts/discovery/prospective_observation_loss.py, scripts/discovery/prospective_event_loss.py
scratch: data/tmp/discovery_prospective_observation_loss_20261212/
---

## 2026-12-12 · What does the actual submission discard?

Records search for 96, lossless, projected and ion found [the receiver and exposed rosters](2026-12-12_discovery_observed-ion-tail.md), [all-product likelihood](2026-12-12_discovery_composition-evidence.md), [selective chemistry](2026-12-12_discovery_observed-search.md) and [39303 actual deployment](2026-12-12_discovery_observed-path-serve.md). No end-to-end measurement of this question on the 400 visible placeholders. Use only 400 unlabeled measurements and their frozen deployment candidate projection. No outcomes, model fitting, cohort selection, reserve, promotion or score predictions. Test statistics are descriptive. No query-specific changes to any production output.

The product likelihood sees every supported positive product but only predicts per-formula adjustments. The sparse structure retrieval pools weighted bins and caps each channel. Early and path readers consume the per-owner 96 ion tuples selected for maximum scan coverage followed by normalized intensity. Compare original positive observations to each stage, including acquisition metadata, frequency collisions in the two fine sparse channels, repeated observations at separate energies, and cross-adduct recurrence. Use the exact measured 39254 recurrence rule with a shifted null. For different carriers within an owner require same-polarity monomers and neutral precursor agreement within max(.004 Da, 20 ppm), test invariant fragment and invariant neutral loss separately with no fitted labels. These are measurement relations, no chemical claims.

Construct a witness of irreversible loss by shifting one omitted repeat by >5 ppm on a four-decimal grid within its fine m/z and loss bins. Require the complete sparse vector, 96 tuples and precursor axis to be bit-identical and a repeated pair to vanish. Preserve ordering, intensities and other masses. Never score this synthetic change. It witnesses identity-reader inputs, not the formula branch, and puts no bound on prediction accuracy. Expect 0 unsupported scans, <30% same-adduct reciprocal fragment pairs fully retained, ≥20% both missing with neither fine m/z token observed, and ≥50/400 independent witnesses.

Compute this once over 400. CPUjob 2 CPUs 3 GiB 62s. Expect 7–23 CPU-s (.0064 CPU-h), .85 GiB anonymous and 1.5 GiB RSS vs floor 4 CPU-s for imports and authenticated arrays. Fixtures 2 CPUs 3 GiB 32s <.003 CPU-h and .75 GiB vs .3 CPU-s and .15 GiB imports. No GPU.

## 2026-12-12 · Additional structural observations

Freeze the actual 400 × 128 physical candidates from 39303 and issue append-only incidence pages on every omitted occurrence. The base and additional views follow [39332](2026-12-12_discovery_observed-ion-tail.md), retaining exact carrier choice, isotope and observation identity. For each candidate form a binary signature indexed by measured occurrence and event family (one or two boundary). Among same-formula pairs, count identical base signatures now split by added measurements. Separate additions repeated at different energies, and events with no retained counterpart. Measure how much of the effect is available after one more page. These signatures discard intensity, learned discrimination between explanations and overlap between measured scans. They bound a binary support model only. Expect ≥10% of originally indistinguishable pairs to split, ≥25% of those by repeated ions, and <5% of all same-formula pairs to gain their first distinct signature this way.

Price a complete measured CPU pass on existing drawing and cut arrays. Count appended memory and incidence volume, report only analytic reads or arithmetic for the actual CUDA path. CPUjob 3 CPUs 5 GiB 125s, 18–68 CPU-s (.019 CPU-h), 1.8 GiB anonymous/3.5 GiB RSS vs floor 6–16s from 39332 scaled by page count and imports. Profile first real page block and reuse. Zero GPU. No generation or ranking.

Direct raw positive widths and above-precursor margin check requested before interpreting training clipping. One pass <1 CPU-s (.0003 CPU-h) and <.2 GiB vs .2 CPU-s/.04 GiB imports and arrays. Expect some lists above 512 and some measured ions >PMZ+2.

## 2026-12-12 · Actual visible projection

Quick raw inventory .55 CPU-s/.119 GiB. 39674 passed both fixtures, 39684 reproduced 400 raw owners and 1,213 supported scans with all 400,707 positive peaks, 189,301 formula choices and 53,840,157 reachable rows. 345 multi-scan, 150 with several precursor m/z values, 108 with several reported adducts. 235 scans exceed 512 peaks, median 230, P95 977, maximum 3,259. 418 scans include 1,253 measured peaks above precursor +2 Da, maximum +2.1846, up to 16 per scan. 150 scans meet both criteria. The training preparation would remove 85,551 peaks in 503 scans on 288 queries. The original placeholder observations are *not* already clipped this way. Any other upstream preprocessing is unknown.

All scans have collision energy, 298 have multiple energies. The acquisition reader drops instrument, raw energy and units, reported polarity and absolute base-peak intensities. Energy in eV is preserved as a list. Polarity is derived from adduct. 139 owners span over 10× absolute base-peak intensity across scans, 45 over 100×. Relative-normalized spectra can coincide at very different absolute yield. The abundances need not share exposure time or sample concentration, so the missing scale cannot be assumed calibrated across acquisitions.

| Production projection | Available | Represented |
|---|---:|---:|
| Per-owner 96 slots, measured occurrences | 400,707 | 36,795 (9.18%) |
| Total normalized scan current | 1,213 | 1,140.33 (94.01%) |
| Reciprocal fragment pairs at different energies | 145,876 | 12,753 (8.74%) |
| Same rule with 0.0112334 Da shift | 14,364 | 165 |
| Distinct owner and mass bins | 184,735 | 46,880 |
| Distinct owner and loss bins | 168,401 | 46,528 |

Every scan retains at least one slot. Of 145,876 pairs, 124,149 miss both slots, 79,506 also lack either fine m/z bin, 71,471 lack either fine channel for *both* endpoints. 27,935 of 46,880 retained fine m/z bins merge observed masses more than 5 ppm apart. In the 66 eligible different-adduct scan comparisons, 201 reciprocal fragment matches vs 153 shifted and 62 neutral-loss matches vs 89 shifted give little support for indiscriminately promoting cross-adduct recurrence. No inference about individual formulae follows from those counts.

One observed repeat endpoint moved beyond 5 ppm while preserving both fine bins on 308 owners. 298 kept exactly the full signed sparse structure representation, precursor measurements and 96 ion tuples. 251 of these lost a repeat pair whose two endpoints were already outside 96. The whole product-ion likelihood consumes all supported peaks before emitting a shared adjustment per formula, so this is a concrete ambiguity for the structure readers conditional on menu, not proof of unchanged end-to-end rank or an accuracy bound.

[Input receipt](../../data/tmp/discovery_prospective_observation_loss_20261212/input/receipt.json) 86b8293e6a416d2a8dd1232f08d4531e01a6464c22e7de26a7b9969ad7124358. 3.88 CPU-s, 1.091 GiB RSS, .599 GiB anonymous. No modified scan or answer persisted.

## 2026-12-12 · Measured incremental K1/K2 incidence

39740 passed both fixtures. 39743 reused the exact 39303 400 × 128 menu, 574 carrier-specific rows, K1/K2 archives and all extra original observations. Identity is an exact *binary* signature per measured occurrence and path family, among menu members with the same elemental composition. All 400 owners contributed pairs. 2,912,962 pairs, 27,297 equal on the prefix, 8,378 now distinct across 350 owners (30.69% of equal, 0.288% of all pairs). Recurrent additions were sufficient for 5,825 distinctions, including 3,845 using only recurrent endpoints with no retained partner or corresponding fine sparse token. Shift-matched occurrences alone split 1,611. The first additional 96 slots split 3,883. The extra measurements without the retained 96 already distinguish 2,666,963 pairs (91.55%). These denominator checks support the original forecasts.

Extra binary distinctions are possible in many queries. Far more common are additional measurements informative among structures that already have distinct signatures. A binary support distinction can be wrong or irrelevant. Distinct explanations for the same occurrence also differ in isotope choice, topology and rate, all lost in this binary proxy. Focusing solely on making binary signatures unique misses the larger reliability and ordering problem.

* Extra 363,912 observed occurrences, 212,324 with a matching event somewhere in the menu. 209,316 support a nonempty proper subset of candidates. 2,608 support exactly one, including 1,733 unambiguous energy repeats by the 39254 relation.
* Prefix 614,991 / 3,734,578 K1/K2 events. Additional 2,289,352 / 20,399,496, preserving the original menu, first-event geometry and carrier interpretation. 3,976 extra physical pages and 5,496 extra virtual rows. Repeating full graph evaluation per page would unnecessarily create 508,928 additional molecule slots. Chemical states and integral are per original candidate. Sum all measured assignments at joint occupancy before normalization, since path feedback crosses occurrences.
* Additional measured-event linear layers cost 25.465 billion multiply-accumulates vs 5.025 billion originally. K1 counts 1,856 per record for observation, event twice, send and receive. K2 counts 1,040 for product, mark and secondary. Excludes graph, reduction, padding, launch overhead, classification, gradient and exposure. No GPU timing inferred. Complete 39332-style incremental page layout 255,259,352 bytes. A naive per-event 32-bit original occurrence index costs more (295,364,632 bytes with offsets), so retain page-local IDs.
* Full CPU processing including input checks, masking and analysis 15.82 CPU-s, 1.39 GiB RSS and .869 GiB sampled anonymous. First 64 virtual increments contained 52,515 K1 and 391,325 K2 events in .662 CPU-s including neighboring prefetched work. Signed binary masks retained only for descriptive audit. [Incidence receipt](../../data/tmp/discovery_prospective_observation_loss_20261212/incidence/receipt.json) f400ba9a788c0b12a5804edcbe76b031deabd1738f083a8658312b7d4cc1a722. Total input and support 17,118,684 bytes including directories.
