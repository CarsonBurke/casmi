---
date: 2026-12-12
line: discovery
arm: prospective-transport
status: completed
result: "Closed 376 and 375 chemistry-disjoint units, 46 genuinely unindexed and 130 upper-bound reference-supported in each. Study MDE .051–.062. Neither cohort has explicit timsTOF. No model scored."
topics: eval-protocol, dev-panels, instrument-shift, prior-shift, shortcut-leakage
code: scripts/discovery/prospective_seal.py
scratch: data/tmp/discovery_prospective_transport_20261212/
---

## 2026-12-12 · Private assignment for a new natural-product stress comparison

The [capacity census](2026-12-12_discovery_prospective-capacity.md) reports 751 non-overlapping units tied to new formulas on two external acquisition sources. Records search for transport, paired and coverage found [historical paired transfer](2026-12-11_board_paired-deltas.md) and [panel power](2026-12-11_board_panel-power.md). Prior cross-family residuals and [acquisition shift](2026-12-11_board_acquisition-shift.md) preclude treating this score as a leaderboard estimate. This tests extrapolation to new chemistry on GNPS and MassBank. The primary denominator keeps the complete original raw scan group of each selected identity including unsupported carriers, database absences, legacy-filter failures and out-of-support measurements.

Consent from lead for private assignment only. Both folds stay closed. No score access, public query release, training on either fold, or inspection of any other reserve. Future use requires separate joint registration of an exact model pair, training and donor provenance, preprocessing, output and validation hashes, scoring key, missing-output treatment, primary endpoint and read policy. Never use study outcomes to request a new random assignment of either cohort.

Start from 38937's fixed candidate table. Eligible GNPS or MassBank measured groups have NP score >0 or confirmed COCONUT/LOTUS membership, no formula overlap after dropping terminal charge signs against TRAIN and exposed groups, no overlap with the [first 1,438](2026-12-12_discovery_prospective-raw.md) or their families, and no historical exclusion. They passed 38889 physical and 38937 alternative-drawing controls. Verify no same-identity donor collision across independent units, including transitive raw and canonical key equivalences throughout library_open_v2, common recordings and cross-unit processed contacts among same-identity donors. Where a contact spans multiple units, prohibit the entire contacted donor component in any future reference arm. Pre-screen all potential units before drawing, independent of assignment. A newly found owner equivalence stops assignment for protocol review. No direct donors are approved for use by this assignment.

Count one unit per transitive connected component of families and elemental formulas. For every unit uniformly select a distinct chemical identity. For a selected identity uniform over its available source groups avoids overweighting multiply represented molecules. Make adjacent pairs within source × chemistry (unindexed, verified NP with pc_literature ≤10, verified NP >10, other listed NP-like) sorted by alternate-reference support, polarity, mass and scan count. Pair odd remaining units globally. Orient each pair and any unpaired final unit independently with probability 1/2. This yields 375 and 376 units without assigning an odd leftover deterministically. Unconditional inclusion for each raw group into each arm equals 1/(2 × number of identities in its unit × sources for that identity). Preserve probabilities, first and second moments, and each selected group's complete scan positions under custody. Use fresh private entropy once and record a commitment to the replayable draw. Neither source hints nor assignment metadata may be seen by a future predictor.

I predict ≥36 unindexed, ≥85 weaker and ≥121 stronger groups per arm, ≥110 possible alternate-source reference identities, ≥315 with neutral mass in 157–1,159 Da, median mass ≥400 Da, and at least five unsupported-only groups. Profile power under paired SD .35 and .43 (historical reference only) at normal two-sided 5%, 80% power. Quantify effective n under several deliberately different unindexed weights, without fitting any leaderboard labels. Source, CE, instrument, polarity, adduct, carrier, range, literature, database and alternate-reference support are design qualifiers only. No hypothesis testing authorized.

For verification and assignment, 2 CPUs 5 GiB 40s. Minimum one aggregate incidence pass over aliases, candidate donor positions and physical queries, matched contact scan plus private digest, ~2.5 CPU-s/.3 GiB from 38859 and 38889. Forecast 5–14 CPU-s (.0039 CPU-h), .9 GiB anonymous, 3.0 GiB RSS. Fixtures 2 CPUs 3 GiB 25s, ~.002 CPU-h/.48 GiB vs import floor .3 CPU-s/.15 GiB. Zero GPU. The motivating claim remains [raw acquisition frame](../ideas/raw-acquisition-frame.md).

### 2026-12-12 · Eligibility before assignment

39050 passed three fixtures. 39052 [preflight](../../data/tmp/discovery_prospective_transport_20261212/preflight/proof.json), SHA-256 f0c068d21e2e25dc1e66c424f1470a93aad7d7ab10cd513288811113c99ae451, 10.81 CPU-s/1.74 GiB RSS/.98 GiB sampled anonymous. 5,597 raw scans, of which 103 lack a store row and zero are labeled timsTOF. There are 13,818 physical records for the owner identities (12,449 high resolution with recognized adduct), 9,173 in a recording component containing a query. This includes every possible query group before one per unit is chosen. 900,824 precursor-near tests and zero recording components cross the 751 units under the exact and processed criteria. Alias paths through all 413,901 open-library identities found no unit or protected intersection. This does not rule out independent acquisition similarity, different provenance under identical metadata or contacts in a broader entropy guard. Any future reference arm must preclude same-source, processed, entropy and adduct-shifted copies using its actual policy. No raw observations or physical IDs released to predictors.

For the aggregate design profile include unindexed weights .15, .25 and .39. Add a mass/count sensitivity to quantify loss of support without instrument matching, following the [acquisition projection](2026-12-11_board_acquisition-shift.md). Restrict neutral mass 157–1,159 Da, scans 1–16, fit minimum divergence from uniform with 50% mass ≤348, no more than half with fewer or more than three scans, and mean scan count 3.75. Report effective n or infeasibility. Explicit timsTOF support cannot be reconstructed by this projection. No synthetic observations. Record mass, count and selection probabilities, adduct, CE and role indicators under custody. Keep public summaries marginal. I expect <240 effective units after mass and count matching alone. Assignment costs one verification of the existing narrow projection and the keyed permutation ~.3 CPU-s/.16 GiB, forecast .6–2.5 CPU-s (.0007 CPU-h), .5 GiB RSS for imports and bounded arrays, 2 CPUs 3 GiB 20s. Validate signed receipt and replay privately once under the same bound. Focused tests 2 CPUs 3 GiB 25s as before. Generate one draw commitment once only, retain it for any recovery, no model output and no GPU.

### 2026-12-12 · Custody commitment before any release

39088 passed eight fixtures. 39090 [closed assignment](../../data/tmp/discovery_prospective_transport_20261212/sealed/design.json), SHA-256 af974e0ca928507525ab5c2236cf1e16651207c56d64f41654ebc815a7cea56b. 3.62 CPU-s/1.03 GiB RSS/.58 GiB sampled anonymous, above the 2.5 CPU-s/.5 GiB forecast. Scope after imports .015 CPU-s. Verification imports the same chemistry and spectrum dependencies for exact code binding, so update its forecast to 3.7 CPU-s/1.05 GiB RSS without changing admission. No reroll or search results.

### 2026-12-12 · Independent units sealed

39099 [verifier](../../scripts/discovery/prospective_seal_check.py) reproduced every assignment byte, checked unchanged protocol, embargo, acquisition and code digests, audited disjoint donor components and rechecked closed status. 4.48 CPU-s/1.00 GiB RSS/.54 GiB sampled anonymous. 39101 passed nine fixtures. To verify run python -m scripts.discovery.prospective_seal_check under cpujob as above. The [preflight](../../scripts/discovery/prospective_control_check.py) and [assignment](../../scripts/discovery/prospective_seal.py) producers refuse existing publications and are never part of a training or inference job. [Assignment summary](../../data/tmp/discovery_prospective_transport_20261212/sealed/design.json) is the sole public interface. The signed source and position arrays, one entropy draw and cohort allocation stay private. Both cohorts are locked. No observations, labels or model comparisons have been issued.

| Qualifier | Study | Repeat |
|---|---:|---:|
| Disjoint units | 376 | 375 |
| GNPS / MassBank | 342 / 34 | 341 / 34 |
| Unindexed / weak NP / stronger NP / other listed | 46 / 107 / 155 / 68 | 46 / 108 / 154 / 67 |
| Missing own formula in physical inventory | 25 | 23 |
| Raw scans / absent from physical store | 2,118 / 31 | 1,895 / 40 |
| Positive only / negative only / both | 279 / 16 / 81 | 280 / 16 / 79 |
| Any protonated or deprotonated / any sodium | 342 / 117 | 323 / 103 |
| No supported carrier | 3 | 13 |
| No numeric CE / any base below 1,000 | 342 / 139 | 341 / 144 |
| Alternate reference / same polarity / same adduct | 130 / 118 / 109 | 130 / 116 / 108 |
| Orbitrap / qTof / ToF / mixed instruments | 115 / 89 / 58 / 76 | 109 / 82 / 59 / 69 |
| Explicit timsTOF | 0 | 0 |
| Neutral mass below 157 / 157–348 / >348 to <550 / 550–1,159 / >1,159 | 14 / 60 / 177 / 105 / 20 | 16 / 66 / 167 / 110 / 16 |
| Median mass Da / median scans / mean scans | 473.24 / 3 / 5.63 | 473.17 / 3 / 5.05 |
| More than 16 scans | 23 | 16 |

Unindexed means no verified equivalent key in the pinned physical catalogue after resolving candidate skeletons, not a database-masking intervention. The verified NP strata require COCONUT or LOTUS membership on an exact-key physical drawing. Weak uses maximum supporting PubChem literature count ≤10. Alternate references are an upper bound before role and deployment-policy vetoes. The study has three unsupported groups against a prediction of at least five. Their observed imbalance with the repeat is retained. All other allocation-count predictions held.

Per-group probabilities of assignment to each cohort range from .0625 to .5. The natural design samples one distinct identity per connected unit and one of that identity's sources. The resulting component-weighted sample gives less representation to owners in larger connected clusters than an owner-source census would. For the latter sensitivity alone, weights are inverses of the recorded inclusion probabilities. Within the component estimand, a nominal equal-weight analysis is conditional on each realized arm. The exact unconditional estimator of a component-balanced mean is twice the sum of sampled unit scores divided by 751. The distinction arises from the odd leftover, not from model performance.

| Planning sensitivity | Study effective n | Repeat effective n | Study detectable paired change, SD .35 / .43 |
|---|---:|---:|---:|
| Selected units | 376 | 375 | .0506 / .0621 |
| Reweight to all eligible owner-source groups | 289.1 | 294.9 | .0577 / .0709 |
| Unindexed share .15 | 373.3 | 372.4 | .0507 / .0623 |
| Unindexed share .25 | 326.5 | 325.9 | .0543 / .0667 |
| Unindexed share .39 | 225.5 | 225.4 | .0653 / .0802 |
| Match host mass and count margins only | 178.0 | 199.6 | .0735 / .0903 |

These normal approximations are for one paired design, with two-sided 5% level and 80% power, holding the paired SD fixed solely to show loss from concentration. At .43 paired SD the study has .272 power for .030 and .772 for .060. The unindexed cells alone contain only 46 observations each. An apparently large difference there can be driven by a few owners. No additional model pair or endpoint is licensed by this exercise. Paired uncertainty in a later read must preserve the entire chosen unit and all imposed weights and multiplicity.

The [organizer margins](2026-11-28_kaggle_board-protocol-cell-panel.md) describe the full scoring population. Only 323 and 328 assigned groups respectively meet even the mass and count ranges. Imposing the published median mass, median count and approximate 3.75 mean among those groups costs a further 145 and 128 effective units. Zero explicit target instrument matches means no empirical source-density ratio can identify transfer to the leaderboard. Formula novelty, database provenance selection and exposure screens alter the chemical distribution as well. Measure one frozen, separately registered paired contrast on the study only. Any repeated test requires independent registration and a decision on how to control selection. Do not average the cohorts to claim a new leaderboard forecast.

### 2026-12-12 · Independent code review and limits

A separate code-only review verified inclusion probabilities and cross-unit recording closure. The two cohorts are disjoint in chemistry and checked recordings. Their matched construction induces dependence between cohort profiles. A repeated experiment must account for the assignment, pairing and any selection before the second read.

The assignment veto rules out cross-unit contacts. The donor inventory intentionally retains same-unit records, including original acquisitions. Its 130 alternate-identity counts are upper bounds from an exact-parent, carrier-filtered preflight. Source names outside the four acquisition codes map to a single other-source value there. A future reference protocol must authenticate their original source and aliases, exclude any same-source evidence or query recording component and recheck copies under the deployed observation transform, including positive raw peaks absent from the cleaned corpus, unsupported carriers and charge- or adduct-shifted matches. Use the full ordered candidate and score receipts from both frozen arms before opening a judge. Until then no same-key donor, competing list, assignment or raw scan is approved for the models.
