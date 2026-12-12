---
date: 2026-12-12
line: discovery
arm: prospective-transport
status: running
result: unknown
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
