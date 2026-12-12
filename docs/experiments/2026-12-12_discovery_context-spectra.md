---
date: 2026-12-12
line: discovery
arm: context-spectra
status: running
result: unknown
topics: inverse, architecture, dev-panels, eval-protocol
code: scripts/discovery/context_spectra.py, tests/test_discovery_context_spectra.py
---

## 2026-12-12 · Is the ambiguity visible in matched raw acquisitions?

Search for isomer-exchange, replicate-noise, spectral ambiguity and transfer-prior found [38122](2026-12-11_discovery_isomer-exchange.md) 169 close pairs with matched acquisition bundles, [37322](2026-12-11_v35_replicate-noise.md) on residuals after copy checks, and [38689–91](2026-12-12_discovery_transfer-prior.md) 1,738 measured reciprocal pairs among 18,038 supplied-composition menus. [38973](2026-12-12_discovery_context-grade.md) showed the new endpoint context separated 14,418 formerly equivalent directed chemical comparisons yet only 923 strict wins and 910 losses. This diagnosis asks whether that population includes distinct measured isomers with noticeably different raw spectra.

Keep every unordered pair with both different owners' true structures on both actual issued menus. No new retrieval or filtering on scores. Exact comparison requires the complete multiset of known library, instrument domain, resolution, polarity, adduct and positive energy vector to agree as in 38122. Secondary comparison allows one shared such protocol. Raw spectra come from the same allowlisted 106,004 TRAIN receiver rows. Reuse the current raw reference entropy matcher on full and precursor-excluded fragments below pmz−1.6 Da. Match scans only within identical complete known protocols. Average all cross-owner comparisons within each protocol, then weight each shared protocol equally. For fragment similarity, exclude scans with no fragment peaks, track missingness and repeat on protocols with at least four fragment peaks per scan. Separately report any GNPS library and any COCONUT/LOTUS ownership using the released public flags. These are diagnostic source indicators, not labels for the competition's historical NP stratum.

Before new outcomes predict 500–900 matched complete bundle pairs, median cross-owner fragment similarity <.50 and <10% ≥.95. Predict under 100 complete pairs with at least one full directed bridge alias. For matched protocols with repeat scans of at least one molecule report within-owner similarity versus between-owner, separately excluding ≥.99 same-query mirrors. Expect few useful repeats. Compare raw ambiguity for aliases, other shared coverage and distinct coverage. Track assignment by the sign of the sum of the two opposed margins (structure-specific additive priors cancel), strict success on both directions and dependence via independent family-pair sensitivity. Predict paired assignment at least .85 on complete pairs and at least .10 lower on median fragment similarity ≥.80 vs <.50. No retraining, answer swaps, hidden, reserve, public data or selection on these outputs. Spectral resemblance does not prove non-identifiability.

CPU-only. Fixtures via cpujob two CPUs, 3 GiB 34s, forecast 5–10 CPU-s (.0028 CPU-h), 1.1 GiB RSS vs ~2s/.45 GiB imports. Complete coverage census before raw comparisons via cpujob two CPUs 4 GiB 41s, ~9–15 CPU-s (.0042 CPU-h), 2.8 GiB RSS vs 6.78s and .80 GiB anonymous in 38938, plus receiver metadata and small pair joins. Include real path timing on a representative disjoint subset before full computation. Final read two CPUs 4 GiB 50s, 14–24 CPU-s (.0067 CPU-h), 3 GiB RSS and 1.2 GiB anonymous vs ~9s and .9 GiB for verified sources and sparse selected raw scans. Keep summary counts and SHA references only.
