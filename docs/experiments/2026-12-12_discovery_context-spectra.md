---
date: 2026-12-12
line: discovery
arm: context-spectra
status: completed
result: "39036. Matched 510 measured isomer pairs. Across 160 full bridge aliases, median fragment similarity .849 vs .280 for distinct coverage. Correct assignments .769 paired but both directions correct .269. Isolated increments donor .716, root .559, paired .500."
topics: inverse, architecture, dev-panels, eval-protocol
code: scripts/discovery/context_spectra.py, tests/test_discovery_context_spectra.py
---

## 2026-12-12 · Is the ambiguity visible in matched raw acquisitions?

Search for isomer-exchange, replicate-noise, spectral ambiguity and transfer-prior found [38122](2026-12-11_discovery_isomer-exchange.md) 169 close pairs with matched acquisition bundles, [37322](2026-12-11_v35_replicate-noise.md) on residuals after copy checks, and [38689–91](2026-12-12_discovery_transfer-prior.md) 1,738 measured reciprocal pairs among 18,038 supplied-composition menus. [38973](2026-12-12_discovery_context-grade.md) showed the new endpoint context separated 14,418 formerly equivalent directed chemical comparisons yet only 923 strict wins and 910 losses. This diagnosis asks whether that population includes distinct measured isomers with noticeably different raw spectra.

Keep every unordered pair with both different owners' true structures on both actual issued menus. No new retrieval or filtering on scores. Exact comparison requires the complete multiset of known library, instrument domain, resolution, polarity, adduct and positive energy vector to agree as in 38122. Secondary comparison allows one shared such protocol. Raw spectra come from the same allowlisted 106,004 TRAIN receiver rows. Reuse the current raw reference entropy matcher on full and precursor-excluded fragments below pmz−1.6 Da. Match scans only within identical complete known protocols. Average all cross-owner comparisons within each protocol, then weight each shared protocol equally. For fragment similarity, exclude scans with no fragment peaks, track missingness and repeat on protocols with at least four fragment peaks per scan. Separately report any GNPS library and any COCONUT/LOTUS ownership using the released public flags. These are diagnostic source indicators, not labels for the competition's historical NP stratum.

Before new outcomes predict 500–900 matched complete bundle pairs, median cross-owner fragment similarity <.50 and <10% ≥.95. Predict under 100 complete pairs with at least one full directed bridge alias. For matched protocols with repeat scans of at least one molecule report within-owner similarity versus between-owner, separately excluding ≥.99 same-query mirrors. Expect few useful repeats. Compare raw ambiguity for aliases, other shared coverage and distinct coverage. Track assignment by the sign of the sum of the two opposed margins (structure-specific additive priors cancel), strict success on both directions and dependence via independent family-pair sensitivity. Predict paired assignment at least .85 on complete pairs and at least .10 lower on median fragment similarity ≥.80 vs <.50. No retraining, answer swaps, hidden, reserve, public data or selection on these outputs. Spectral resemblance does not prove non-identifiability.

CPU-only. Fixtures via cpujob two CPUs, 3 GiB 34s, forecast 5–10 CPU-s (.0028 CPU-h), 1.1 GiB RSS vs ~2s/.45 GiB imports. Complete coverage census before raw comparisons via cpujob two CPUs 4 GiB 41s, ~9–15 CPU-s (.0042 CPU-h), 2.8 GiB RSS vs 6.78s and .80 GiB anonymous in 38938, plus receiver metadata and small pair joins. Include real path timing on a representative disjoint subset before full computation. Final read two CPUs 4 GiB 50s, 14–24 CPU-s (.0067 CPU-h), 3 GiB RSS and 1.2 GiB anonymous vs ~9s and .9 GiB for verified sources and sparse selected raw scans. Keep summary counts and SHA references only.

### 2026-12-12 · 39014 roster and production profile

Matched 510 complete pairs, of which 160 have exact full bridge aliases, exceeding the forecast. 1,510 have at least one complete common protocol and 367 of those have full bridge aliases. Across all 1,738 reciprocal pairs, 794 of 14,662 directed full aliases have measured mutual examples. All matched protocols are Enveda-180 (5,074) or Pluskal (234). No common GNPS protocols, two pairs with a known COCONUT/LOTUS member in the shared set and zero such in the complete set. This panel therefore cannot identify ambiguity in the desired natural-product population. Do not extend the data access to retrieve unresolved pairs.

Pair and complete subset hashes e7ca768b and 22cab60c. Of 5,618 raw comparisons, profiling 256 evenly spaced cases selected 508 physical scans, .38s entropy preparation and .37s comparisons including specialization. 7.75 CPU-s and 2.72 GiB RSS, anonymous .85 GiB. Downstream estimates exclude unprepared and empty fragments. Additionally compare the assignment implied by the increment alone after subtracting the fixed transfer offset. Treat absolute summed changes ≤.0001 as tied in this decomposition to avoid interpreting floating point noise. No new ranks are produced. For the 160 exact matches this tests whether the learned directional effect has a relationship with raw acquisition differences. I predict below .60 correct assignment by the isolated root increment, and above .60 among the subset with mean fragment entropy similarity below .50, if adequately represented.

### 2026-12-12 · 39031 fixtures and 39036 readings

Five fixtures passed in 4.71s, .52 GiB anonymous. Script 0a9a22b3. Scoring uses 38973 and 38852 immutable prices. Prepared 9,254 selected acquisitions in .755s, entropy comparison .153s. End-to-end 13.71 CPU-s, 2.62 GiB peak RSS and .86 GiB sampled anonymous. Original Structure directional credit on all 1,738 reciprocal pairs reproduces .84177. Each retained pair had at least one common protocol with nonempty fragments when a protocol matched.

| Population | Pairs | Median fragment similarity | Paired assigned | Both correct | Root increment | Donor increment |
|---|---:|---:|---:|---:|---:|---:|
| Complete | 510 | .576 | .898 | .663 | .811 | see below |
| Complete with full bridge aliases | 160 | .849 | .769 | .269 | .559 | .716 |
| Shared with full bridge aliases | 367 | .809 | .771 | .294 | .580 | .698 |
| Complete, similarity below .50 | 227 | .236 | .991 | .974 | .987 | see below |
| Complete, similarity at least .80 | 144 | .889 | .771 | .229 | .587 | see below |

The complete median exceeds the prediction. Nineteen complete pairs reach .95, including seventeen of the 160 complete full witnesses. The median is .280 across 270 complete pairs with distinct coverage. Requiring four fragment peaks on each trace left matched counts and medians unchanged on complete full witnesses. Only four such pairs have similarity below .50. The isolated root increment gets all four assignments but only .538 on 26 using any shared protocol. Repeated scans on at least one owner were available on 54 shared pairs. After excluding within-owner mirrors ≥.99, the 46 remaining pairs with comparable fragments show median .958 within vs .442 across. Within exceeds across on 45. Complete matches involve no GNPS protocols and no known COCONUT or LOTUS members.

On the 160 complete full witnesses the paired increment alone gives 160 ties. Isolated donor assigns .716 with three ties, root .559 with 21 ties and context .675. A subset with no family reuse retains 130 pairs and corresponding rates .719, .562 and .685. At the original transfer offset, paired, root and context all recover 123/160 assignments, but both directions win separately for only 43, 38 and 43 pairs respectively. Their high joint assignment success leaves open whether a better treatment of structure-specific preference could improve the latter rates. This population covers only a small portion of failures. Neither this selection nor similarity of raw traces identifies the limit on generalization or leaderboard performance.

### 2026-12-12 · Donor decomposition for the broader controls

The donor increments marked “see below” in the table include the entire donor arm physical response minus transfer. They assign .86961 on all complete pairs, .99119 at similarity below .50 and .67014 at ≥.80. Only on exact full bridge aliases is the physical part constrained to cancel, allowing the isolated effect of donor direction. Elsewhere the physical response contributes too.
