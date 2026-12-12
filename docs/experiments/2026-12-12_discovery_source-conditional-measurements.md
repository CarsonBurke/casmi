---
date: 2026-12-12
line: discovery
arm: source-conditional-measurements
status: completed
result: 159,865/171,512 rejected eligible suffix scans are exact cross-identity peak lists. 19,633 whole-cluster one-formula recordings retain mean 32.33 shared Morgan bits. Of 10,911 single-label owners, sequentially 928 share skeleton, 7,270 scaffold, 1,569 direct Morgan, 575 bridges. No score.
topics: inverse, training-recipe, shortcut-leakage, instrument-shift
code: scripts/discovery/external_prior_attribution.py
scratch: data/tmp/discovery_external_prior_20261212/
---

## 2026-12-12 · Attribution before proposing a chemistry-generalization split

[38932](2026-12-12_discovery_external-isomer-prior.md) found 569 physically clean independent suffix owners versus 76,504 on the earlier roster. Searches for GNPS multiplex, contradictory scans, partial label and Murcko connected found [acquisition extension](2026-12-11_v33_augment-acquisitions.md), [source density and complexity confounding](2026-12-04_isoformer_e2e-v3-libopen2-zeroce.md) and [the 739-owner extrapolation split](2026-12-11_discovery_far-panel.md). No cause decomposition of the library-wide exclusion available. Keep strict exclusions frozen and separate from this descriptive count. Every corpus owner is one opaque blocked side. Only physical public-library sources and broad derived Boolean vetoes enter the audit. Never open protected answer files or map to control identities.

Exact target of the diagnostic is how much data an independently designed future split could retain, never requests to admit rows to any established role. Start with the measured V4 H2-alias cleaned post-corpus acquisitions, then exclude direct vetoes by the signed conservative library mask. Use B4's own collision-cluster IDs in the training-only [contradiction index](../../data/tmp/dup_scan_audit_20261209/contradictory_train_ids.parquet), whose generator explicitly restricts edges to physical library entries on both sides. Read only scan, collision cluster and physical owner. Exclude any collision cluster with a blocked owner, confirm complete distinct-structure support and exact structure aliases via cached metric keys and heavy skeletons. Test native spectrum bytes for equality independent of precursor annotation. Compare formulas, shared scaffolds, counts of exact isomers, and structural agreement under cached Morgan2. Distinguish raw acquisitions reused by multiple names from high cosine and different peaks. Count each supported spectrum once. Predict ≥70% of discarded suffix rows belong to a reused native spectrum, ≥80% of those have one formula but ≥2 distinct metric labels, ≥30% have no common nonempty core. Estimate at least 8,000 usable distinct recorded sets under alias-only physical custody. Such sets require dedicated alias, acquisition and split authority before use in learning.

On both V4 and B4 suffix pools include all custody-blocked suffix and the whole prefix as receiving side for the *strict* chemistry diagnostic. Compare raw owner veto, exact raw or canonical key relation, same heavy skeleton, same nonempty stereo-free scaffold, direct .65 radius-2 Morgan and transitive closure. Report the overlap matrix and sequential waterfall, isolating static transitivity from Morgan propagation. Retain no IDs. Predict ≥3,500 of the 10,911 B4 direct-admission losses at scaffold, ≥1,200 only via transitivity and ≤5% as strict-independent survivors. A second question is what strict screening can never diagnose. Use alias-only and alias-plus-skeleton counts as upper bounds on a future graded-chemistry, recording-disjoint split under an unchanged quarantine. These counts precede additional physical screens.

Verified SHA pins from 38932 and 39000. Profile 1/32 real residual candidates in the same search and reuse those decisions. Exploit the parity lower bound from 38932 and avoid recomputing full comparisons for direct scaffold contacts. Estimate ≤18B banded pairs at the observed ~1 ns + exact hash and grouping of 204k physical suffix scans, .010–.015 CPU-h, 4.2 GiB mapped RSS, 1.5 GiB anonymous vs ~.004 CPU-h / .6 GiB anonymous minimum including imports, one sparse chemistry pass, physical hash and selected scans. 2 CPUs, 7 GiB cap, 91s limit allowing mapped checks under contention. No GPU or query scores. Synthetic alias, acquisition and saturation tests forecast 5 CPU-s, .7 GiB peak anonymous vs ~2 CPU-s .35 GiB imports. Single CPU, 3 GiB, 26s.

### 2026-12-12 · Multiplex annotations and overlapping chemistry

39053 passed two synthetic tests, .54 GiB anonymous. [39055](../../data/tmp/discovery_external_prior_20261212/attribution.json), SHA 1235dcf4b112cd712ed248d2829c948806261e2563b96bb7a719405eb201f58b. 20.71 CPU-s, 3.81 GiB mapped peak RSS, 1.03 GiB anonymous. 6.012B banded comparisons on candidates needing a direct-link determination took 4.55 CPU-s, .144s for the reused 1/32 profile.

| Sequential reason for exclusion | V4 owners | B4 owners | B4 no-N | B4 NP score >0 |
| --- | ---: | ---: | ---: | ---: |
| Initial opportunity | 76,504 | 14,671 | 1,480 | 4,775 |
| Opaque direct veto | 3,760 | 3,760 | 655 | 2,636 |
| Additional raw and canonical aliases | 0 | 0 | 0 | 0 |
| Same heavy skeleton | 3,207 | 928 | 208 | 654 |
| Same nonempty scaffold | 39,374 | 7,270 | 487 | 941 |
| Direct Morgan ≥.65 | 17,122 | 1,569 | 92 | 474 |
| Static bridges alone | 80 | 25 | 1 | 0 |
| Bridges with Morgan | 10,616 | 550 | 17 | 30 |
| **Strict remaining before acquisition filter** | **2,345** | **569** | **20** | **40** |

Direct comparisons use the entire corpus plus all opaque suffix vetoes. Removing transitivity alone leaves 1,144 B4 owners including 38 nitrogen-free. Alias and heavy skeleton controls alone leave 9,983, of which 617 nitrogen-free and 1,485 score NP-positive. This is an upper bound before recording custody. Enforcing an unseen scaffold against the entire corpus accounts for more loss than the transitive extension. The strict interpretation remains useful for extrapolation and separate from any future average-case refit.

All 173,616 V4→B4 suffix scan losses appear in the registered contradiction index. Of 171,512 passing direct custody, 159,865 (93.21%) have byte-identical native m/z and intensity arrays under another metric identity. 30,593 unique repeated peak lists, all with multiple metric keys and 27,866 with one formula. Exact replication cannot distinguish which annotation is real. The issue survives skipping stereochemical aliases.

Retain only ambiguity clusters wholly represented in V4 and passing direct custody as a diagnostic. Of 94,627 rows in 19,862 such clusters, 94,032 have another exact-peak cross-owner recording. Of 20,750 distinct replicated spectra, 19,633 have a single formula (also identical precursor m/z) and multiple metric labels, 19,595 with distinct heavy skeletons and 8,886 with a common nonempty Murcko. Those 19,633 represent 87,831 deposited rows of 36,855 distinct owners and 6,054 formulas. Median 3 distinct metric labels, maximum 200. Mean Morgan2 intersection size 32.33 bits, mean intersection/union .51757, no empty intersection. An agreed bit can still be a folding collision or an annotation artefact. These are candidate weak labels. Their utility needs an independent supervised read. No physical identities, answers, split changes or release permission in this audit.
