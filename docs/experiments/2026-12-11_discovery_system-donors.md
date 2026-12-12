---
date: 2026-12-11
line: discovery
arm: system-donors
status: completed
result: "Zero historical chemistry or acquisition overlap for 4,492 compact donors vs 845. Six of eight masks reuse 37178 exactly. Enveda and MS-DIAL need fresh fits for 502 queries. Global intersection leaves one donor."
topics: eval-protocol, dev-panels, retrieval-recall
---

## 2026-12-11 · Project frozen donor custody onto the 845 system controls

[Far panel](2026-12-11_discovery_far-panel.md) selected 4,492 compact donor owners with 11,009 signed scans after excluding historical 845 aliases, skeletons, nonempty stereo-free scaffolds and Morgan r2/2048 similarity ≥.65. [37178](2026-12-11_discovery_assembly-rank.md) used source-specific exclusions for the 739. Test exact applicability on raw 845 without reading any ranking, outcomes or the protected 992. Check physical source and acquisition copies independently. Recover actual library families by source ordinals, verify per-owner source vetoes and exact earlier deployment bytes. Preserve the compact axes and original control-fold exclusions. Drop whole aliases of any direct or spectral acquisition conflicts globally. Do not permit old fits where the exact eligibility differs. A global intersection is diagnostic only.

Predict zero measured structural collisions before source projection, ≤3 physical copy conflicts and at least one unseen source projection due to Enveda. Compare earlier raw deployment masks and parameter bank by signed SHA. No fitting, scoring or model work. Diagnostic census uses cpujob 4G/2 CPUs 57s, expected 5–24 CPU-s (.0067 CPU-h), 1.9 GiB RSS vs ~3 CPU-s/.7 GiB minimum for imports, verified input reads and cached structure lookup. Refine before sealing masks. Synthetic tests 3G/2 CPUs 38s, estimated 4–12 CPU-s (.0034 CPU-h), .9 GiB RSS vs ~2 CPU-s/.4 GiB floor for imports. Only pinned acquisition and donor-mask receipts may reach the controller. No library labels in prediction.

### 2026-12-11 · Preliminary masks and acquisition audit

37324 (2.43 CPU-s, .995 GiB RSS, .55 GB anonymous) verified 32 historic deployment masks byte-for-byte against the signed assembly-rank fit. The 845 require eight distinct source projections under the same rule. Six are present before acquisition checks. Enveda (496 owners) and msdial (6) are absent. Next check exact role and chemistry against the signed compact population, and the 2,053 physical scans against all 11,009 admitted scans including the provenance veto and common copy rule. The signed 37328 query release and independently reconstructed domain labels must agree. Same CPU budget, 4G/2 CPUs 57s, including role sealing when ready.

### 2026-12-11 · Before sealing

37347 (3.28 CPU-s, 1.70 GiB RSS and .64 GB anonymous) verified actual signed queries and compact fit order, no direct aliases, family, nonempty scaffold, heavy skeleton, fingerprint threshold, same source and record ID or spectral copy. Maximum T .646154. The global intersection would leave 1/4,492 owners. Preserve all exact per-source masks and reject unseen historical coefficients. Repeat once to publish, then read back all identities and deployments, expected ~4–10 CPU-s per step, ~1.8 GiB RSS, 4G/2 CPUs 44s, floor 3.28 CPU-s and 1.70 GiB for the direct check. Output data/tmp/discovery_system_donors_20261211/{masks.npz,release.json}, boolean donor eligibility and ordered opaque IDs only. No extra fields on the predictor side.

### 2026-12-11 · Released custody and exact-fit comparison

37367 sealed [release.json](../../data/tmp/discovery_system_donors_20261211/release.json) SHA-256 63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77, masks.npz SHA-256 1b6f3e360e93dc4f0e6b3f25cf2c9b4a9b3c8a22011971c7f8fdf471369dd3b9 (584,899 bytes). Direct checks repeated unchanged. 3.73 CPU-s, 1.72 GiB peak RSS, .65 GB anonymous. 37368 independently reloaded and verified every mask and assignment, 1.25 CPU-s and .75 GiB RSS. 37382 passed 9/9 synthetic multi-source, control reordering and historical-eligibility tests (.45 GB peak anonymous).

Before reporting transfer, check exact equality after training exclusions as well, and characterize the GNPS/Enveda-only intersection against all eight masks. For an unmatched projection, intersect all prior supersets. If that still exceeds the new set, no intersection of existing projections can implement it. Estimate 2–5 CPU-s (.0014 CPU-h), 1 GiB peak RSS, floor ~1.25 CPU-s/.75 GiB to open the frozen masks under cpujob 3G/2 CPUs 32s.

### 2026-12-11 · Exact axes and application

37395 (1.41 CPU-s, .805 GiB RSS, .35 GB anonymous) verified every 37178 historical deployment and effective supervised row against the raw compact owner order, the signed parent veto and the registered attachment control fold. The six reusable rows remain exact after each supervision exclusion. Neither unseen deployment has any prior superset at any of the three stages. No intersection of old masks can implement either one. An intersection of the two largest current source vetoes, Enveda and GNPS, retains 1,876 raw, 1,504 parent and 1,127 rank/attachment donors. Applying that to other sources could admit excluded owners. Intersecting all eight current vetoes leaves one donor. Use exact per-source projections.

| Group | Library family | Queries | Compact donors | Parent eligible | Site and rank eligible | Historical row |
|---:|---|---:|---:|---:|---:|---:|
| 0 | pluskal_ms2 | 45 | 2,852 | 2,288 | 1,714 | 27 |
| 1 | enveda | 496 | 2,880 | 2,298 | 1,723 | new |
| 2 | gnps | 118 | 3,488 | 2,800 | 2,104 | 0 |
| 3 | massbank | 16 | 4,375 | 3,499 | 2,626 | 9 |
| 4 | mona | 45 | 4,382 | 3,504 | 2,642 | 18 |
| 5 | riken | 60 | 4,353 | 3,477 | 2,614 | 29 |
| 6 | spectraverse | 59 | 4,444 | 3,557 | 2,671 | 31 |
| 7 | msdial | 6 | 4,472 | 3,576 | 2,689 | new |

The compact donor roster admits zero signed alias-closure collisions, zero heavy skeleton matches, zero exact family matches, zero shared nonempty scaffolds and zero Morgan ≥.65 pairs against the full 845. Maximum T .6461538672. The reference-source/record ID join and adduct-aware common copy predicate on 2,053 × 11,009 acquisitions both find zero exposed fit scans. No extra donor withdrawal. The exact disjointness pertains to this compact role and these recorded acquisitions. It does not certify unrelated checkpoint or prior training.

Use `scripts.discovery.system_donors.load()` in trusted controllers. queries and owners are ordered opaque axes, group indexes deployment, matched equals deployment[group], and historical points to the original signed 32-mask axis or −1 for fresh fitting. Restrict every donor-dependent feature and fit before worker entry, including both endpoints of comparisons and all contributing owners of shared parts. Pure offers see no donors. Do not export source names, controls, answers or denied observations to any predictor. The existing release can be verified with `python -m scripts.discovery.system_donors` under cpujob 3G/2 CPUs 32s. No protected cohort, training, model execution or performance measurement entered this role audit.
