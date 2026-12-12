---
date: 2026-12-11
line: discovery
arm: live-replay
status: running
result: unknown
topics: release, kaggle-serving, eval-protocol
code: scripts/discovery/live_replay.py, scripts/discovery/live_evidence.py
---

## 2026-12-11: live-replay (discovery)

[Search](2026-12-11_discovery_live-search.md), [fingerprints](2026-12-11_discovery_live-fingerprints.md) and [wide roster](2026-12-11_v35_live-wide.md) use synthetic fixtures. [Direct](2026-12-11_discovery_direct-issue.md) starts from archived scores. The [v32 source](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) requires a Spec2FP location shift to 4.76. Source inspection of the current loader shows that main ignores this field while the [archived producer](2026-12-11_discovery_live-search.md) used a different PeakComparativeConfig.

Test whether losing the shift changes E and candidate order. Use the first 16 eligible development queries in stored order of the first archived v13cond p256 Forward chunk. Eligibility is membership in the signed 845 raw projection. Keep every candidate, including alternates at E input. Strip all answer, grade, class, fold and order information. Compare (1) the native CPU scorer with the current three-module overlay, (2) the historical scorer including the original recenter code and (3) an explicit frozen adapter restoring the checkpoint semantics without touching shared source. Predict median E discrepancy >.01 in (1), zero absolute discrepancy in (3) versus (2) and <.02 p99 in (2) versus the archived OOF E tape as in the exporter's diagnostic. Report top-1 and overlapping top-25 primary lists under an identical exported prior. All-data prior weights are an engineering control on this exposed panel. The OOF prior used for Direct was not exported per fold. No measure of retrieval quality, MRR, independent score or deployment approval.

Start the candidate scoring path from raw measurements including anonymous Spec2FP encoding, isotope and ppm terms with supplied historical candidates and per-peak Forward arrays. Account for missing fingerprints and unsupported candidates explicitly. Check native logit signatures and channel drift, using the ungraded outputs solely as controls. Preselect only by file order. Preserve any failures. Census the full 845 metadata for key collisions and hypothesis support. No reserve, new fitting, live test inputs, model selection or answer reads. No irreversible actions or persistent model artifacts.

CPU-only. A source and schema check via cpujob 2 CPUs, 2G, 24s reads digests and column types, minimum .5 CPU-s and .1 GiB, estimated 2–6 CPU-s and .5 GiB. Targeted tests 2 CPUs, 3G, 40s, minimum 2 CPU-s/.4 GiB, predicted 4–10 CPU-s/.9 GiB. Primary real run 4 CPUs, 5G, 108s budget. A .66 GB NumPy pickle requires at least ~1.3 GB during deserialization. Stagger model loading and joins. Predict 2.4–3.7 GiB RSS including torch and row maps, 35–190 CPU-s (.053 CPU-h). Minimum ~10 CPU-s for imports, one chunk and trained E at variable peak count. One corrective run budget at same limits. Zero GPU-s. Print aggregate verification only.

## 2026-12-11 Bounded CPU attention

37824 pinned the original first Forward chunk, E, head, and historical peak implementation (.403 CPU-s, .060 GiB RSS). 37826 passed 15 fixture checks (.50 GB anon). 37839 identified 482,252 rows across 845 eligible owners, 419,395 primary rows and 8,770 differences between primary raw and issued drawing keys. Canonicalization would merge 115 primary rows on 63 queries. All 9,042 selected literal fingerprints came from existing stores, 7,818 from the original bundle and 1,224 from the sparse cache. Preparation cost 5.21 CPU-s, 2.40 GiB RSS. The first E calculation exceeded the memory estimate because eager CPU attention broadcasts each peak's K² candidate comparison across every group and head. Cancelled at 4.91 GB anonymous. Preserve the same sample and cap. Split only independent CPU attention groups with broadcast masks into bounded blocks, keeping every query and key for each. Predict bitwise parity versus standard 5D attention on a test block. Repeat the fixture check and run the registered correction budget.
