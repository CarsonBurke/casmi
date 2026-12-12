---
date: 2026-12-11
line: discovery
arm: live-replay
status: completed
result: "Restored v32 retrieval recentering exactly on 9,063 development E rows. 15/16 queries issued, 39/375 top-25 memberships and one first choice changed. Isotope and ppm exact on all 419,395 primary rows. No grade."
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

## 2026-12-11 Aligned evidence and physics recheck

37844 passed 16 tests including bitwise CPU attention parity (.50 GB anonymous). 37847 completed the 16-query measurement and failed the all-query issuance assertion. 167.91 CPU-s, 2.57 GiB RSS, 1.92 GB sampled anonymous peak. 8,634 of 9,063 raw s_ret values were below the old −5 floor. Against the native archived CPU implementation, uncalibrated E differed on 9,062 rows with absolute median .49504, p99 2.15972 and max 3.91247. Aligned E matched all 9,063 exactly. The historical BF16 tape differed from native CPU with p99 .00936 and max .02954. Fresh Spec2FP retrieval differed from the archived raw scores by at most 1.53e−5. The calibrated raw E call agreed exactly with historical CPU E for all 8,457 candidates on 15 accepted queries, including identical active feature and formula arrays. Under fixed exported prior, one top-1 changed and 336/375 top-25 memberships remained. All 15 ordered lists changed. One remaining query had an unsupported Forward row and was refused. No ranking or grading claim on that query.

The ppm and isotope comparison produced p99 discrepancies 43.65 and 6.97. Inspection showed the harness reused pre-permutation row offsets after constructing the Forward-aligned frame. All other numerical comparisons used materialized aligned arrays. Fix the offsets and verify keyed ordering with a synthetic regression. Independently calculate native precursor features without E or the harness permutation for all 419,395 primary development drawings over 845 queries. Predict p99 below 1e−6 where the same adduct and candidate mass are observable. Count discrepancies by proposal origin, verify the unsupported row's source and validity and preserve the strict gate. Include pin checks for a live constructor, no new learned-model scoring on the development archive.

CPU-only fixture run 2 CPUs, 3G, 40s. Floor 2 CPU-s, .4 GiB for imports. Predict 4–10 CPU-s, 1 GiB. All-row physics audit 2 CPUs, 4G, 66s. Floor one read of the NumPy archive for mask metadata plus the raw and candidate projections, ~2 CPU-s and 1.3 GiB. Predict 8–36 CPU-s (.01 CPU-h), 2.4–3 GiB. Same budget for correction. No GPU, reserve, grading or persistent outputs.

## 2026-12-11 Corrected comparison and usage

37856 [independently recomputed precursor terms](../../scripts/discovery/live_replay_physics.py) in source order from the anonymous raw measurements with zero offset and 2 ppm scale. The maximum absolute discrepancy was zero for both isotope and ppm over 419,395 primary rows on 845 queries, including 7,813 on the first 16. The earlier discrepancy came from the verifier permutation. Its [corrected lookup](../../scripts/discovery/live_replay.py) binds primary keys in the frame's current row order. The rejected example has one primary `curated_missing` row with a false validity bit and Forward likelihood −10000. Keep the strict failure until the Forward producer supplies valid evidence. 5.94 CPU-s and 2.04 GiB peak RSS with 1.5 GB anonymous. The leaner projection skipped loading learned weights and fingerprints.

The [adapter](../../scripts/discovery/live_evidence.py) restores the original valid-candidate mean shift before clipping the retrieval channel. It detects a reader that performs its own shift, verifies the evidence, reader and prior digests and refuses calibration overrides. 37869 passed all 18 [adapter](../../tests/test_discovery_live_evidence.py), [search](../../tests/test_discovery_live_search.py) and [fingerprint](../../tests/test_discovery_live_fingerprints.py) tests in 3.52s with .50 GB peak anonymous. The native synthetic exercise passes one fresh raw group through the actual v32 serving control flow, small E and prior, and Direct including a writer-only drawing. It supplies invented retrieval, Forward and writer outputs. The fixture also rejects changed weights and tests the corrected row permutation. Native tests skip if the historic source is absent. No new GPU or model fit.

### Consuming the calibrated scorer on a fresh group

Stage the [three exact source files](2026-12-11_discovery_live-search.md#reproduction-and-dependencies) under their importable `casmi` names alongside main. Use the main peak reader e1bb0469 or the archived b97f0741. Supply the approved Spec2FP-v4 scorer, LiveWriter, independently verified [Direct packet](2026-12-11_discovery_direct-issue.md), scratch directory and the remaining native proposal assets. These include Forward and its adducts, retrieval and curated stores, applicable reference and generator assets and the intended proposal options. Keep these objects open across groups. Each frame contains exactly one acquisition group.

```python
from pathlib import Path
from casmi.v33.live_writer import _RAW, _OPTIONAL
from scripts.discovery.direct_issue import DirectIssuer
from scripts.discovery.live_evidence import aligned_search
from scripts.discovery.live_fingerprints import LiveFingerprints
from scripts.discovery.live_inverse import LiveInverse
from scripts.v35.live_store import LiveStore

root = Path("data/tmp/v32_full_run_20261211")
inverse = LiveInverse(spec2fp_v4_scorer)
ranker = DirectIssuer(verified_packet_bytes)
with LiveStore(scratch) as store, LiveFingerprints(scratch) as fps:
    search = aligned_search(
        fps, key_of=store.key_of,
        evidence_path=root / "e_v32_zeroshot_aligned/e_ensemble.pt",
        prior_path=root / "part5_v32_zeroshot_dropalt_export/v32_factorised_params_f010.json",
        device="cpu", **proposal_assets,
    )
    columns = sorted(_RAW | (_OPTIONAL & set(frame.columns)))
    rows = frame.select(columns).iter_rows(named=True)
    observation = inverse.query(rows, writer=writer, search=search)
    ordered_keys_and_drawings = observation.ranked(ranker)
```

The CPU device above applies to the search scorer. LiveWriter has separate device and asset requirements. The verifier compared fresh Spec2FP values with stored retrieval values separately. It used the stored unranked candidates, retrieval column and per-peak Forward outputs for controlled E comparisons. Stage 1, generation and Forward were never rerun on real queries. The original v32 pipeline at lines 371–381 rewrites database keys before finalization. On historical inputs 115 extra primary rows on 63 queries share a canonical key. This measures possible exposure to early merging or duplicate rejection. It does not measure how often the fresh source actually loses them.

The all-data prior read this development population. Its five held-fold counterparts were unavailable to this replay. A pooled Direct packet on a fresh acquisition also lacks a measured out-of-population calibration. The 39 changed top-25 memberships quantify sensitivity to the shift under fixed coefficients. No direction of accuracy change, independent leaderboard forecast, live end-to-end equivalence or deployment clearance follows.
