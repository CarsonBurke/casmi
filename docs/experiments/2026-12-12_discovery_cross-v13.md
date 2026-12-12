---
date: 2026-12-12
line: discovery
arm: cross-v13
status: completed
result: "42285 opaque prospective tims 730×500 S1g positions, 205,024 catalogue members, 8 unsupported owners. 715 of 730 leaders have a direct ≥.9999 library match."
code: scripts/discovery/cross_v13_source.py
scratch: data/tmp/discovery_cross_v13_20261212/
---

## 2026-12-12: Guided admission on the same prospective acquisitions

Records search for prospective and v13 replay, [42000](2026-12-12_discovery_opponent-transfer.md), [41079](2026-12-12_discovery_v13-scalar-audit.md), [41400](2026-12-12_discovery_atom-grounded.md) and [the inventory](../reports/v13-acquisition-map-2026-12-12.md) found no native guided offer set for the registered [38654 pilot](2026-12-12_discovery_prospective-raw.md). [Crossed comparison](../ideas/cross-v13.md) needs these literal rivals. Use only the signed opaque raw test, take all owners with exclusively timsTOF scans, no answer or protected role. Prior systems trained on the source. Production reference lookup can see direct copies, deliberately retained for the literal serving comparison. Any population split or judgment must follow issuance. This is a development reconstruction.

Prediction before issuance. Expect 738 owners, over 250k catalogue slots and more than half the first rows with library provenance. Native S1 guided top 500 is sufficient for **support**. The frozen Stage 2 lifts the whole 500 above its tail and the slot fill writer defines member from any of in_pubchem, in_lotus, in_coconut on these slots only. Every insert is explicitly a nonmember. Report the guided score and stable ordinal, never a v13 final price. Preserve original drawings and competing aliases. Separate sensitivity can remove library-marked candidates on the fixed menu, which cannot undo the influence on acquisition. Validate direct source contracts and profile before expansion. Use local BF16 v3_frag as in [41932](2026-12-12_discovery_v13-domain.md), with numerical sensitivity relative to serving hardware.

Analytic floor for conversion and extraction is one read of 9,673 scans, the immutable reference search on supported tims spectra, one indexed or sequential pass through the 2.64GB primary catalogue and rolling batches of candidate windows. Cache all existing edit, Morgan, fp and graph values. CPU source profile, query preparation and DB census .003–.018 CPU-h, 4 threads, 4 GiB cap, expected .8–2 GiB RSS / .5–1.5 anonymous versus .4 GiB imports plus scan buffers and narrow DB vectors. Analog profile first 12 owners .002–.02 CPU-h, 4 threads 6 GiB cap, 2–4 GiB RSS / .8–2.5 anonymous vs shared search index mapping plus per-worker spectra. Project the larger costs from actual counts.

### 2026-12-12: Conversion and CPU plan

42114 assertion exposed eight entirely unreadable bags. Keep these as abstentions in the 738-owner accounting, never as fabricated member offers. 42115 source 4efc02e9, 2.32 CPU-s / .66 RSS / .39 anonymous GiB, 730 supported owners, 3,228 of 4,504 measured scans, 8,041,119 DB positions and 35,161,008 raw scan pairs before library and edits. 42116 analog profile 010ea061, 42 scans and 300 neighbors, 9.81 CPU-s / .58 parent RSS / .53 anonymous. Remaining analog scan one query against each polarity-specific index, 3186 scans, projected 250–740 CPU-s (.21 CPU-h), 4 threads, 4 GiB cap, .8–1.4 RSS plus shared index pages, .8–1.6 anonymous. Rolling initial CPU pool before inverse, first 12 owners 170,322 raw rows. Project 20–100 CPU-s (.028 CPU-h), 4 threads, 6 GiB cap, 1.2–3.5 RSS / .8–2.7 anonymous vs one catalogue scan for all owner blocks, one NP seed scan, per-block joins and cached fingerprints. Store windows partitioned by contiguous qids, one DB pass rather than one per block. Check every DB count. Initial GPU profile pending cache verification.

### 2026-12-12: Pool profile and pricing budgets

42124 12-owner profile 18f3160f. Catalogue partitioned once, 810,429 total NP seed routes. 170,322 DB rows, 32,395 edited products, 200,254 merged rows. 38.09 CPU-s / 3.28 mapped RSS / .99 anonymous GiB. Remaining 23 blocks sharing the saved windows and cache, projected 350–1250 CPU-s (.35 CPU-h) on 6 CPUs, 7 GiB cap, 3.8–5.2 RSS / 1.5–3.5 anonymous vs the profile with shared mmap indexes and up to ~3× the join footprint, CPUs limited by repeated cached index reads.

GPU profile one-domain inverse on 200,254 offers and their paired scans, graph and fp from cached row addresses, forecast 13–42 GPU-s / .016 CPU-h including cold import, 4 CPUs, 6 GiB host / 10 GiB device cap, expected 3–5 mapped RSS / 2–3.8 anon and 5–7 reserved GiB. Analytic floor 6.25 kernel seconds at the single-domain 220k/6.87s lower-scan rate in 41932 plus additional scan pairs. Full estimates follow verification. Frozen five-fold rank.predict profile separately 200k × 3000 trees, ~2–9 GPU-s with initial imports, .005 CPU-h, estimated 1.4 RSS / 1.1 anon and 1.2 GiB device vs 100 MB contiguous features and context. Guided windows profile 12 × 11 edit windows and 20 seeds each via cached isomer lookup and existing edit caches, analogous 41948. Forecast .005–.025 CPU-h, 4 workers, 6 GiB cap, 3 RSS / 1.5 anonymous vs 1–2M 100-byte window records, shared isomer and cache maps and generated product joins.
cpujob local limit is four. Use four throughout, same memory cap.

### 2026-12-12: Inverse profile

42131 200,254 rows, 747,150 pairs, 17.03s at the score call including first compile, 26.49 CPU-s / 5.56 mapped RSS / 2.73 anon GiB / 6.00 reserved. Full initial prices 9.8M estimated rows × 4.4 scans and 23 partitions of 32 whole owners. Estimate 610–1070 aggregate GPU-s, CPU .31–.55 h, 4 threads, per partition ~27–49 GPU-s with floor 14s molecular work plus extra peaks and pair crosses. Submit groups as they become ready, 6 GiB host / 9 device with 3.6 anon and 6.3 reserved expected at 41932-like sizes, mapped RSS 5–7 GiB. Avoid waiting under a GPU lease.

### 2026-12-12: Rank and guided plans

42120 remaining reference search succeeded 640 CPU-s / .75 GiB anon / .60 parent RSS. 42143 initial five-fold profile exact frozen rank.predict 2.60 CPU-s / 1.28 RSS / .68 anon GiB. Both passes over all remaining owners expected 80–195 GPU-s / .16 CPU-h, cap 4G host 2 GiB device, expected 1.4 anon and 2.3 RSS vs the 200k-row profile, whole-query internals kept at 131k rows. 42145 first guided attempt stopped after edit enumeration because merge_guided expects the original is_true=False placeholder. Restore the constant then drop it, with no answers in the path. 1,206,268 windows and 12,218 accepted products, 2,640 seeds. Price new proposals under the exact same v3_frag profile as before with startup cost dominant (4–15 GPU-s, .008 CPU-h, 1.8 anon, 3.5 RSS and 5.5 device, same upper bound as first profile).

42149 10,257 new of 12,218 guided products, .81 anon / 2.08 RSS, 12.93 CPU-s after warm edits. Remaining guide project 760–1,600 CPU-s (.45 CPU-h), 4 workers, 7 GiB cap, ~2 anon / 4.5 RSS GiB, using 1–4 contiguous 32-owner blocks per job. Lower bound 60M candidates at ~40M indexed fingerprints/s plus one seed edit per distinct uncached route, 23 window joins and identity lookups. Additional inverse grouped (one model load per 2–5 releases where possible) project 38–125 GPU-s / .069 CPU-h for ~600k rows at 42131 rate plus model startup. Forecast 2.9 anon / 4 RSS, 6.2 device. Keep same memory caps as profile.

### 2026-12-12: Offer contract and sealing

42156 first 12 complete, 6,000 total and 3,329 members. All 12 leaders carry library provenance. [42168](2026-12-12_discovery_cross-v13-library.md) verifies exact measurement exposure in the reference library for every supported pilot scan. Additional [sensitivity](2026-12-12_discovery_cross-v13-exclusion.md) preregistered separately. Before release, check all signed parents, validate exact slot and owner counts against merged pools, and report coverage by flags. CPU seal both panels each .006–.018 CPU-h, 2 threads 3 GiB, .5–1.4 RSS / .25–1 anonymous, floor one narrow scan of 10M qids plus 365k wide finalist draws and receipts, with 730 owner-level bootstrap coefficients on the comparison.

### 2026-12-12: Native admissions checks

42128 full first-pool preparation 428.51 CPU-s / 3.71 mapped RSS / 1.23 anonymous GiB. Together with 42124 the literal primary pool contains 10,581,219 rows. 42139 initial large block 493,625 offers and 2,429,505 pairs in 28.92s after imports, 55.06 CPU-s / 3.10 anonymous. 42144 processed 459,110 and 454,917 positions in 25.39 and 24.05s, peak 6.22 GiB reserved. Frozen overlay checked by release 1dcf5959. Source code review confirmed submit.shortlist and above_shortlist preserve the identity of the S1g top 500 under any finite subsequent stage-two price, slot_fill_rows labels inserts as nonmembers and only uses three independent flags. Recheck the signed query axis, exact owner-wise count, complete non-null flags, rank monotonicity and all aliases at consolidation. Three unit fixtures passed with `.venv/bin/python -m pytest -q tests/test_cross_v13.py` (the plain pytest launcher omitted the project root). Coincident published ties and release GPU precision can change a boundary. The result is a reconstruction using the production policy on this host.

### 2026-12-12: Complete literal tape before grading

[42285 seal](../../data/tmp/discovery_cross_v13_20261212/seal.json) SHA-256 fac572e7896ed08dd14103ec157d86c5c9cf2321c5f9a6523079d3abbffd34e8 binds [slots](../../data/tmp/discovery_cross_v13_20261212/slots.parquet) c8214e45c1943b409f6f8db2a2e1742005ae61095b936158e01ce7cacaeca942. **205,024 catalogue members** among 365,000 ordered offers across 730 supported queries. All 730 have at least one member, full 500 slots, no synthesis for the eight unsupported queries. Join to 38654 by opaque molecule_id. slot is zero-based ordinal before the member filter. Keep the literal ik14, smiles, formula and independent source flags. 703 leaders are members. 12,764 rows and 718 leaders have library provenance. [42286](2026-12-12_discovery_cross-v13-library.md) finds a direct ≥.9999 measured match in 715/730 leaders, including 693/703 member leaders. The forecast on counts was too high, direct dependence stronger than anticipated. A score on these competitors is conditional on exposure through selection, even when another model reranks them without a gas-phase library.

Rolling pipeline in scripts/discovery/cross_v13_{source,pool,inverse,rank,guided,seal}.py. Primary 10,581,219 offers plus 745,067 genuinely new guided drawings. 46,594,544 + 3,309,008 scan pairs evaluated by inverse. Sum of each job's final receipt reports, approximate because issued before cleanup. CPU-s / maximum mapped parent RSS / maximum scope anon GiB across the 24 partitions per stage.

|Stage|CPU-s|RSS|Anon|
|---|---:|---:|---:|
|Initial pool and addresses|466.61|3.71|1.23|
|Initial v3_frag|1123.83|5.93|3.30|
|Initial five folds|71.72|1.73|1.10|
|Guided proposals and addresses|1069.52|5.39|1.51|
|New v3_frag|163.08|2.84|2.81|
|Guided five folds|84.24|1.98|1.31|

Score calls took 587.4s + 93.93s including in-call host work, peak device reserve 6.36 GiB. 42285 integrity checks and output .58 CPU-s / .46 RSS / .28 anon. Query conversion, analog search and [reference columns](2026-12-12_discovery_cross-v13-library.md) separate. Guided RSS excess above forecast consistent with mapped fingerprint pages, anonymous peak within forecast. Subsequent independent [catalogue mapping](2026-12-12_discovery_cross-sid.md) checks literal addressability. No scores, labels or exposures from protected roles were requested. This release contains no downstream stage-two, writer or v13 final scores.

### 2026-12-12: Ties and catalogue eligibility

[42288](2026-12-12_discovery_cross-sid.md) finds 204,893/205,024 byte-identical catalogue drawings and 202,997 eligible representatives, 131 missing drawings over 90 owners. [42302](2026-12-12_discovery_cross-v13-library.md) shows the release's unspecified ordering of equal-similarity analogs permits different counts within a tied top five or first place when processing batches separately. On the literal search, 1 top and 6 top-five sets differed across partition choices in that comparison. Preserve the native partitioned reconstruction and measure the aggregate sensitivity under deterministic removal of those at risk. These tapes represent one run of the deployed policy and are not guaranteed bit-identical to a monolithic or different-precision run.
