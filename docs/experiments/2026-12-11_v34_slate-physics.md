---
date: 2026-12-11
line: v34
arm: slate-physics
status: completed
result: "FoldA covered 84,107 scan–graph keys and 3,245,385 ions on 845 development owners. Correcting 738 instrument IDs changed 30,069/30,192 global likelihoods, mean absolute shift .517. All 53,915 other keys bitwise identical."
topics: forward-model, shortlist, speed
---

## 2026-12-11 · Complete Direct physical evidence

[Direct](2026-12-11_discovery_direct-issue.md) retained 34,615 keys across the 845 development owners. [FoldA response physics](2026-12-11_v33_response-physics.md) bound stage-one EMA be0e1c8a, archived the scorer at 12ab76b29 and issued 10,749 unique acquisitions × MolStore drawings in job 36736. Reuse every byte of that projected evidence relevant to the full signed slate. Compute exactly one new Forward instance per remaining eligible acquisition and drawing through [the unpadded grid](2026-12-11_v33_physical-grid.md). No pair padding, labels, prior scores, ancestral eligibility decisions, fitting, grades or reserve. Use the identical packed spectra and stable 48-peak selector. The four global values retain all peaks in each scan, even when no fragment peaks remain. No score inference from this export.

Predict all 10,749 archived keys present, zero corrupt duplicates and exact reconstruction of both columns in all 9,212 votes. Expect unchanged channel extraction relative to the two-column scorer when feeding identical Forward tensors. BF16 repacking can change numeric values relative to a separately scored batch. Require identical key and peak order, finite float32 and matching flags and global broadcasts. Publish `data/tmp/v34_slate_20261211/physics/{obs.npy,global.npy,receipt.json}` on the projection's flat order. Output sizes are 64 bytes per selected observed peak and 16 bytes per unique key, plus headers and receipt.

### 2026-12-11 · Costs before execution

Targeted synthetic CPU tests through cpujob, one CPU / 2G / 32s, minimum NumPy and test imports .12 GiB and .6 CPU-s, expect .4 GiB RSS and 1–6 CPU-s. Bound real CPU geometry, alignment, archive identity and small frozen model parity on at most four rows through cpujob, two CPUs / 4G / 57s. Floor one read of the archive, spectrum slots and sparse fragment offsets plus one checkpoint, .7 GiB runtime, ~3 CPU-s. Forecast 6–20 CPU-s (.006 CPU-h), 1.1 GiB anonymous and 2.6 GiB RSS with maps. Same CPU budget for independent readback, omitting model calls.

GPU only by lead after geometry. Floor one evaluation per missing key and one bounded host gather per batch. At prior rates (10.57M fragments in 13.23 s, 33M in 45.53 s), provisionally 35–100M fragments, ~12–38 busy GPU-s minimum, 43–140 GPU-s lease and 28–115 CPU-s (.032 CPU-h), no fitting. Host floor .85 GiB plus CUDA runtime and bounded batches, expected 2.5–3.4 GiB anonymous, ~4.5 GiB RSS plus reclaimable mapped pages. GPU projected peak allocated 2.5–3.5 GiB, reserved ~4 GiB. Fix resource declarations and source checksums after CPU proof.

### 2026-12-11 · Signed launch

36867 passed seven synthetic cases in .10 s of pytest. 36926 took 14.96 CPU-s, .87 GiB peak anonymous, 1.58 GiB RSS. The [projection](2026-12-11_v34_slate-inputs.md) 7bf65f43 contains all 10,749 archived keys and 73,358 new ones on 2,053 scans. Original ordinals match exactly on all 2,053 scans, 18 without selected ions. Source slot digest f4d1f68f. New grid extractor exactly matches the original FoldA paired CPU call on both drawings across every channel on 48 selected peaks. Synthetic graph-first case added with the same test budget.

Pack by drawing, reducing gathered fragments from 61,134,193 to 36,882,422 vs 36,016,634 distinct. Fixed geometric cap 131,071 (+1 sentinel), 511 instances, 628 blocks, 81,413,557 expanded fragments and 24,236,388 formulas. Estimate from 36736 scaled to these blocks 70–113 GPU-s plus contention, ~28 busy GPU-s floor, 40–100 CPU-s (.028 CPU-h), 2.5–3.1 GiB anonymous and mapped pages, 3–4.5 GiB reserved CUDA. Bind 5G host / 6G VRAM / 3 CPUs / 163s. Only lead launches.

```bash
mlq submit --json --name casmi-v34-slate-physics --cwd "$PWD" --priority 2 --memory 5G --cpus 3 --vram 6G --time-limit 163s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 6 --time-limit 163s -- env CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v34.slate_physics_export issue 8b064333cdf2cb3105a2df465d28de2c1ca599544da22fd979ef4d4d249d725b --graph-first
```

### 2026-12-11 · Independent receipt checks before readback

36939 passed all eight synthetic fixtures including the graph-major permutation and torn receipt rejection. 36947 launched with the declared scorer and extra native pool bounds. Independently check every projection-to-slot mapping, authenticated evidence hash, support flag, selected-peak likelihood broadcast, and the archived vote reconstruction. Verify the candidate-invariant measured weights on each scan to the [frozen conditional issuer](../../scripts/v33/issue_physical.py) tolerance (absolute 1e−6, relative 1e−5). No model in readback. Same CPU-only 4G, two CPUs / 57s cap, ~1.1 GiB RSS, 3–8 CPU-s vs imports, one streaming digest and a single physical pass (~2 CPU-s, .5 GiB).

### 2026-12-11 · First export with the archived zero-domain metadata

36947 produced [the original grid](../../data/tmp/v34_slate_20261211/physics/receipt.json), SHA-256 075fa0502e8a64a499602301036db073e3c2f71b09fa47f66bfd8be1ee54a1d6, 209,052,804 bytes. Loading .77 s, scoring 49.26 s, 45.30 CPU-s, 3.79 GiB peak RSS and 2.47 GiB peak anonymous, CUDA 2.76 GiB allocated, 4.06 GiB reserved. Faster than the proportional estimate from smaller, mostly unique blocks. These timings do not isolate the contributions from reuse or asynchronous loading.

36966 ran [the independent verifier](../../scripts/v34/slate_physics_check.py) in 1.61 CPU-s and .95 GiB RSS (.38 GiB anonymous). All 34,615 slots, 84,107 unique scan and molecule keys, 3,245,385 selected candidate ions and the exact 9,212 historical two-column votes recovered. Maximum candidate-wise observed weight spread per measured ion 8.94e−8. 36968 passed all nine tests, including an independent empty-scan and slot restoration fixture.

### 2026-12-11 · Correcting the instrument domain

The [archive creator](../../scripts/discovery/ion_transfer_ancestry.py) assigned zero to domain and library for every scan. That was suitable for the original query selector but [FoldA observation](../../src/casmi/forward/physics_v5.py) uses domain in collision-energy calibration, transmission, detection and error. [Source exclusion](2026-12-11_v33_response-source.md) studied another shift. The record search found no existing corrected full projection. The first export is an exact extension of the all-zero metadata study, not instrument-sensitive replay. Preserve it as the explicit control.

Apply the authenticated [instrument projection](../../scripts/v33/response_energies_domains.py) to the same 2,053 scans. Expect 738 changed. Re-evaluate only the keys for changed instrument domains, once each, on exactly the same frozen scorer. Do not attach a label or library prior. Keep every unaffected global and per-ion byte, offsets and candidate order unchanged. Create a separately signed grid at `data/tmp/v34_slate_20261211/physics_domains/` with reflinked .npy files and changed rows only. A new consumer can reconstruct corrected pairs directly from this grid. Predict a measurable global likelihood shift on affected acquisitions. BF16 schedule changes prevent attributing every numerical difference to the domain alone. No accuracy claims or reserve.

Same proof and validation cost bounds as above, two CPUs / 4G / 57s for each. One authentication of the parent and source projection, sparse offsets and one real two-row CPU model fixture. Floor ~3 CPU-s and .7 GiB, expected 5–22 CPU-s (.0062 CPU-h) and 1.6 GiB RSS. Updated synthetic CPU fixtures under one CPU / 2G / 32s, .1 GiB/.6 CPU-s floor, expected 1–4 CPU-s and .4 GiB RSS. GPU floor ~10 busy GPU-s for ~30k affected keys. Expect 17–40 GPU-s, 18–38 CPU-s (.011 CPU-h), 2.5–3.0 GiB anonymous, under 4.5 GiB reserved CUDA. Pin costs after CPU geometry and launch via lead only.

### 2026-12-11 · Corrected-domain launch

37024 validated the serving map on 1,315 timsTOF, 330 and 408 other instrument scans. Only the 738 nonzero domain IDs change. The zero library is the serving convention. At 30,192 instances (including 2,264 previously copied keys), 881,530 candidate ions, the grid covers 56,416,399 expanded fragments. Grouping scans of a graph gives 26,975,937 gathered vs 49,293,498 by scan, 26,137,457 distinct. 437 blocks, at most 131,055 fragment pairs and 262 instances. The corrected CPU comparison reused identical measured slots on all scans and matched every paired CPU value for both drawings on 48 peaks. 15.84 CPU-s, 1.38 GiB RSS, .86 GiB anonymous. 37028 passed ten synthetic checks including bitwise unchanged slots and empty changed scans.

From the observed fragment load and 36947, adjust minimum to ~19 busy GPU-s and projected lease to 30–54 GPU-s, ~32 CPU-s, 2.5 GiB anonymous, 3.8 GiB RSS, CUDA reserved ~4 GiB. Bind 5G host, 3 CPUs / 6 GiB CUDA / 87s, only lead launches. Corrected output is a copy-on-write update, all 53,915 unaffected keys checked bitwise including signed zero.

```bash
mlq submit --json --name casmi-v34-slate-domains --cwd "$PWD" --priority 2 --memory 5G --cpus 3 --vram 6G --time-limit 87s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 6 --time-limit 87s -- env CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v34.slate_physics_domains issue 5fb0ad8fe01c10f346afd546dbdf6497584b31cf394b0f91e2358ca219723c9c
```

### 2026-12-11 · Instrument-aware readback

37038 published [corrected FoldA](../../data/tmp/v34_slate_20261211/physics_domains/receipt.json), SHA-256 22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f, 209,067,792 logical bytes (shared extents with 36947). 330 QTOF and 408 Orbitrap scans were recomputed. Loading .92 s, scoring 31.30 s, process 30.34 CPU-s, scope 31.75 CPU-s, 3.10 GiB RSS, 2.29 GiB anonymous and 3.41 GiB including pages. CUDA 2.64 GiB peak allocated, 3.94 GiB reserved. 37050 verified every unchanged global and per-ion bit, the complete candidate assignment, the domain map and file hashes using the [domain verifier](../../scripts/v34/slate_physics_domains.py). 2.63 CPU-s, 1.28 GiB RSS and .49 GiB anonymous.

Of 30,192 recomputed keys 30,069 changed ll_fwd. Mean absolute shift .516996 over the 30,192, maximum 14.33882. Maximum within-scan observed-weight variation remained 8.94e−8. Check whether the 123 identical scores coincide with empty selections and whether any domain group had no numerical change. Read only authenticated globals and counters, no rank or grade. One CPU/2G/21s, ~1 CPU-s and .15 GiB expected vs .3 CPU-s/.08 GiB for NumPy and a streamed hash.

37067 stopped before the counters because input metadata has file digests and no shape section. Read the original metadata through the projection's authenticated axis loader. Same budget.

37074 measured 13,371/13,494 QTOF ll_fwd changes (mean absolute .13593) and 16,698/16,698 Orbitrap changes (.82494), 0/53,915 timsTOF. All 123 stable QTOF globals are nonzero with selected peaks, on exactly three scans. .27 CPU-s and .041 GiB RSS. Inspect the observed support, weights and likelihood range on those scans to see whether no matched products or a constant floor explains the equality. No labels, same hash and CPU budget.

37078 found that scans 234, 1034 and 1035 had two, three and one selected peaks. Across all 41 candidates each, no selected peak matched, all measured predictions were zero and unmatched mass was exactly one. Each of the four global channels was candidate-constant on each scan. This is consistent with a pure noise and absence floor. The 45 altered per-ion scalars on scan 1034 did not change a global likelihood. .33 CPU-s and .041 GiB RSS.

The [instrument-aware grid](../../data/tmp/v34_slate_20261211/physics_domains/receipt.json) is the serving-domain development input. Keep [the zero-domain grid](../../data/tmp/v34_slate_20261211/physics/receipt.json) for exact reconstruction of historical pair results. Neither projection is a rank comparison. Eligibility, training overlap and misses stay with the independent judge.
