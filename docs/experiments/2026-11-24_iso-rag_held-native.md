---
date: 2026-11-24
line: iso-rag
arm: held-native
status: completed
result: "Verified native geometry for both 358-owner lanes, 119,175 exact edge pairs and a signed no-identity donor sidecar. Matched scorable twins cover 354/358 selection and 355/358 calibration."
topics: eval-protocol, metric-key, shortcut-leakage, c3-absent-truth, library-matching
scratch: data/tmp/iso_rag_20261124
---

## Construction of native held selection and calibration probes

Use the [sealed 358/358 independently held owners](2026-11-24_iso-rag_independent-selection.md).
Retain all 716 owner denominators and all 1,923 chosen acquisitions.
Issue a truth-present plus an ABSENT bag with the same acquisitions.
Use unlabeled same-formula catalogue rivals, corrected-key deduplication
and the signed reserved/outer/fit embargo. Replace a fixed hash-chosen
rival with the truth in the present view so pair widths agree whenever
at least one rival exists. The protocol measures constructed,
50:50 absence. Unsupported pairs keep their denominator rows.
Predict at least 700 matched-width owner pairs and zero learned fit,
score-selection and acquisition-copy joins in the issued owner
populations under the registered inheritance guard.

### Roster and donor declarations

- Candidate issuance reads the exact formula buckets and cached
  corrected keys for up to about 55,000 distinct selected drawings.
  Predict .05–.25 CPU-h, minimum .04, at most 1.3 GiB anon, four
  CPUs, 3.5 GiB inclusive and zero VRAM. Use an upper limit of 6 min.
- Donors use one informative measured pivot per owner for candidate-blind
  retrieval under the guarded fit acquisition allowlist and the full
  766-key and 14,225-row reserve veto. Preserve all native acquisitions
  for alignment and disable independent exact bits in both lanes.
  Actual previous fit index cost predicts 65–140 CPU-s, minimum 65,
  2 GiB anon, four CPUs, 6 GiB inclusive and zero VRAM. Set 130 s
  wall limit. Native attachment signs the geometry bytes and is a
  separate metadata read, <6 CPU-s, under .5 GiB anon.

### Native geometry declaration

Prepare shared exact drawing graphs, native spectra and physical
candidate/acquisition work once for the two twins and both lanes.
The maximum is 124,995 distinct native geometry pairs across
1,923 scans. CPU forecast .03–.45 CPU-h including graph cache misses,
minimum .025, with 1.2–2.8 GiB anon, four slots, 5 GiB inclusive
and 9 min limit. Declare exact missing pair/batch counts before the
required GPU edge count. Score selection and fit its absence
calibrator on separate immutable role receipts.

### Measured roster bounds and calibration read

Exact catalog formula offsets limit the roster to 51,491 sampled
representatives, with 2,221 direct cached key bindings. Maximum
new key work is 49,270 drawings. Use four CPUs, 3.5 GiB inclusive,
0.7–1.6 GiB anon and a 330 s job cap. Revised CPU forecast .04–.23 h,
minimum .003–.009 h for the metadata/cache pass plus actual misses.
Mask rival corrected keys and raw aliases shared across issued
lanes in addition to reserved and outer truth identities.

Score one named role at a time and bind each score table to the
native edges, model, backbone and optional library sidecar. Compute
full-denominator expected MRR@25 on primary bags and joint list
NLL on paired eligible owners. Use the chosen selection checkpoint
for calibration. Fit a monotone slope and bias to
`z_absent - logsumexp(candidate scores)`, with .001 ridge to the
native logits. Use five formula/copy-component folds for calibration
NLL, Brier and ten-bin ECE. The final slope and bias use the whole
calibration lane. Its scope is the constructed 50:50 stress test
prevalence. This read is cheap CPU after signed GPU scoring.

## Issued held rosters and blind references

Job 25413 issued 1,432 bags over 716 owners and 1,923 scans, with
86,733 candidate rows and 42,223 distinct drawings. Selection has
354/358 width-matched pairs and calibration 355/358. Seven
truth-only primaries and their empty ABSENT twins stay in the
denominator. Cross-lane corrected key and raw alias intersections
are zero. The geometry count before graph usability filters is at
most 119,175 candidate/acquisition pairs. This job used 78.93 CPU-s,
2.23 GiB anon and 3.33 GiB inclusive. Parallel first-time cache
fills exceeded the initial anonymous-memory forecast.

Job 25414 issued 2,860 blind slots from 2,813 distinct native
reference scans. Selection has 1,432 slots across all 358 owners;
calibration has 1,428 slots across 357 owners. All 716 owner
denominators are retained and identity bits are disabled.
The fit-only reference allowlist has 844,670 acquisitions.
The job used 106.32 CPU-s, 3.00 GiB anon and 5.35 GiB inclusive.
Four search processes and mmap index access explain the higher
anonymous peak compared with the initial allowance.

## Native graph and edge count

Job 25415 packed 42,223 graphs, all 1,923 physical scans and 86,733
candidate rows. The 16,675 shared graph-cache misses account for
most of the work. It used 76.46 CPU-s, 3.56 GiB anon and 4.75 GiB
inclusive. All source scans pass the native admissibility check.
The native matched set remains 354/358 selection and 355/358
calibration pairs. The exact count input has 119,175 physical
candidate/acquisition keys, 52 staged batches and 77,663,731
fragment-peak cost pairs.

Run the native CUDA counter on the sealed, prepacked batches.
The measured 110,662-key predecessor (25255) used 2.0 GiB device,
1.53 GiB host and 16 s wall. Forecast 2–6 GPU-s, floor 2 GPU-s
plus .02 s minimum PCIe transfer for the 593 MB input. Allow
.003–.009 CPU-h for startup and receipts, 2.2 GiB host, 2.6 GiB
VRAM, three CPU slots and 95 s at priority 2. After the native
CPU prep, the count lease reads sealed inputs and publishes the
exact edge geometry once.

Bind the independent reference slots to those bags, keeping the
same physical donor roster for both variants. The feature assembly
floor is 23.6 MB of candidate/donor pair arrays, one signed raw
payload verification and sparse alignments. Based on completed
np500/H1 sidecars, forecast 8–44 CPU-s, minimum 5, 0.65–1.5 GiB
anon and 4.5 GiB inclusive, two CPU slots and 100 s, zero VRAM.

Job 25417 stopped before creating CUDA state. Its snapshot-relative
`data/` path addressed the worktree's missing data link. Resolve and
verify the shared native manifest before submission and use its
absolute path with the same sealed snapshot, work and resource limits.

Job 25420 sealed 119,175 edge counts with widest hit window 12.
The exact output keys match the staged physical pair arrays.
The run used 1.9 GiB peak VRAM, 1.49 GiB anon and 22 s scoped
wall. Whole-lease GPU activity was 6%, with startup, transfer and
publication dominating this short count. The geometry subphase
used 17.46 CPU-s and 2.08 GiB inclusive.

Job 25418 assembled the held sidecar with 1,432 bag slots, 86,733
candidates and 110,625 sparse native peak rows. It used 20.59 CPU-s,
1.69 GiB anon and 4.28 GiB inclusive. The serving sidecar reader
verified the original native table and packed store digests, bag
and candidate key arrays, and zero identity bits. The two roles
remain disjoint by corrected truth key, formula and copy component.
All 716 primaries and their ABSENT twins stay in the denominator.

Score exactly one named role using `score-bags --bag-lane selection`
or `--bag-lane calibration`, with `held-native/` as both bags directory
and native table. Use `--library-sidecar default=…/held-sidecar` for
the library arm. The reader signs each lane's score rows and policy.
`scripts.iso_rag.held_read` checks that the chosen selection read and
calibration score share exactly the same checkpoint and policy.
The measured artifact is a native, role-bound benchmark. Training,
checkpoint selection and scored calibration have yet to run.
