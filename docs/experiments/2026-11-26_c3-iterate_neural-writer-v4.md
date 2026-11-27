---
date: 2026-11-26
line: c3-iterate
arm: neural-writer-v4
status: completed
result: "Blind fitted-K5 v4 passes promotion: MRR@25 .06002→.08411 (+.02409, 95% CI [.00889,.04235]) and Top-25 57→96/738. z_np 27→31 and z_other 30→65."
topics: generation, writer, c3-absent-truth, shortcut-leakage, eval-protocol
code: scripts/editsearch/c3_neural_context_v2.py, scripts/editsearch/c3_neural_synth_run.sh, src/casmi/aligned/writer_synth.py
scratch: data/tmp/c3_neural_writer_v4_20261126
---

## 2026-11-26 · Released 24k writer under blind formula selection

The [v4 supplied-formula study](2026-11-25_writer-analog_stage2-v4-24k.md)
reported .0612 C3 MRR@25 and 198/738 raw hits. The [measured
blind baseline](2026-11-25_c3-iterate_neural-formula-scorer.md)
with fitted K5, MSG, and external scoring reached 27/204 z_np
and 30/534 z_other. Replay the exact 738 queries, original
3,816 formula request prompts, 330,800 draws and Q64 RNG
waves. Keep MSG and the original v2 verifier snapshot, model,
permutation gate and two-unit geometry. Pair by family with
2,000 replicates. Primary read is fitted Z pooled MRR@25 with
each cohort, Top-25 query changes and raw outside-direct hits.
Predict 10–30 additional outside-direct keys and +.010 to
+.040 pooled MRR@25 against v2. Require positive pooled MRR
and neither subgroup decreasing for promotion.

Pin release `422798947960718463bec63ef5c389360b834ca99e0db9244324e186d8d5aae8`.
The sealed record and fit recipe both give 24,000 updates,
WSD warmup 500, decay 6,000. Verify the full 15-role admission,
the four synthetic neighbor arrays, eleven synthetic peak
arrays, V4 teacher proof and V3 writer closure. Array digests
were reconstructed after training. The model-bundle comparison
includes the longer fit, training data and context architecture.

For v4, preserve all existing prompt columns and add the
measured slot-kind (zero) and reverse absent-weight fraction.
Use native carrier preprocessing on each exact archived donor
scan, with 128 acquired peaks and the native 64 merged cap.
The reverse shift uses the requested neutral formula, so
precursor-only and fitted prompts both get label-free evidence.
The extra channel never changes which physical donor was read.

CPU admission and projection each scan the bound files once.
Forecast 10–45 CPU-s (floor 7 from file bytes and carrier bank),
under 1.7 GiB anonymous. Profile exact real waves, max 13.25 GiB
device at 3,900 MiB host, forecast 40–140 lease-s (floor 36 useful
GPU-s) and ≥80% steady activity. Decode has the same 104 grouped
rounds, expected 155–285 lease-s (floor 110 useful GPU-s), VRAM
peak times 1.25 and 6 min cap. Assembly needs one 330,800-row
attempt tape pass (4–16 CPU-s). Exact chemistry deduplicates
canonical drawings and reuses the v2 key ledger. Forecast
.6–1.3 CPU-h (floor .4) under 4.1 GiB anonymous, four CPUs,
5,200 MiB and 25 min cap, informed by v3's 14 min interruption.
The frozen verifier reuses exact v2 graph-scan and ordered-bag
scores. Forecast 35–110 CPU-s for geometry (floor 25), 55–160
lease-s for score (floor 30 useful GPU-s), 6 GiB VRAM. Two
late signed reads need 4–20 CPU-s and under 1.4 GiB anonymous.

CPU 27071 passed 15 tests. Admission 27073 verified all roles
and array bytes in 14 wall seconds and .57 GiB anonymous.
CPU 27075 projected 13,443 occupied slots in 24 wall seconds
and .67 GiB anonymous, with nonzero absent weight in 11,752
slots. The four archived features compare exactly at decoder
entry and the new slot-kind is zero. The pinned verifier
snapshot matches all five archived scoring module hashes.
GPU 27078 is queued for the representative Q64 qualification.
[Admission](../../data/tmp/c3_neural_writer_v4_20261126/admission.json),
[measured feature seal](../../data/tmp/c3_neural_writer_v4_20261126/context-v2/features.json).

GPU 27078 matched all 108,888 prefix log-probability terms
exactly. The profile measured 98.625% steady activity and
projected 169.0 seconds for the complete tape. The full
profile lease used 50 seconds, 10.2 GiB device peak and 2.3
GiB peak anonymous. Replay 27089 uses the qualified geometry
and 13.3 GiB measured-margin reservation.
[GPU qualification](../../data/tmp/c3_neural_writer_v4_20261126/profile.json).

## 2026-11-26 · Raw endpoint before native ranking

Once the v4 writer ledger seals, run the same exact outside-
direct and issued-support read as v2 and v3. The v3 read took
12 wall seconds and .68 GiB peak anonymous on two CPUs.
Forecast 4–12 CPU-s, with one projection and exact join as
the work floor, 1,600 MiB and a 60-second cap. Compute each
subgroup's best possible MRR from its complete sealed roster
before interpreting the independent scores.

## 2026-11-26 · Matched v4 draw tape sealed

GPU 27089 sealed all three blocks in 194 lease seconds at
10.2 GiB device and 2.2 GiB anonymous peaks. GPU activity was
76% over the whole lease. CPU 27123 assembled 330,800
attempts in 19 wall seconds at .68 GiB peak anonymous.
Checksum-verified EOS completion was 329,384/330,800 for v4,
329,537 for v2 and 329,766 for v3. CPU 27126 is certifying
the v4 chemistry ledger, with 145,979 novel drawing identities
and 144,526 inherited measured-writer identities available.
[Draw tape](../../data/tmp/c3_neural_writer_v4_20261126/tape/draws.json).

## 2026-11-26 · Sealed matched support

CPU 27126 certified the shared tape in 990 wall seconds,
3,143 CPU-s and 3.14 GiB peak anonymous. Its two formula
arms address 359,000 logical attempts through the shared
330,800 physical tape. CPU 27137 read the exact support in
seven wall seconds at .71 GiB peak anonymous. The v4 and v2
receipts bind identical truth and outside-direct query rows.

| Cohort | Outside-direct raw v2 → v4 | V4 raw gains / losses | Outside-direct issued v2 → v4 | V4 issued gains / losses |
|---|---:|---:|---:|---:|
| z_np (204) | 6 → 12 | 9 / 3 | 5 → 9 | 6 / 2 |
| z_other (534) | 44 → 91 | 54 / 7 | 27 → 62 | 41 / 6 |

The v4 fitted menu recovers 103 outside-direct truths, 16
more than its equal-attempt precursor-only writer control.
Of the 103, 52 have a wrong incumbent precursor formula.
The issued slate has 31 available truths on z_np and 65 on
z_other including the frozen fitted-MSG hits. The resulting
rank-one MRR ceilings are .15196 and .12172. Both subgroups
can still pass the promotion gate. CPU 27136 prepares the
changed slates for the original independent verifier.
[Sealed v4 support](../../data/tmp/c3_neural_writer_v4_20261126/writer-read/read.json).

## 2026-11-26 · Paired receipt label correction

27142 compared the exact v4 writer read to v2, but its generic
challenger key was `v3`. Replay only the signed paired CPU join
to a separate receipt with the release-specific key `v4`. All
counts, score inputs and paired estimates must match the first
read bit for bit after renaming that key. Forecast 4–12 CPU-s,
floor one signed join and family bootstrap, 1,600 MiB and one CPU.

CPU 27143 finished in eight wall seconds at .63 GiB peak
anonymous. All 1,476 per-query rows and paired estimates
match after renaming. The independent calculation of the
z_other v4 mean differed by 1.4e-17, one floating-point ULP.

## 2026-11-26 · Independent rank conversion

CPU 27136 staged 75,575 changed rows and 93,547 new
graph/scan pairs in 42 wall seconds at 4.23 GiB peak anon.
GPU 27138 reused 42,915 archived score rows and completed
the exact 733-batch native read in 97 lease seconds at
4.8 GiB device, 3.0 GiB peak anonymous and 27% lease GPU
activity. Its measured memory stall was 7%. CPU 27141
verified the signed native slate in 14 seconds at .75 GiB.

| Cohort | Top-25 v2 → v4 | V4 gains / losses | MRR@25 v2 → v4 | Paired difference [95% CI] |
|---|---:|---:|---:|---:|
| All (738) | 57 → 96 | 47 / 8 | .06002 → .08411 | +.02409 [.00889, .04235] |
| z_np (204) | 27 → 31 | 6 / 2 | .10135 → .10652 | +.00517 [−.01067, .02280] |
| z_other (534) | 30 → 65 | 41 / 6 | .04423 → .07555 | +.03132 [.01195, .05337] |

All 71 outside-direct truths nominated by v4 reached Top-25.
The eight v2 Top-25 losses were absent from the v4 issued
slate. The nominated support gain is distinct from the rank
quality signal on shared truths. V4 also reached .08411
pooled MRR compared with .06237 for its equal-attempt
precursor-only control, with the same measured donors and
independent scorer. The pooled estimate and both subgroup
point estimates clear the registered release-replacement gate.
The z_np interval includes zero. This experiment qualifies
the fixed blind clean-z policy.
[Corrected paired read](../../data/tmp/c3_neural_writer_v4_20261126/compare-v4/read.json),
[native score seal](../../data/tmp/c3_neural_writer_v4_20261126/native/native.json).
