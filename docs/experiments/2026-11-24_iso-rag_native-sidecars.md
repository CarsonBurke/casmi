---
date: 2026-11-24
line: iso-rag
arm: native-sidecars
status: completed
result: "Verified 11 signed sidecars for strict fit and four panels. Blind W1 exact truth evidence covers 28/40 NP C1 and 57/136 public C1 bags. The library-free panels have zero identity bits."
topics: library-matching, analogs, speed, eval-protocol
code: scripts/iso_rag/pack.py
scratch: data/tmp/iso_rag_20261124
---

## Signed peak and candidate feature assembly

After the [production input staging](2026-11-24_iso-rag_production-inputs.md)
binds blind measured donor slots, build the actual nn.Module inputs:
source-native physical peak positions, matched channel and direct masks,
measured donor scalars, cached Morgan similarity and exact directional
candidate-minus-donor formula counts. Verify sparse row bounds, candidate
drawing and graph generation, and signed outputs. Predict exact donor bits
are zero for all three library-free families. Expect four blind guarded
donors in at least 95% of scorable bags before requiring a peak-level
match. Denominator/eval targets are fixed by the upstream panel receipts.

Prefix preparation declares and checks each full native input independently.
No training or model checkpoint is read during feature assembly.

- np500-k128, 975 bags and 83,678 native candidate rows. Pair payload
  floor 22.8 MB. Read/hash signed library and native input payload once;
  use cached per-drawing fingerprints. Expected .015–.075 CPU-h,
  floor .008, 0.9–1.8 GiB peak anon; 4 GiB inclusive, two CPUs,
  180 s command limit, zero VRAM.
- H1-k128, 308 bags and 38,540 rows. Pair payload floor 10.5 MB.
  Same library inputs with fewer candidate and peak rows. Expected
  .008–.04 CPU-h, floor .005, 0.8–1.5 GiB peak anon; 4 GiB inclusive,
  two CPUs, 150 s command limit, zero VRAM.
- Clean-z, 685 native queries across seven shards, 68,104 corrected
  candidate rows and 2,740 already qualified distinct donor slots.
  Reuse signed resolved-path hashes and raw mapped stores across
  shards. Candidates and sparse native alignments are the work floor.
  Expected .03–.15 CPU-h, floor .01, 1.0–1.9 GiB anon, four CPUs
  and 5 GiB cap including page cache, 6 min command limit, zero VRAM.
- Strict fit, 20,658 native bags with 82,616 donor slots after copy
  closure and 861,758 candidate rows. The dense pair-feature floor
  is 234 MB and all physical peak arrays are reused as mmap. Estimate
  .08–.25 CPU-h, floor .05, 3.2–4.5 GiB anon, four CPUs and 7 GiB
  inclusive, 9 min command limit, zero VRAM. The published sidecar
  binds the three excluded fit bags and usable source rows. Reports
  based on its frozen backbone must mark inherited copy exposures.
- W1 union-128 has 2,750 bags, 351,632 candidate rows and 10,917
  guarded donor slots. The dense pair-feature floor is 95.6 MB.
  Predict .012–.06 CPU-h, floor .008, 1.4–2.5 GiB anon, four CPUs
  and 5 GiB inclusive, 150 s command limit, zero VRAM. The W1
  copy-exposure flags govern qualified scoring denominators separately.

## Completed library-free sidecars

Job 25348 issued 975 np500 bags, 83,678 candidate rows and
117,897 matched native peak positions (34 MiB). It used 6.14 CPU-s,
0.67 GiB anon and 3.80 GiB inclusive. Job 25349 issued 308 H1 bags,
38,540 candidates and 66,270 matched positions (17 MiB), using
4.17 CPU-s, 0.63 GiB anon and 2.85 GiB inclusive.

Job 25352 issued all seven clean-z shards. It contains 47,633
matched native peak positions across 1,843/2,146 acquisitions.
Every one of the 685 scoreable bags has measured alignment evidence.
All exact-identity masks are zero. The shared cache builder wrote
24,202,088 array bytes and used 138.02 CPU-s with 2.72 GiB anon
and 4.75 GiB inclusive. Actual anon exceeded the forecast, with
the shared key/fingerprint cache and live per-shard graph projection,
while mapped pages stayed inside the declared 5 GiB cap.

## Strict fit sidecar

Job 25366 issued the production fit sidecar (363 MiB) with 20,658
bag slots, 861,758 candidate rows and 1,420,494 matched native peak
positions. Its manifest binds the signed three-bag exclusion file;
pass that same file to both Stage 3 fit arms. The three excluded
bags have no donor evidence and are removed before the fit.
The pack took 83.88 CPU-s (.023 CPU-h), 3.11 GiB anon and 6.65
GiB inclusive. Reusing the existing fingerprint and peak stores
kept CPU time below the initial estimate.

## W1 candidate-empty bags

Job 25390 stopped at the native peak check after 9.59 CPU-s.
The frozen W1 scorer materializes scans for candidate-bearing bags.
Qid 910 has zero nominees. Its physical acquisition is covered by
the query receipt and absent from the native spectral arrays.
Preserve all 2,750 bag IDs and leave the empty candidate bag without
sidecar evidence. Require complete native acquisitions for all
2,749 candidate-bearing bags. Repeat assembly from the same signed
input with the prior 5 GiB, four CPU and 150 s declaration.

Once sealed, verify that the physical bag and candidate key arrays
match the signed roster, and compare the actual exact-identity
feature on held truth rows with the earlier C1 opportunity bounds.
This diagnostic reads only the frozen labels and feature bits.
Predict at most 33/40 NP and 77/136 public C1 bags with exact truth
donor evidence under blind top-four retrieval, and zero bits on
the three library-free families. The size floor is the signed
candidate/bag arrays and metadata ledgers, under .002 CPU-h and
.5 GiB anon. This does not evaluate a model or choose any donor.

## W1 sidecar and output verification

Job 25395 issued 2,750 bag slots, 351,632 candidate rows and
215,948 matched native peak positions (117 MiB). Qid 910 remained
in the denominator with no nominee or packed scan features.
The job used 13.37 CPU-s, 1.51 GiB anon and 4.75 GiB inclusive.
The observation supports one CPU slot for a repeat with warm
fingerprints and the same cap for mapped pages.

Verified every output digest across all 11 sidecar manifests and
the fit-exclusion binding. The W1 native scorer projection exactly
matches its candidate-key and bag arrays. A post-assembly join
with the frozen labels measured independent truth reference bits
on 28/40 NP C1 and 57/136 public C1 queries, below their
candidate-conditioned opportunity bounds of 33/40 and 77/136.
These are whole-roster donor coverage counts. The separately
signed W1 quarantine applies to inherited-backbone scores. The
np500, H1 and all seven clean-z shards have zero identity bits.
