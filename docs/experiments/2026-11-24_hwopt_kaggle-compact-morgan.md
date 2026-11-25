---
date: 2026-11-24
line: hwopt
arm: kaggle-compact-morgan
status: completed
result: "compact overlay replaces 23.615 GB dense Morgan payload with 4.738 GB (−79.94%); 0 bit mismatches on 2,030,708 dense-covered window rows, 1,021 stratified rows and 1,024 fresh RDKit comparisons; ordered window reads visited 103.21 MB for 101.35 MB of unique blocks; 10 focused tests passed; T4 wall unmeasured"
topics: kaggle-serving, speed
---

## 2026-11-24: kaggle-compact-morgan (hwopt)

Question. Can the 4,737,648,086-byte Morgan rows store replace the 23.6 GB dense isomer
attachment in the frozen W1 overlay while preserving its inverse-cache bit records and guided scores?
The `records find 'morgan-rows-v1'` read found the existing store in
[data.md](../data.md) and the [maint catalogue gate](2026-11-23_maint_kaggle-offline-catalogue.md).
The fsi-fix log's dense copy took 645 s on Kaggle at 37 MB/s. The compact store is bound to the same
91,048,415-row DB, SHA a5ae36bc. Its extra 226,692 rows were already computed from the drawings.

Prediction before the fixture job. The frozen cache's candidate fingerprints are bit-exact under the
existing append interface, including fallback for a drawing off the exact index and a partial
catalogue. The compact plan appends known drawings in sorted DB order, so each compressed block is
read at most twice on the fixture at the deployed one-task-per-block-size ratio. The guided
comparison is bit-exact for duplicate and mismatched rows, no-reference queries, and bounded
sub-batches. Staging refuses a store of another DB and never attaches both representations.
Predict 7–45 wall s, 5–30 CPU-s, 1.0 GiB peak anon and 0 GPU-s, VRAM and busy. Analytic minimum is
one import of each staging fixture and the test reader's compact decoder and Morgan runtime.

The dense and compact store payloads differ by 18.88 GB (80.0%) before changing the bytes read at lookup.
The end-to-end T4 effect depends on copy placement, overlap with foreground work and decompression cost.
The unit check measures exactness and compressed visits, not a T4 speed capture.

First fixture job 24951 passed the three staging tests. Its runtime fixture failed while encoding
test data: NumPy rejects a leading -1 mixed with uint16. Cast the small fixture record to signed
integers before differencing. Rerun both test files with the same CPU-only predictions.

Real asset gate prediction, before the count. Compare compact and dense packed bits on the 16-query
cut's pool and guided windows at 20 ppm, plus 20,000 uniformly spread database rows. Use the frozen
reader and at most 65,536 selected rows per read. Dense rows dropped from its source are excluded
from this comparison. Predict zero mismatches, fewer than 2% repeat visits over unique compressed
block bytes and 1.9–2.2 million queried database rows. Expect 12–50 wall s, 10–35 CPU-s, peak anon
0.8 GiB and GPU-s, VRAM and busy 0. Analytic work is one streaming mono scan, about 0.5 GB of dense
bits, compressed blocks for the selected rows and O(selected bits) decoding.

The second fixture run 24961 reached the actual decoder, then the fixture's key-index builder
rejected its path. The file now uses the frozen cache's numeric index-part name. Prediction for the
same focused test files remains as above.

Before the real asset gate, reduce the scattered supplement to 1,024 uniformly spread rows. Twenty
thousand scattered probes would read most of the compressed store and tell us little about the
serving read pattern. Account separately for the windows and the scattered rows. Keep the same timing
and memory prediction. Stage the real compact arm first using the frozen B+C+X4 overlay with updated
Stage 2, the existing compact source, and no dense asset. Predicted staging 15–70 wall s, 9–30 CPU-s,
peak anon 0.5 GiB, VRAM and GPU busy 0. The minimum is a single reflink and one receipt digest per file.

The compact release and 16-query bit gate passed. Before sealing, check drawing hashes in the
real file (three database row groups) and compare 1,024 selected stored fingerprints against fresh RDKit.
Include dense-missing drawings within the same groups. Predict zero disagreements, 5–25 wall s,
5–15 CPU-s, peak anon 0.6 GiB and GPU-s, VRAM and busy 0. This supplementary check reads only
three SMILES columns of one row group apiece; the minimum work is materializing those chunks and
computing 1,024 small molecular fingerprints. The focused unit read also exercises local overlay links
and rejection of links back to the input mount, at the previous CPU prediction.

Before the release-selection gate, add a compact marker to the staged overlay's header. The normal
arm metadata builder drops its inherited dense attachment only when the local marker, compact files,
reader and exact served database match their manifests. The regular uploaded e2e and stress receipt
checks follow. Predict that every malformed, legacy and modified fixture keeps the dense attachment
and only the matching fixture removes it. Staging and verifying the real declaration costs one new
receipt digest pass to stage and a streaming verification pass over 7.38 GB of local compact payload
and database during arm assembly. Expected 20–85 wall s and 12–35 CPU-s, peak anon 0.5 GiB, and
0 GPU-s, VRAM and busy. Expected focused fixture job 4–15 wall s, 3–10 CPU-s, peak anon 0.5 GiB,
0 GPU-s, VRAM and busy. The minimum is one read of each file being checked.

## 2026-11-24: results

- **Actual artifact parity**, mlq 24966. The 16-query window union contained 2,030,809 DB rows.
  Dense omitted 101. Every one of the other 2,030,708 packed fingerprints matched, as did 1,021 of 1,024
  stratified samples covered by dense. On the window union, 616 compact block visits covered 103.21 MB
  versus 101.35 MB across 605 distinct blocks, a 1.84% repeat overhead by declared block bytes. Visiting a
  block does not imply decoding its tail or issuing device I/O for all of it. The job took 10 wall s and
  4.74 CPU-s and peaked at 0.23 GiB anon (9,359 MemoryHigh events and no VRAM). Evidence:
  `data/tmp/hwopt_20261124/compact-morgan/{check.py,asset-check.json}`.
- **Exact drawing and formerly dropped coverage**, mlq 24973. Every row of three stratified portions of the
  database, 1,024 total including 369 dropped by dense, bound to the correct SMILES hash and matched fresh
  frozen RDKit fingerprints. The run took 3 wall s and 1.03 CPU-s, with peak anon 0.24 GiB, no MemoryHigh
  events and no VRAM. Evidence: `data/tmp/hwopt_20261124/compact-morgan/{check_drawings.py,drawing-check.json}`.
- **Frozen entry points and selection**, mlq 24981. Ten focused tests passed. They checked exact cache
  records and guided similarity scores against ordinary runtime fingerprints, preserved caller order and repeats,
  bounded block reads, allowed local overlay links, rejected links into the mount and kept dense for mismatched
  receipts. The job took 9 wall s and peaked at 0.14 GiB anon, with no GPU use.
- **Verified release**, mlq 24983. The compact payload is 4,737,648,086 B against 23,614,556,346 B dense.
  The staged local overlay is
  `data/tmp/hwopt_20261124/compact-morgan/kaggle/casmi-overlay-hwopt-compact`.
  Release SHA-256 `ceb9297f192b5583e309d5eae86240451e381760ca0375acf8a28f7e3b94fffc`.
  The local metadata at `data/tmp/hwopt_20261124/compact-morgan/kernel/kernel-metadata.json` selects the stage-2
  overlay and inverse catalogue with no dense mount. The normal metadata selection verified the same sources
  locally without invoking a push. Staging and verification took 21 wall s and 10.11 CPU-s and peaked at 0.17 GiB
  anon (433 MemoryHigh events and no VRAM).

The exact database pin binds row identity. Compact payload parity was measured for this artifact with the
frozen RDKit, and stage receipts verify the selected local payload. The serving reader relies on ordinary
immutability of its localized dataset after setup. The dense copy previously started in the background, while the
compact payload enters serial bundle localization. The bytes reduction therefore does not fix the end-to-end
critical-path time delta by itself. Kernel wall on physical T4s remains unmeasured.
