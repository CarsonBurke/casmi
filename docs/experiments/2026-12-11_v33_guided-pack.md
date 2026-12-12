---
date: 2026-12-11
line: v33
arm: guided-pack
status: completed
topics: speed, kaggle-serving
result: "Guided RDKit binary packing saved 6–7% CPU and reduced dense temporary + output from 2,304 to 256 bytes per product. All 5,321 proxy product rows byte-exact in two profiles."
---

## 2026-12-11: guided-pack (v33)

The regio-speed test found small absolute savings. Training-slates job 36148 timed all non-IsoRefine C3 together. The guided route packs its complete pre-rerank pool as 2,048 bytes per row and immediately repacks to 256 bytes per row. Records find returned no prior BitVectToBinaryText experiment. Test whether consuming RDKit's packed binary Morgan fingerprints and reversing the bit order per byte cuts this cost without changing any byte, row order, C-contiguity or dtype. Compare against ce56d9a4's GetFingerprintAsNumPy plus np.packbits. Predict ≥1.2× CPU for this function. Mismatches reject the change.

Reuse the 16 proxy bags and 80 retained fold-1 seeds from regio-speed. Collect the actual guided pre-rerank mol objects from all 17 operations on each seed before mass filtering. This deliberately measures a mixed product workload independently of DB search, reranking and model logits. No panel, labels or model. Interleave ABBA per bag with a synthetic warmup. Check exact output bytes for all repeats. Compare total CPU, wall and per-bag ratios, product count, digest, workload preparation and peak RSS. Use scripts/v33/profile_guided_pack.py, reading only the pinned shard. If the hypothesis misses, profile the binary conversion alone before deciding.

CPU estimate 4–10 CPU-s including 2.8 CPU-s imports, ~.5 CPU-s to generate and fingerprint a few thousand products, .98 GiB RSS including imports (~.9 GiB floor), 0 GPU-s. Tests 4–11 CPU-s including ~3 s imports at .9 GiB RSS (~.5 GiB floor). CPUjob caps 2 GiB, 2 CPUs, 38 s profile and 45 s tests.

## 2026-12-11 first measurement and batch variant

CPUjob 36517 achieved 1.063× CPU (.20798 → .19568 s) on two passes over 5,321 unique-per-bag products from 80 proxy seeds, identical bytes, short of 1.2×. All 16 bags improved, minimum 1.036×, median 1.069×. Wall .20867 → .19629 s. Product generation took .30749 CPU-s. Total 3.40 CPU-s, .979 GiB RSS, peak anonymous .53 GB and .84 GB with pages. Largest pool 711 rows. The direct binary path reduces the principal NumPy working set from 2,304 to 256 bytes/row. Test one-thread bulk GetFingerprints + binary translation against both arms and compare only conversion of precalculated bit vectors. Reuse the same sample and CPUjob limits, predicted ~4–10 CPU-s, ~.98 GiB RSS. An improvement due to extra threads would be uninformative here.

## 2026-12-11 second measurement and decision

CPUjob 36523 ABCCBA measured .19361, .17944 and .17514 CPU-s (wall .19425, .17995 and .17564) for NumPy, direct binary and one-thread bulk. Conversion alone consumed .02333 s on one pass. Both profiles emitted SHA256 86ba4638b8bee2a393b54eb24811f4d029a3870b7dcd169a2b2496eed371b4e3. Kept the direct path. The .0043 s bulk advantage across 10,642 rows would require holding the fingerprint tuple and allocating two more buffers per query. The direct version accepts null rows unchanged and writes a contiguous writable output. Timing here excludes scoring and DB retrieval. Neither binary path met the 1.2× prediction.

Peak RSS .979 GiB, .53 GB anonymous and .76 GB with pages, 3.54 CPU-s. CPUjob 36526 passed all 31 guided-pack, regio and serve-slate tests, including all 256 byte values, empty and null rows and guided intermediates. Test job .52 GB anonymous and .71 GB with pages. Ruff passed all changed Python files.
