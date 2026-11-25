---
date: 2026-11-24
line: iso-unified
arm: edit-series
status: completed
topics: shortcut-leakage, metric-key, editsearch-guided
code: scripts/iso_unified/lists_s3.py
result: Product-series guard vetoed 63 draws. Sealed 20,658 bags (6,214 ABSENT), 40,893 direct edits, 54,996 scans, and all 2,313,136 kinetic count keys.
---

## 2026-11-24: edit-series (iso-unified)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Screen new edit chemistry before training

Direct-parent certification and exact held keys do not establish the registered series status of a new drawing. Apply the [Omni-NP rival rules](2026-11-24_omni-np_joint-fit.md) to every direct product's actual packed spelling. Use the registered stereo-free Murcko scaffold and clean-z single-cut half-core vetoes. Drop unresolved spellings and inconsistent formula rows. The physical extension made in [direct-switch-store](2026-11-24_iso-unified_direct-switch-store.md) is reusable at unchanged row IDs. Cancelled 25243 before start so the residual counts target the guarded composition. Require zero contour changes to the protected acquisition population. Predict fewer than 10% of direct rows removed and 105–112k residual counts.

**Compute.** Four CPUs, 5.5 GiB cap and a 420 s limit, zero GPU. About 40k distinct products, 334 MiB registered cut shards and the shared scaffold/cut caches set a .02 CPU-h and .8 GiB minimum. Cold drawing checks and exact list projection should take .08–.24 CPU-h with 1.5–3.5 GiB peak anon. Reuse the existing physical extension and count archives, with no graph rebuild. Forecast any residual GPU work after the signed stage count manifest.

CPU 25248 screened all 40,939 distinct drawings, with no unresolved spelling or cut. The half-core veto removed four keys and the scaffold veto 59. The result retains 40,893 direct-parent edit rows, 18,392 wrong-formula rows and 861,758 total rows in 20,658 bags, including 6,214 ABSENT. The same 54,996 physical scans survive. The projection took 401.59 CPU-s and 3.31 GiB peak anon, with most time in new cached cuts. Residual staging took 4.96 CPU-s and 1.32 GiB peak anon.

## 2026-11-24 · Count the strictly guarded residual

Project 2,201,809 previously sealed count keys and borrow 665 Stage 2 physical counts. Count only 110,662 missing keys in 47 staged batches, 69.77 million fragment–peak tests and about 0.59 GB input buffers. The measured count-rate minimum is 1.8 GPU-s. Forecast 2–6 GPU-s of kernels and 13–30 s whole-process wall, using 2.6 GiB VRAM, 2.1 GiB host, three CPUs, priority 2 and a 100 s attempt. Peak VRAM forecast 1.7–2.0 GiB (one-shape lower bound ~1.2 GiB); host anon 1.2–1.5 GiB (~.8 GiB minimum). Seal all 2,313,136 keys through cpujob with one CPU, a 1.5 GiB cap and 45 s attempt, expecting .3–2 CPU-s and .6 GiB anon (.3 GiB minimum).

GPU 25255 completed all 110,662 counts in 47 staged batches in 16 s wall, including startup and buffer transfer. Peak GPU was 2.0 GiB and peak host anon 1.53 GiB. Kernels occupied 8% of the entire small residual lease. The remaining fixed process and transfer cost is visible at this batch count. [Count receipt](../../data/tmp/iso_unified_20261124/geometry-strict/counted.json)

CPU 25273 verified all 2,313,136 unique count keys, maximum window 16, in .65 CPU-s with .51 GiB peak anon. `lists-s3-strict/edges.json` binds the complete count archive to the series-qualified roster. The partner's strict fit uses the counted release and separately opens the graph extension. [Roster](../../data/tmp/iso_unified_20261124/lists-s3-strict/manifest.json) · [Count seal](../../data/tmp/iso_unified_20261124/lists-s3-strict/edges.json)
