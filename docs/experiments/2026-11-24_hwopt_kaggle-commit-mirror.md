---
date: 2026-11-24
line: hwopt
arm: kaggle-commit-mirror
status: completed
result: "reduced visible commit's 16 molecules require 2.681 GB of mirror reads (271,498 rows, 16 spans), down 84.0% from 16.794 GB for all 400 visible molecules (6,205,677 rows, 300 spans); 12 focused tests pass, including unchanged full spans on rerun"
topics: kaggle-serving, speed
---

## 2026-11-24: kaggle-commit-mirror (hwopt)

Does a reduced Kaggle commit stage inverse features only for its selected molecules?
`records find '16 visible'` located the
[16-molecule reduced commit protocol](2026-11-24_kaggle_d1-rows-lowlit-np-board-probe.md).
The [catalogue I/O model](2026-11-23_maint_kaggle-offline-catalogue.md) found that preserving sparsity
matters: the e2e16 spans reach 12 of 92 shards versus 54 for visible400, with 49–58 s versus
211–267 s modelled at the two measured mount rates. Those are separate query sets from the reduced
commit's first 16, so they predict scale and direction only.

Before this change the writer kernel started the inverse mirror from the raw parquet before
hardening and selecting the reduced commit. Use one hardened, selected path for both the mirror
and the test converter; the submission still uses the whole sample. Expect exact span endpoints
and the same full spans for reruns and commits that do not match the visible placeholder hash.
On the regression fixture the selected test has two spectra of molecule a, with 5 of the former 6
catalogue rows mirrored. Unit checks only, no GPU work. Expected 8–20 wall s and 6–18 CPU-s, peak
anon 1 GiB, VRAM 0 and GPU busy 0. The analytic minimum is three cold child imports of Polars and
PyArrow plus only 13 DB rows per case.

Read prediction for the actual pinned visible placeholder, before the CPU count. Run the frozen mirror's
exact range planner for all 400 and again for the sorted first 16. Count its byte ranges without copying
any payload and read the mass column once for both arms. Predict 2.5–5.5 GB scheduled for the first 16
against 18–44 GB for all 400, a reduction exceeding 70%. Expect 4–20 wall s, 4–14 CPU-s, peak anon 0.5 GiB,
GPU-s and VRAM and GPU busy 0. Analytic minimum is one scan of the 0.73 GB mass column and offset probes per
touched shard. The count measures requested bytes under the existing coalescing rule. Mount timing remains an estimate.

## 2026-11-24: results

- **Fixture**, mlq 24908. All 12 focused writer kernel tests passed (102 deselected). The reduced commit passed
  both spectra of molecule a to the converter and mirrored rows [3, 8) only. The scoring rerun and the unpinned
  input both received every row and mirrored [3, 8) and [12, 13). The job took 3 wall s and 0.95 CPU-s, with
  0.09 GiB peak anon, 0 MemoryHigh events and VRAM 0.
- **Byte count**, mlq 24909. The real planner scheduled 2,680,621,287 B for the first 16 visible molecules and
  16,793,977,642 B for all 400. The reduced commit saves 14.11 GB, or 84.0%. The full read was 6.7% below the
  predicted lower bound. The count took 8 wall s and 1.62 CPU-s, peak anon 0.13 GiB, 0 MemoryHigh events and
  VRAM 0. The planner reused the same DB mass scan and allocated no catalogue payload. The count script is
  `data/tmp/hwopt_20261124/commit-mirror/count.py`.
