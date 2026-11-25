---
date: 2026-11-24
line: hwopt
arm: kaggle-entropy-stamps
status: completed
result: "FSI-fix guarded hybrid donor search 11.00 to 3.39 CPU-s (3.24x), 80,657,271 FP32 scores and donor order exact across 63 scans; ~39 s four-worker visible400 projection; derived overlay sealed, 105 CPU tests pass"
topics: analogs, kaggle-serving, speed
---

## 2026-11-24 · prediction before replay

The analog-ctx entropy parity record measured 2.36× for the in-tree duplicate detector. The
frozen FSI-fix overlay still constructs stock ms-entropy 1.5.2 in its index reader. Stage 1 searches
once and guided Stage 1 and Stage 2 consume the same hits. The [v7 profile](2026-11-23_kaggle_make-fast-the-kernel-profile-and-design.md)
attributes 1,018 wall s to a combined analog interval, including 761 s of Morgan fill. The
retained FSI-fix 400-query/1,213-spectrum log has 1,448.6 s from library to initial analog features.
This interval combines spectral search and candidate features. Neither log directly times the search.

Replay the two kernels from the same signed FSI-fix index and the retained 16-molecule/63-acquisition
converted competition cut with the same wheel version. A/B compare complete FP32 similarity bits
and then the frozen production donor picker, including molecule IDs, scores, positions, and tied order.
Warm both engines once per polarity. Alternate by acquisition. Keep the candidate table/molecular feature
stage out of the timing since it reads identical ordered hits.

CPU one thread, 2.25 GiB cap, 3m limit. Predict 18–75 wall s, 15–55 CPU-s, 0.5–1.4 GiB peak anon,
0 VRAM and 0% GPU busy. Minimum is one preparation of the 63 acquisitions, one exact A/B scan of their
touched posting lists and one comparison of the result vectors. Predict 1.5–2.5× on hybrid search
and identical outputs. Estimate host-sized search wall separately from the broad Kaggle interval.

## 2026-11-24 · first replay and guarded backport prediction

CPU job 25257 compared all 80,657,271 FP32 values and the exact donor arrays across 63 reads
(48 positive, 15 negative). The per-scan donor path took 10.159 CPU-s native and 2.145 CPU-s stamped
(4.74×). Full-vector timing was 9.756 versus 2.072 CPU-s. Scope 27.8 wall s, 26.4 CPU-s,
0.108 GiB anon and 1.539 GiB including page cache, zero VRAM and SM. The supplied FSI-fix index's
positive loss axis ends at 3,200.48 Da. The negative axis ends at 2,430,253 Da. At that scale
float32 storage can collapse losses from distinct ions, and the pinned native sorter and
membership-only stamp can treat repeated spectrum IDs differently. Use stamps on bounded
index axes and serving tolerances, and preserve the native path elsewhere.

Replay the production guard on the same bits and donor order, with positive using stamps and
negative using native. Predict 20–60 wall s, 15–45 CPU-s, below 0.5 GiB anon, zero VRAM and SM.
About 7.8 CPU-s of this sample's savings should survive the guard. The analytic minimum is the
same posted-peak arithmetic and one lookup per native candidate posting.
Focused assets, derive and overlay tests check binding and the high-mass fallback. Predict
15–70 wall s, 20–75 CPU-s, below 1.4 GiB anon, zero VRAM and no SM, on two workers.

## 2026-11-24 · guarded production read and staging prediction

25262's guarded overlay matched all 80,657,271 full-vector bits and every donor tuple on the same
63 scans. Positive donor search went from 10.61 to 2.99 CPU-s (3.55×); negative retained the stock
search. Combined donor search went from 11.00 to 3.39 CPU-s (3.24×). The scope used 33.5 wall s,
29.5 CPU-s, 0.117 GiB anon and 1.31 GiB including page cache, with zero GPU. It included the
separate full-vector parity reads and comparison. The older broad FSI-fix stage is not a search
timer. Scaling saved CPU-s by 1,213/63 scans and dividing by four fully parallel host-speed workers
gives about 37 s of search wall, around 0.7% of the 1.4-hour target. CPU ISA, bandwidth, mix,
worker utilization, mount and queue differ on Kaggle. This is a sizing calculation, not a T4 read.

Stage a local derivative of the compact FSI-fix overlay. The existing 7.0 GB manifest and its
entropy source binding remain the control. Expect 15–115 wall s, 10–65 CPU-s, under 0.5 GiB anon,
zero VRAM and SM, two threads and a 4 GiB cap. The minimum is verifying the old release and
sealing the new manifest, with reflinked assets and no rebuild of the index or code bundles.
Require the new receipt to preserve every index and model file and adopt the new reader digest.

25266 staged the derivative in 11.1 scope s, 8.14 CPU-s, 0.165 GiB anon and 3.04 GiB
including page cache, with zero GPU. The manifest differs only in the overlay header and
the analog reader. Native, assets and entropy payload digests match the control.
Independent review found a second-generation derive could otherwise rebind a stamped
class import by the same name. The guarded stamped source now stays byte-pinned across
chained derives. Re-run the focused binding, derive and synthesized rounded-loss tests
after this change. Predict under 20 wall s, 20 CPU-s, 0.75 GiB anon, and no VRAM or SM work.

25268 passed the three final focused tests in 4.65 s pytest wall and 0.67 GiB anon.
The original test job 25264 passed all 105 tests (159.5 scope s, 122.0 CPU-s, 2.01 GiB
anon, 1,391 MemoryHigh events). Its frozen test helper constructed a fresh subprocess
environment without the caller's CUDA mask, and MLQ observed a 500 MiB CUDA context.
The helper now masks physical CUDA by default; its mock device-routing tests still set
their own visible-device values. Repeat the three touched files through cpujob.
Predict 100–220 wall s, 110–150 CPU-s, 1.8–2.5 GiB anon, 0 GiB VRAM and 0% SM.
The minimum is the existing assets and fake frozen-overlay subprocess fixture imports.

## 2026-11-24 · final gate

The visible 1,213-scan file contains 987 positive and 226 negative scans. Applying the measured positive
saving per scan to 987 scans, with stock negative search and four fully utilized host-speed workers,
gives about 39 s. FSI-fix patch scope is one Stage 1 hybrid scan per acquisition, reused by guided
Stage 1 and Stage 2. The bit test compared the entire float32 bit pattern of each of 80,657,271
similarity values, plus every returned molecule, donor position and score.

25270 passed all 105 tests (127.43 s pytest wall, 128.2 scope s, 116.8 CPU-s, 2.00 GiB peak anon,
2.65 GiB including page cache, no MemoryHigh, no GPU allocation warning and 0% gpulog SM).
The independent review passed the high-mass fallback, source pin and chained derive gate.
The staged overlay and gate logs are under data/tmp/hwopt_20261124/kaggle-entropy-stamps/.
The staged release is kaggle/casmi-overlay-hwopt-compact-entropy below that directory.
