---
date: 2026-11-24
line: iso-kaggle
arm: union-pack-projection
status: completed
topics: kaggle-serving, speed, compute-infra
code: src/casmi/omni/serve.py, src/casmi/isoformer/kaggle_serve.py
result: "Visible-16 union packing reduced graph payload 178.36 to 46.51 MB (−73.9%), with 100,049,600 collated bytes and 8,064 instance costs exact across 2,048 candidates. Seven focused tests passed."
---

## 2026-11-24: union-pack-projection (iso-kaggle)

The [guarded overlay](2026-11-24_iso-kaggle_union128-overlay.md) retains the incumbent's full 500-row-per-query pack even though IsoFormer reads at most 128 candidates. The archived visible pack holds 8,000 graph records and 31,477 counted `(row, spectrum)` pairs. Retain a generation-bound row map and the existing spectrum arrays and counts. Once the five readers nominate a slate, pack only its distinct graph rows and remap the existing counts in sorted order. Keep the original hit geometry and peak arrays.

## 2026-11-24 · CPU registrations

The focused unit suite covers the native Omni export, shared graph and edge bytes across reordered queries, cache-witness rejection, and a stale pack left behind by an interrupted overlay run. Use two CPUs, 3 GiB cap and zero VRAM through `cpujob`. Expect 38–70 s wall, 38–65 CPU-s, 1.3–2.0 GiB RSS, and 0% GPU busy. The lower bound is 31 CPU-s, .65 GiB host and zero GPU-s for the subprocess imports and small graph witnesses.

For the visible-16 cost and parity read, compare the existing 171 MiB full graph pack with the projected graphs and verify all 2,048 nominees against the same full pack. Match both `CostTables.inst` and complete collated batch buffers. Read existing cache rows and refuse missing source data. Expect the projected graph payload to occupy about 40–68 MiB, against 171 MiB for the given full pack. Include full and projected CPU pack timings where the incumbent cache can replay them. Budget 12–50 wall s, 15–65 CPU-s, 1.1–2.0 GiB RSS, zero VRAM and 0% busy. The lower bounds are 8 CPU-s, .6 GiB host and a read of each nominated graph plus one complete write of its packed arrays. Use two CPUs and 3 GiB cap through `cpujob`. The endpoint uses the archived acquisitions and requires no IsoFormer checkpoint or GPU lease.

CPU 25373 passed all seven focused tests (42.45 wall s, 40.54 CPU-s, 1.37 GiB RSS, zero MemoryHigh). The visible benchmark was registered as 25382, then superseded before start so the row lookup uses the archived package's own molecule cache. The workload and forecast are otherwise unchanged. The benchmark opens that cache for indexed reads only and writes the temporary union under the experiment directory.

## 2026-11-24 · Source-cache correction

25382 had already started by the time the cancellation was sent. It refused 207 missing nominees in the shared host cache before packing, in 5.05 wall s and 4.88 CPU-s with .53 GiB RSS and zero MemoryHigh. Retry against the archived run's existing cache with the registered resource forecast and no added graph featurization.

## 2026-11-24 · Visible-16 result

CPU 25388 found all 2,048 nominated graph references in the archived run's committed cache. The graph payload fell from 178,359,826 to 46,505,130 bytes. The retained row map occupied 64,128 bytes. The projected edge table fell from 378,728 to 97,772 bytes. Every byte of the 16 collated batches matched the original pack (100,049,600 bytes), as did all 8,064 instance cost rows, batch shapes and acquisition order. The original count hit width carried over. No additional chemistry or kinetic edge counting ran.

Retention took .007 wall s and union materialization .589 wall s. The attempt used 6.07 wall s, 6.01 CPU-s, .59 GiB RSS and zero MemoryHigh. It used 0 GiB VRAM and 0% GPU busy. An archived full-pack recipe had taken 4.25 s inclusive of its table and spectrum setup. Those timers cover different operations. The exact payload and buffer comparison is the matched result. [Receipt](../../data/tmp/iso_kaggle_20261124/union-pack-profile.json) · [Reproduction driver](../../data/tmp/iso_kaggle_20261124/profile-union-pack.py)
