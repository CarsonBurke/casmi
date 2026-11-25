---
date: 2026-11-25
line: iso-kaggle
arm: stage3-v3-wide-archive-preflight
status: completed
result: "Frozen Kaggle archive 774c05ee opened the signed wide sidecar for all 19,703 ordered H1 candidates and 154 bags, with 2,288 guarded tail donors across 130 bags and four peak-aligned slots. Trained v3 device qualification awaits its checkpoint gate."
topics: kaggle-serving, compute-infra, library-matching, release
scratch: data/tmp/iso_kaggle_20261125/stage3-v3-wide-archive-preflight
---

## 2026-11-25: stage3-v3-wide-archive-preflight (iso-kaggle)

The [wide donor pack](2026-11-25_iso-rag_wide-donor-sidecar.md) preserves the four measured peak slots and signs up to 25 guarded donor rows. Test the complete signed live H1 tape against the candidate frozen Kaggle archive `774c05ee`. The reference tape has 154 bags, 19,703 nominations and manifest SHA-256 `61ea83549c9b8b3f7a90808df24aeff11d9bdb7cc4ab0b1c1051527e64305214`.

Import only the archive's `src`. Open the wide sidecar as a readout-enabled head would and validate complete ordered candidate keys, formula, graph row and scan binding. Require 25 donor slots, four peak slots, an explicit presence mask, zero exact identity in the donor tail, 2,288 measured tail rows across 130 H1 queries and a construction-capable `LibraryDonorReadout`. Use the actual archived source. Add no staged weights. This CPU check qualifies the tape and source combination; the trained checkpoint must clear its own corrected permutation gate before packaging. The existing [v2 R4 qualification](2026-11-25_iso-rag_live-shifted-donor-serving.md) remains the control.

Extract one committed source archive on disk and run the signed array and roster checks under one CPU. The lower bound is one source extraction, Python imports, one read of the signed sidecar inputs and one exact row join, about 4 CPU-s and .5 GiB RSS. Forecast 7–22 wall s, 6–20 CPU-s, .55–1.25 GiB RSS, 0 VRAM and 0% GPU busy. Use one CPU, 2.5 GiB host memory and a 55 s limit.

CPU 25999 passed in 6 wall s with .59 GiB peak RSS. It imported the isolated `774c05ee41ee1d52e1597927a87c0dcae9f4b1d9` source archive, constructed its enabled donor readout and verified every signed formula, row and scan join. The slate SHA-256 is `2586e3452e2c98f5a8ba9553e8c4bc71884e8bac9cfb30a13372d295d3c8f961`. All 19,703 candidate/graph keys, 154 query IDs, both donor dimensions and the 2,288 tail slots matched. The signature and roster checks used .059 CPU-s inside the instrumented block, excluding imports and archive extraction. [Preflight receipt](../../data/tmp/iso_kaggle_20261125/stage3-v3-wide-archive-preflight/preflight.json) · [Archive driver](../../data/tmp/iso_kaggle_20261125/stage3-v3-wide-archive-preflight/read_wide_h1_archive.py)
