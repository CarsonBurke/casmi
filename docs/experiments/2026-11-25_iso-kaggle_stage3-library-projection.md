---
date: 2026-11-25
line: iso-kaggle
arm: stage3-library-projection
status: completed
topics: kaggle-serving, library-matching, eval-protocol
code: src/casmi/isoformer/serve.py, tests/test_isoformer_serve.py
result: "26 CPU tests passed. Shared serving keeps exact scores and ABSENT on packed separate-alignment evidence and checks signed candidate order, acquisitions, and both qid namespaces. Trained-model FP16 pending."
---

## 2026-11-25: stage3-library-projection (iso-kaggle)

The [native held reader](2026-11-24_iso-rag_held-native.md) uses signed per-peak `LibraryEvidence`. The in-flight clean Stage 3 v2 recipe also uses separate measured alignments. Extend the packed FP16 reader to bind the same library manifest, exact candidate/formula roster, physical scan assignments and graph/spectrum stores. Reuse `LibrarySidecar.open`, `project_library` and its padded maps. Keep candidate order and copy/dtype semantics. Test with nonzero separate-alignment evidence and an ABSENT output, and reject candidate and scan mismatches before projection. This is the signed offline qualification path. Live hidden-query sidecar building and the v2 checkpoint remain outside this test.

Run the touched serving, library data and library model fixtures through `cpujob`. Forecast 7–27 wall s, 6–24 CPU-s, .6–1.35 GiB peak RSS, zero VRAM and 0% busy. Lower bounds from the held fixtures are 5 CPU-s and .45 GiB for model imports and packed tests. Use two CPUs, 3 GiB and 55 s. Stage 3 checkpoint parity requires its trained artifact and registered GPU comparison.

CPU 25714 passed 25 tests in 8.09 wall s, 6.63 CPU-s and .58 GiB peak RSS. Zero GPU, VRAM and MemoryHigh. Review tightened two native contracts before shipping. Library evidence requires scalar candidate evidence to be disabled, and the signed candidate order must be preserved. Add explicit `bag_id` routing for held native rows where multiple bags share an original `qid`. Repeat with the original CPU resource forecast and reservation.

CPU 25717 passed 26 tests. It took 7.07 wall s, 6.30 CPU-s and .59 GiB peak RSS with zero MemoryHigh, GPU or VRAM. The Stage 3 packed fixture runs separate-alignments library inputs with nonzero learned contribution, compares all score and ABSENT values exactly, and detects omission of the library features. The binding fixture rejects missing or misordered candidates and incorrect acquisitions, and accepts two native `bag_id` rows that share original owner `qid`. Production weight activation remains subject to the trained-model audit and a live signed evidence producer.
