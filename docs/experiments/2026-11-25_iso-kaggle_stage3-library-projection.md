---
date: 2026-11-25
line: iso-kaggle
arm: stage3-library-projection
status: completed
topics: kaggle-serving, library-matching, eval-protocol
code: src/casmi/isoformer/serve.py, tests/test_isoformer_serve.py
result: "Shared serving keeps exact CPU scores and ABSENT with signed separate-alignment evidence. The sealed separate-backbone path passed 22 focused tests and preserves incumbent Omni. Trained-model FP16 pending."
---

## 2026-11-25: stage3-library-projection (iso-kaggle)

The [native held reader](2026-11-24_iso-rag_held-native.md) uses signed per-peak `LibraryEvidence`. The in-flight clean Stage 3 v2 recipe also uses separate measured alignments. Extend the packed FP16 reader to bind the same library manifest, exact candidate/formula roster, physical scan assignments and graph/spectrum stores. Reuse `LibrarySidecar.open`, `project_library` and its padded maps. Keep candidate order and copy/dtype semantics. Test with nonzero separate-alignment evidence and an ABSENT output, and reject candidate and scan mismatches before projection. This is the signed offline qualification path. Live hidden-query sidecar building and the v2 checkpoint remain outside this test.

Run the touched serving, library data and library model fixtures through `cpujob`. Forecast 7–27 wall s, 6–24 CPU-s, .6–1.35 GiB peak RSS, zero VRAM and 0% busy. Lower bounds from the held fixtures are 5 CPU-s and .45 GiB for model imports and packed tests. Use two CPUs, 3 GiB and 55 s. Stage 3 checkpoint parity requires its trained artifact and registered GPU comparison.

CPU 25714 passed 25 tests in 8.09 wall s, 6.63 CPU-s and .58 GiB peak RSS. Zero GPU, VRAM and MemoryHigh. Review tightened two native contracts before shipping. Library evidence requires scalar candidate evidence to be disabled, and the signed candidate order must be preserved. Add explicit `bag_id` routing for held native rows where multiple bags share an original `qid`. Repeat with the original CPU resource forecast and reservation.

CPU 25717 passed 26 tests. It took 7.07 wall s, 6.30 CPU-s and .59 GiB peak RSS with zero MemoryHigh, GPU or VRAM. The Stage 3 packed fixture runs separate-alignments library inputs with nonzero learned contribution, compares all score and ABSENT values exactly, and detects omission of the library features. The binding fixture rejects missing or misordered candidates and incorrect acquisitions, and accepts two native `bag_id` rows that share original owner `qid`. Production weight activation remains subject to the trained-model audit and a live signed evidence producer.

## 2026-11-25 · Carry the exact separate v2 backbone

The clean Stage 3 v2 recipe (25685) reads `runs/omni/omni-np/v2-clean/ema_9627.pt`, while incumbent S2o reads Kin2. They share all 22 adduct vocabulary entries in the same order and both use kinetic emission. Config values differ in `floor` and `neutral_domain`. Allow an explicit, independently SHA-bound copy of the head's frozen backbone in the release manifest. Keep this option distinct from the incumbent override. Match the bound geometry vocabulary and keep the existing old manifest path working. A library-enabled checkpoint may be staged for offline qualification and requires signed live inputs before Kaggle reranking. No real weights are activated by these tests.

CPU tests cover the build asset binding, runtime weight selection, legacy manifests, mismatch errors and the frozen overlay handoff. Forecast 50–115 wall s, 47–120 CPU-s, 1.15–2.1 GiB peak RSS, zero GPU busy and VRAM. The packed and process fixtures need at least 40 CPU-s and .8 GiB RSS. Use two CPUs, 3.5 GiB and 160 s through `cpujob`.

CPU 25723 reached 100 of 119 broad cases without a reported test failure, then hit its 160 s attempt budget. It used 141.09 CPU-s and 2.08 GiB peak RSS with zero MemoryHigh, VRAM and GPU busy. Limit the retry to the IsoFormer cases in the three files. Forecast 42–94 wall s, 39–95 CPU-s, 1.05–1.9 GiB RSS, zero VRAM and 0% GPU busy. The seven frozen-overlay subprocess cases and packed reader fixtures need at least 35 CPU-s and .7 GiB. Keep two CPUs and the 3.5 GiB cap with 125 s.

CPU 25725 passed all 22 targeted cases (98 deselected), including the legacy format and the separate frozen weight file with the correct SHA, an incompatible adduct vocabulary rejection, and the runtime gate for absent library evidence. It used 51.47 wall s, 49.59 CPU-s and 1.37 GiB peak RSS, with zero MemoryHigh, VRAM and GPU busy. The Stage 3 fit stays external to this package check.
