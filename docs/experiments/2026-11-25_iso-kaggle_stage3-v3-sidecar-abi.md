---
date: 2026-11-25
line: iso-kaggle
arm: stage3-v3-sidecar-abi
status: completed
topics: kaggle-serving, library-matching, eval-protocol
code: tests/test_isoformer_serve.py, src/casmi/isoformer/library.py
result: "Stage 3 v3 uses the existing signed LibraryEvidence ABI. Nonzero analog and exact donor branches preserve native/shared CPU scores and ABSENT exactly, with 38 tests passing."
---

## 2026-11-25: stage3-v3-sidecar-abi (iso-kaggle)

The [Stage 3 v3 recipe](2026-11-25_gemini_isoformer-stage3-libv2.md) reads the existing v1 sidecar and enables `library_donor_readout`. The readout consumes the same physical donor, peak and candidate-pair arrays as v2 along with masks and peak weights from the scorer. It derives analog and exact-reference features internally. The v2 staged archive `c8a6fa54` predates `IsoFormerConfig.library_donor_readout`. A v3 release must select a runtime that contains `6c2c7acb` or later and has the readout configuration. This does not require a sidecar format change.

Extend the existing native/shared serving fixture with nonzero v3 output projections for an analog and an exact reference. Isolate the v3 contribution by leaving the v2 peak projection at zero. Require exact shared/native scores and ABSENT logits, including the padded query, and require valid candidates' v3 features to affect scores. Run the serving, library and library data fixtures under `cpujob`. Predict 7–23 wall s, 6–22 CPU-s, .6–1.45 GiB host RSS, zero VRAM and 0% GPU busy. Lower bounds from the v2 serving fixture are 5 CPU-s and .45 GiB for model imports and packed reads. Declare two CPUs, 3 GiB and 45 s. Actual v3 checkpoint, signed live donor producer and physical T4 remain outside this CPU test.

CPU 25865 passed all 38 cases in 8.09 wall s with 7.13 CPU-s and .58 GiB peak RSS. Zero VRAM, GPU busy and MemoryHigh. The fixture verifies nonzero exact and analog contributions, zeros on padded candidates, and exact native/shared scores and ABSENT logits. The live producer owner has the ABI and archived-runtime requirement. Training 25844 uses the same fit sidecar with `--library-separate-alignments --library-donor-readout --no-cand-ev`. The trained checkpoint still requires its own gate and FP16 read.

### 2026-11-25 · Archive preflight

Staging binds the donor-readout flag from the checkpoint and verifies the archived config and readout class in the isolated import subprocess. Archive `e6e58e66` includes both and retains the signed v1 sidecar reader. The frozen packaging fixture exercises an older archive that imports successfully but lacks the flag, and a compatible archive that publishes the immutable checkpoint and backbone binding. The preflight also rejects a donor-readout checkpoint with its required library branch disabled.

CPU 25906 passed all 92 package and shared-serving tests, with .63 GiB peak RSS and zero VRAM.
