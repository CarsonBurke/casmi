---
date: 2026-11-25
line: iso-rag
arm: v3-archive-head-check
status: completed
result: "c8a6fa54 loads trained V2 and rejects the enabled V3 field; e6e58e66 loads the V3 fixture, and strict loading rejects missing donor tensors. 93 asset and serving tests pass."
topics: kaggle-serving, release, library-matching
---

## 2026-11-25: v3-archive-head-check

The [Stage 3 v3 ABI test](2026-11-25_iso-kaggle_stage3-v3-sidecar-abi.md)
exercises the same signed sidecar with a nonzero donor readout.
The earlier V2 shadow archive (c8a6fa54) imports the live
adapter but predates that configuration field. Before copying
staged source or weights to the release, use the archive's
normal CPU loader on the exact head being shipped. Strict
loading verifies its config and weights. An enabled donor
readout must construct the archive's `LibraryDonorReadout`.

Verify the accepted V2 EMA on its original archive, rejection
of a small V3 fixture on that same archive, acceptance on
e6e58e66 and rejection when its donor tensors are missing.
This is archive compatibility, not a trained V3 promotion or
GPU trial. Run the asset tests and serving projection fixture
under CPU admission. Forecast 16–50 CPU-s (12 CPU-s floor for
isolated imports, readout construction and staged checks),
.75–1.55 GiB anon and 3.5 GiB inclusive, two CPUs, zero VRAM
and 105 s per lease. The fixed archived head matrix touches one
test fixture and two existing source archives.

CPU 25908 accepted the trained V2 checkpoint on c8a6fa54,
rejected the enabled donor-readout fixture on that archive
at config construction and loaded the same fixture on
e6e58e66. It used 20 wall-s, 1.03 GB anon and 1.25 GB
inclusive. CPU 25907 passed all 93 asset and serving tests,
including rejection of missing donor tensors, in 21 wall-s
at 1.03 GB anon and 1.45 GB inclusive. The two isolated
checkpoint loads in the regression fixture take 9.2 CPU-s
and are marked slow. The check qualifies archive compatibility
on CPU. The trained V3 checkpoint has its own serving gate.
