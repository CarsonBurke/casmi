---
date: 2026-11-24
line: iso-kaggle
arm: row-context-staging
status: completed
topics: kaggle-serving, shortcut-leakage, architecture
code: kaggle/build_assets.py, src/casmi/isoformer/checkpoints.py
result: "Kaggle staging rejects unstamped row-context heads and trained-backbone overlays, seals the supported format, and verifies the archived extractor. 85 CPU tests passed."
---

## 2026-11-24: row-context-staging (iso-kaggle)

Main's [checkpoint hardening](2026-11-24_iso-rag_production-inputs.md) requires a padding-safe row-context training stamp and a frozen-backbone model for the shared reader. Apply the same checks before publishing a Kaggle bundle, and require the archived runtime's extractor to advertise the stamp when the head uses row context. Keep exact digest retraction and the original backbone binding. The model owner's clean NP500 permutation report remains the separate performance gate.

## 2026-11-24 · CPU registration

Run the staging, checkpoint, and comparator test files via `cpujob` with two CPUs and 2.5 GiB. Forecast 6–18 wall s, 5–17 CPU-s, .55–1.2 GiB RSS, zero VRAM and 0% GPU busy, with a 4 CPU-s and .45 GiB floor. Refuse renamed withdrawn checkpoints, unstamped row-context heads and trained backbone overlays. Verify the exact compatible synthetic bundle witness and both parity routing columns.

CPU 25411 passed all 85 tests in 9.13 pytest s. The attempt used 11.11 wall s, 8.45 CPU-s, .59 GiB RSS, .59 GiB anon and zero MemoryHigh events, with 0 GiB VRAM and 0% GPU busy. The new positive format test used synthetic weights. The Stage 2 retrain and score gate remain independent.
