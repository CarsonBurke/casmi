---
date: 2026-12-12
line: kaggle
arm: v13-triad-stub
status: planned
result: unknown
---

## 2026-12-12: v13-triad-stub (kaggle)


### 2026-12-12 · Fast commit preflight

Records search stub Kaggle found [original v13](2026-12-12_discovery_v13-portable.md) 9.45s preflight and [dual-forward](2026-12-11_kaggle_v13-no-fwd5.md) successful submission. Use the exact [Triad v1](2026-12-12_kaggle_v13-triad.md) competition path. Preserve source and all manifests. Run original v13 preflight plus Triad checkpoint digest, plugin source decoding and syntax checks for visible commit. No claim of scoring from placeholder rows. W1 measured +.00038 relative to .529 parent, point prediction .529 after rounding, plausible change either way. Local setup and metadata .001 CPU-h .14 GiB RSS vs CLI .08, hosted visible preflight 10–60 T4 pair seconds, scoring resources as v1. Avoid submitting both versions. Preserve the in-flight v1 rehearsal if feasible. Cancel obsolete Duplex only, which has a known edge exception.

### 2026-12-12 · Hosted release

Two GPU session limit. Cancelled obsolete Duplex v1 session 381790556 via the Kaggle API, cancellation acknowledged. Pushed private [Triad stub v1](https://www.kaggle.com/code/marvintmb/casmi-v13-triad-stub) at 19:26 UTC. Pulled SHA256 a8bc9e0debb76102fa035309518a6640f4beb568c5f11b25266358dfb8b12ed5 matches local. Full v1 remains live.
