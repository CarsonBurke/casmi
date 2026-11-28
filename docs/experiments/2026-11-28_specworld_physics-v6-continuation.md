---
date: 2026-11-28
line: specworld
arm: physics-v6-continuation
status: running
result: unknown
---

## 2026-11-28: physics-v6-continuation (specworld)

Continue the [original lattice fit](2026-11-28_specworld_physics-v6-lattice.md) from the signed pass-11 EMA (probe NLL 2.38133). The parent completed twelve full passes and ended with one stale probe. Use fresh AdamW and EMA state, 64 warm-up updates, and the same objective, V4 embargo, copy closure, tapes and probe. Advance the data-order and CE-dropout epochs beyond all twelve parent passes. Preserve the parent EMA as the initial incumbent and reset stale evidence at restart. Require at least three complete continuation passes and two consecutive probes without a .003 NLL improvement before replay. Expect the independent probe to settle near the parent best or improve it. Evaluate only a plateau-qualified checkpoint on the same five signed held lanes, including frozen E2E fusion and SwapGuard. H2 remains sealed.

The parent gives a 279 s warm event floor per 812-tile pass and measured 223–436 s elapsed per pass. Declare a 16-pass resource guard, 10 GiB VRAM, 6G scope host, 7G queue host, four CPUs and a 110-minute execution cap, against the measured 7.25 GiB Torch reserve and 4.21 GiB host anon. The held replay keeps the existing 11 GiB device and 6G scope host declarations with a 1,100 s cap. The CPU read reuses the signed comparator and needs the existing 3G, two-slot allowance.

### 2026-11-28 admission

Job 28758 stopped before allocating training state. The live feature builder module had changed since the original projection, and the trainer unnecessarily reopened the old feature sidecar under the current builder's source check. Preprojected training now binds the same physical epoch, admission, feature manifest digest and projection identity that the parent used. It never rebuilds peak features. CPU job 28766 verified the real fit and probe tape digests against the parent. Fit 28767 uses those exact inputs and replay 28768 depends on its successful endpoint release.
