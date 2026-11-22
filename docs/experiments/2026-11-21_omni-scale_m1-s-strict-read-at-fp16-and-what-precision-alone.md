---
date: 2026-11-21
line: omni-scale
arm: m1-s-strict-read-at-fp16-and-what-precision-alone
status: legacy
result: unknown
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27534 at b2b89c7b
---
### 2026-11-21 · omni-scale: m1's strict read at fp16 (job 22706), and what precision alone moves
- **Read:** omni-m1 re-read at fp16 over w1, w1-rest and w1-fix in one process (setup 11 s, graphs and compile 130 s,
  read 57 s), against omni-kin2-fp16. Integration parquet: data/e2s/omni/integration/omni-m1-fp16.parquet (1.37M
  rows, 0.04% unscored; omni-kin2 merged the same way reproduces omni-full's omni_total exactly).
- **W1 top1, m1 minus omni-kin2, best-of-spellings (canonical bound):**
  - np/C2 −.027 [−.089, +.035] (.000)
  - np/C3 **−.095 [−.158, −.032]** (−.074 [−.137, −.011])
  - pub/C2 **+.029 [+.007, +.051]** (+.025)
  - pub/C3 +.002; e180/C2 −.014; e180/C3 −.018; all +.005 [−.008, +.018]
- **RR@25:** np/C3 −.079 [−.126, −.033]; pub/C2 +.017 [+.001, +.033]. NP-db member +.019 [+.006, +.032],
  non-member −.013 [−.025, −.001].
- **Precision:** at bf16 np/C3 read −.063. From bf16 to fp16, omni-kin2 gains 2 of the 95 np/C3 queries and m1
  loses 1: np/C3 sits on near-ties, and precision alone is worth about ±.02 there. The m1 np/C3 loss stands and
  reads larger at fp16; every other stratum moves by .01 or less.

