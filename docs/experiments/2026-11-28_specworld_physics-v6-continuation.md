---
date: 2026-11-28
line: specworld
arm: physics-v6-continuation
status: completed
result: "Three new passes (4,805,094 draws) in 647.78 s qualify the unchanged pass-11 EMA. W1 disjoint MRR@25 .07565 vs Forward-v4.0 .31537, NP500 table .30666 vs .59727, NP500 K128 .29439 vs .59651, H1 .05726 vs .21624. SwapGuard perm .10193 misses, rho .08404 passes."
---

## 2026-11-28: physics-v6-continuation (specworld)

Continue the [original lattice fit](2026-11-28_specworld_physics-v6-lattice.md) from the signed pass-11 EMA (probe NLL 2.38133). The parent completed twelve full passes and ended with one stale probe. Use fresh AdamW and EMA state, 64 warm-up updates, and the same objective, V4 embargo, copy closure, tapes and probe. Advance the data-order and CE-dropout epochs beyond all twelve parent passes. Preserve the parent EMA as the initial incumbent and reset stale evidence at restart. Require at least three complete continuation passes and two consecutive probes without a .003 NLL improvement before replay. Expect the independent probe to settle near the parent best or improve it. Evaluate only a plateau-qualified checkpoint on the same five signed held lanes, including frozen E2E fusion and SwapGuard. H2 remains sealed.

The parent gives a 279 s warm event floor per 812-tile pass and measured 223–436 s elapsed per pass. Declare a 16-pass resource guard, 10 GiB VRAM, 6G scope host, 7G queue host, four CPUs and a 110-minute execution cap, against the measured 7.25 GiB Torch reserve and 4.21 GiB host anon. The held replay keeps the existing 11 GiB device and 6G scope host declarations with a 1,100 s cap. The CPU read reuses the signed comparator and needs the existing 3G, two-slot allowance.

### 2026-11-28 admission

Job 28758 stopped before allocating training state. The live feature builder module had changed since the original projection, and the trainer unnecessarily reopened the old feature sidecar under the current builder's source check. Preprojected training now binds the same physical epoch, admission, feature manifest digest and projection identity that the parent used. It never rebuilds peak features. CPU job 28766 verified the real fit and probe tape digests against the parent. Fit 28767 uses those exact inputs and replay 28768 depends on its successful endpoint release.

### 2026-11-28 plateau and held verdict

Fit 28767 completed 2,436 fresh optimizer and EMA updates and 4,805,094 draws in 647.78 s. The three complete passes took 377.25, 163.33 and 104.67 s. Warm wall and CUDA event span averaged 166.20 and 166.09 ms per update. Sampled SM utilization averaged 61.71% warm and 54.03% over the process. Torch reserve peaked at 7.25 GiB. Probe NLLs were 2.38445, 2.43625 and 2.38017 against the parent incumbent of 2.38133. The minimum improved by .00116, below the registered .003 threshold. All three passes were stale under the rule. The released checkpoint contains 154 tensors bitwise equal to the original pass-11 EMA.

Only then did replay 28768 score all 464,268 signed drawings and 1,750,180 candidate–acquisition pairs, with zero matching overflow. Replay took about 132 s including compilation. CPU report attempt 28796 encountered the same feature-builder source check as the original fit attempt. The reporter now reads only the sealed panel metadata and existing score tapes, and 28799 completed the comparison. H2 stayed sealed.

| Lane | Lattice MRR@25 | Forward-v4.0 | Paired difference and formula-bootstrap 95% CI |
| --- | ---: | ---: | --- |
| W1 disjoint | .07565 | .31537 | −.23972 [−.25788, −.22168] |
| NP500 table | .30666 | .59727 | −.29061 [−.32857, −.25118] |
| NP500 K128 | .29439 | .59651 | −.30212 [−.34017, −.26419] |
| H1 K128 | .05726 | .21624 | −.15897 [−.21128, −.10760] |
| NP500 table perm | .10193 | .09589 | +.00603 [−.00991, +.02273] |

SwapGuard perm missed the .090 threshold. Median right/wrong rank correlation was .08404 against the .15 threshold. The combined gate failed.

The frozen blend uses within-bag z(E2E v10.2) + .5 z(lattice). Changes below are MRR@25 relative to E2E.

| Right-spectrum lane | All | E2E hits | E2E misses |
| --- | ---: | ---: | ---: |
| W1 disjoint | −.00803 [−.01294, −.00329] | −.03083 | +.00247 |
| NP500 table | −.00387 [−.01549, +.00732] | −.02318 | +.01638 |
| NP500 K128 | −.01138 [−.02354, +.00025] | −.02537 | +.00479 |
| H1 K128 | −.02663 [−.05374, +.00134] | −.16270 | −.00514 |

The extra geometric coverage did not translate to competitive discrimination under this architecture and objective. The read does not isolate the contributions of the conditional count head, scan gate, or absence of explicit fragment evidence.

[Fit receipt](../../data/tmp/specworld_physics_v6_20261128/continuation/result.json) · [Signed replay](../../data/tmp/specworld_physics_v6_20261128/continuation-scores/scores.json) · [Held report](../../data/tmp/specworld_physics_v6_20261128/continuation-eval/report.json)
