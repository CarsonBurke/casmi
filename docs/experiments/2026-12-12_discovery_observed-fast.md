---
date: 2026-12-12
line: discovery
arm: observed-fast
status: running
result: unknown
topics: inverse, speed, kaggle-serving
code: scripts/discovery/observed_fast.py
---

## 2026-12-12 · Full enumeration with a narrow full-precision decision

Search for observed-bundle and observed-bank found [38813](2026-12-12_discovery_observed-bundle.md) and [38655](2026-12-12_discovery_observed-bank.md). The deployed physical inverse encodes 28,115,968 unique drawings into 53,840,157 scores before selecting 400 × 128 entries. The first affine multiplies 9,216 binary inputs by a 1,024-wide projection. The two residual maps account for the remaining 31% of the 766.52 TFLOP. The earlier device crossed 8,192 candidates in [~6.7 ms](2026-12-12_discovery_observed-issue.md) in lightly contended intervals and ~15.9 ms under contention. A blanket FP16 historical change is unwarranted given the [FP16 ordering changes on the earlier reader](2026-11-20_legacy_shared-q-inference-precision-on-the-registered-d7-paths.md). Test the current network itself. No training, target access, hidden searches, official submissions or changes to the signed arithmetic.

Profile all 8192×32 positions from each of the three registered raw projection windows. Compare the deployed FP32 code to FP16 operands with FP32 accumulation, optionally a compensated high/low operand split. Retain FP32 normalization and a bit-exact binary input. Independently score the explicit bit channel by a per-query byte lookup. Preserve every requested position, every observation and formula probability and immutable fingerprint assets. Then re-evaluate the strongest evidence offers using FP32 before the final stable top 128. A guard must include overflow handling for a close boundary and key refills. Compare all issued positions against the signed FP32 tape after the fresh operator closes. Report near-boundary reversals, physical identities, all nine relevant output columns and final CSV order separately. Conditional normalization uses all prices, outside any prefix-only fast route.

Predictions before profile. Median FP16 projection 1.8 ms or ~3.7× speedup on identical 8,192-row tiles interleaved with FP32. Error <.01 in native price and <.0001 for compensated split. A conservative practical guard of .04 for the FP16 route could force fallback on near-flat or tied queries. Count every error rather than claiming a bound from an average. No general mathematical certificate from measured errors alone. Expect at most 30 of 51,200 changed prefix members before the FP32 pass, top-1 agreement above 395 of 400, and exact membership after. Expect no kernel-only claim to predict mounted timing. At 6.45 GB useful bytes plus 3.70 GB additional sequential gaps, I/O likely dominates a real T4 deployment after acceleration.

Fixtures via cpujob, one CPU 2G, .0015 CPU-h and .65 GiB anonymous vs imports ~.0004 CPU-h and .25 GiB. GPU profile via mlq gpuscope priority 2, four CPUs, 5 GiB host, 7 GiB VRAM, 39s limit. Predict 13–23 GPU-s including imports, data and warmups, .008 CPU-h, 2 GiB anon and 3 GiB process RSS, 4 GiB device vs .4 GB checkpoint, half GB query tables and .3 GB packed expansion live. One profile pass per variant over 786,432 drawings requires 21.44 TFLOP, ~.21s of FP32 peak, or .06s native tensor-core peak excluding intermediates, and 6–9s CPU and CUDA loading. Estimate full graph verification 16–36 GPU-s for sweep plus 15–27s deployment and proof overhead, .03 CPU-h with authenticated reader. Adjust to measurements. CPU-only numerical analysis estimated .002 CPU-h, 1.2 GiB RSS vs .3 GiB and .0004 CPU-h imports. No test-specific persistent arrays.
