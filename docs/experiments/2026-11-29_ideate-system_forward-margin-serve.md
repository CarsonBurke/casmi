---
date: 2026-11-29
line: ideate-system
arm: forward-margin-serve
status: running
result: unknown
topics: forward-model, kaggle-serving, speed, eval-protocol
---

## 2026-11-29 · Predictions before a selective-serving replay

The fixed five ensemble raises Forward-only MRR by +.02485 on the locked W1 same-formula lists and +.02711 across NP500 K128. The leading alternatives are already close under stock Forward on some lists. If the ensemble's advantage mostly comes from revising such decisions, use the stock gap to decide which entire query shelves to evaluate with four additional models. This preserves one likelihood definition within each shelf. Stock margin may instead be small in hard examples where all five checkpoints share the same errors.

Check [the W1 recipe](2026-11-28_ideate-system_forward-checkpoint-ensemble.md) and [external transfer](2026-11-28_ideate-system_forward-ensemble-transfer.md). Prior family-held selection varied checkpoint membership. It did not test pre-ensemble query selection by the stock margin. Use the two best distinct metric-key stock scores, subtract and divide by acquisition count. Order queries by increasing gap, tie-break by bag ID, and take the largest prefix fitting 50% of physical candidate-acquisition terms. Use stock ordering for all other queries. Select no threshold from labels. Report fixed all-five, lower-gap treatment, and higher-gap reverse control at the same cost. Bootstrap paired differences by family. W1 has a truth-formula-conditioned shelf and is a mechanistic diagnostic. External K128 uses complete signed lists. No H2 or inference.

Predict the half-work low-margin arm retains at least two thirds of the complete ensemble's observed W1 uplift (P=.55) and at least .60 of the complete uplift on NP500 K128 (P=.60). Predict nonnegative H1 point change (P=.50). Kill this particular selector for a shelf-only prototype if either retention criterion misses, NP500 paired lower bound is nonpositive, or H1 has a negative point change. Half the extra terms takes the model cost from five passes to an equivalent of three for that workload. This tests compute reduction on archived shelves, with no implied +.01 board gain or serving authorization. Compute floor is one projection over roughly 208k signed candidate rows and three grouped rank reductions per panel. Expect 3–20 CPU-s and .3–1.0 GiB anon. Use one CPU and a 1.5 GiB cap.
