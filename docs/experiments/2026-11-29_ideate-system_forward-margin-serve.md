---
date: 2026-11-29
line: ideate-system
arm: forward-margin-serve
status: completed
result: 'Half-work low stock margin retains 87% of fixed-five Forward gain on locked W1 (+.02166 [.01047,.03331]) and 74% on whole NP500 K128 (+.02000 [.00660,.03350]). Whole H1 +.01301 [−.00576,.03334]. All three forecasts hold. No induced Stage-2 or board gain measured.'
topics: forward-model, kaggle-serving, speed, eval-protocol
---

## 2026-11-29 · Predictions before a selective-serving replay

The fixed five ensemble raises Forward-only MRR by +.02485 on the locked W1 same-formula lists and +.02711 across NP500 K128. The leading alternatives are already close under stock Forward on some lists. If the ensemble's advantage mostly comes from revising such decisions, use the stock gap to decide which entire query shelves to evaluate with four additional models. This preserves one likelihood definition within each shelf. Stock margin may instead be small in hard examples where all five checkpoints share the same errors.

Check [the W1 recipe](2026-11-28_ideate-system_forward-checkpoint-ensemble.md) and [external transfer](2026-11-28_ideate-system_forward-ensemble-transfer.md). Prior family-held selection varied checkpoint membership. It did not test pre-ensemble query selection by the stock margin. Use the two best distinct metric-key stock scores, subtract and divide by acquisition count. Order queries by increasing gap, tie-break by bag ID, and take the largest prefix fitting 50% of physical candidate-acquisition terms. Use stock ordering for all other queries. Select no threshold from labels. Report fixed all-five, lower-gap treatment, and higher-gap reverse control at the same cost. Bootstrap paired differences by family. W1 has a truth-formula-conditioned shelf and is a mechanistic diagnostic. External K128 uses complete signed lists. No H2 or inference.

Predict the half-work low-margin arm retains at least two thirds of the complete ensemble's observed W1 uplift (P=.55) and at least .60 of the complete uplift on NP500 K128 (P=.60). Predict nonnegative H1 point change (P=.50). Kill this particular selector for a shelf-only prototype if either retention criterion misses, NP500 paired lower bound is nonpositive, or H1 has a negative point change. Half the extra terms takes the model cost from five passes to an equivalent of three for that workload. This tests compute reduction on archived shelves, with no implied +.01 board gain or serving authorization. Compute floor is one projection over roughly 208k signed candidate rows and three grouped rank reductions per panel. Expect 3–20 CPU-s and .3–1.0 GiB anon. Use one CPU and a 1.5 GiB cap.

## 2026-11-29 · Matched replay

| Panel | Lower-margin arm Δ [paired 95%] | Cost / selected owners | Fraction of all-five gain | Higher-margin control Δ [paired 95%] |
| --- | ---: | ---: | ---: | ---: |
| W1 locked same formula | +.02166 [.01047,.03331] | 49.87% / 569 of 1,181 | 87.1% | +.00319 [−.00335,.01008] |
| H1 whole K128 | +.01301 [−.00576,.03334] | 49.86% / 81 of 154 | Indeterminate, all-five is +.00060 | −.01241 [−.04095,.01404] |
| NP500 whole K128 | +.02000 [.00660,.03350] | 49.40% / 184 of 500 | 73.8% | +.00712 [−.00097,.01506] |

The lower-margin arm gains and loses 67/33 firsts on W1, 2/1 on H1 and 27/10 on NP500. It passes the three forecasts and every stated kill rule. Forward model work is 2.98–3.00 pass equivalents, cutting 40% of all-five Forward terms and roughly half the added terms. Wall time and v8 residual response can differ. Job 30273 reduces 195,374 signed candidate rows in .38 scoped CPU-s at .223 GiB host anon. Job 30271 failed at import from a scratch path before reading any panel. Running the same script with the worktree on `PYTHONPATH` corrected it. [Pinned replay](../../data/tmp/ideate_system_20261128/forward_margin_serve.py) · [Per-panel result](../../data/tmp/ideate_system_20261128/forward-margin-serve.json)

The W1 result is conditional on the supplied truth formula. H1 and NP500 are the complete signed K128 diagnostic shelves. A low gap between raw Forward scores is an inexpensive uncertainty cue and can differ from uncertainty under the Stage-2 prior and other readers. Batchwise budgeting is label-blind but may depend on its composition. There is no selective SwapGuard or paired issued-order read yet. A gross scenario for a +.02 conditional gain on the entire C3 board mass is .39 × .02 = +.0078. Applying +.02 to the .20–.27 absent mass gives +.0040–.0054. Those are overlapping scenarios, with no adjustment for useful incumbent signals or transport. The scope is an inference budget improvement.

The next cheap check is through the authorized v8 replay after the new lane tapes land. Predeclare this same workload cutoff, keep the existing comparator, and compare stock-only, full ensemble and selective ensemble using the same held-family composition protocol. Read K64 wrong-view and class-specific first-place losses. The primary kill is below 60% retained pooled delta at half added Forward terms, or any existing guard failure. Forming the mask and measuring the paired ordering needs one stable sort and three existing score reductions, under one CPU-minute beyond the composition job itself.

Failure locus: none. The archive gate passes. Deployment evidence is pending.
