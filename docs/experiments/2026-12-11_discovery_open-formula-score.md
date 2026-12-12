---
date: 2026-12-11
line: discovery
arm: open-formula-score
status: completed
result: "Synthetic V5 CPU, 6/6 passed. Native slots exact, maximum packed log-score error 8.11e−6 nats over six formulas. Top seven extras agreed on 6,057 candidates with 6,057 diffuse or 1,644 concentrated tail evaluations."
topics: writer, generation, formula-adduct, retrieval-recall, speed
code: scripts/discovery/open_formula_score.py
---

## 2026-12-11: open-formula-score (discovery)

### 2026-12-11 · Registered synthetic checks

Can the [open formula stream](2026-12-11_discovery_open-formulas.md) supply extra routes to the [live V5 formula decoder](2026-12-11_discovery_live-writer.md) while preserving its original slots? [Formula recall](2026-11-29_formula-recall_v1.md) considered a wider window of bank formulas. The [measurement audit](2026-12-11_discovery_writer-input.md) showed that even the measured center of a single query can depend on scan selection and precision. Keep the live V5 scan, adduct, peak, donor and measured neutral-mass rules and its analog shifts. Preserve all three native route positions, including nearest-bank fallback, truncation to 512 choices, equal-score order and repeated last route. V5 uses joint head log probabilities, with no separate mass residual, popularity or catalogue bonus.

Expose every other in-window composition within the supplied bounds to that head. Fail on counts outside 0–191 before any lookup or clamping. For extras, reuse the blind memory and each layer's projected memory keys and values once per query. Compare the split log probability of carbon and hydrogen plus the remaining fourteen conditional terms against a direct native FormulaHead evaluation. Check an optional upper-bound search using the same split score. Require identical native slots, inclusion of a formula absent from the bank, a single blind encoding per query, no counts aliased at 192, and correct raw-input isolation. Predict maximum absolute difference below 3e−5 nats against native FP32 on the small synthetic model and matching extra routes between exhaustive and bounded scoring. Test wider-than-512 support independently of the native list cap.

Only synthetic raw rows, weights, donors and formula counts in the CPU fixture. No historical tape, real checkpoint, held or test acquisition, training, sampling, GPU or serving change. No ranking-accuracy claim. One focused test file per iteration under cpujob, two CPUs, 3 GiB and 45s. Minimum .5 GiB and 1.8 CPU-s for imports, one acquisition, context construction and a small head call. Estimate .7–1.4 GiB RSS and 3–15 CPU-s (.0042 CPU-h) including first-call compilation and controlled checks, using the prior live Writer fixtures as a reference. No retained outputs beyond this record.

### 2026-12-11 · Synthetic control and packing check

37719 passed five tests in 4.016 process CPU-s, .954 GiB peak RSS, .495 GiB sampled anonymous peak. Native joint probabilities matched the direct full-head CPU output byte for byte. Maximum discrepancy on six formulas through the decomposed score was 7.63e−6 nats. Both searches selected the same seven additions, evaluating all 6,057 available tails around neutral mass 650 on a toy head with diffuse logits.

Before a second synthetic-only run, remove masked memory tokens from the extra-route attention input once per query to avoid projecting or attending to padding. Keep the literal native path. Repeat the comparison at the same tolerance, include a nonuniform bank menu and check a deliberately concentrated positive control with bias −120 on classes above 24. Expect identical selected routes across the two searches and fewer tail evaluations on the concentrated control. Same resource limits, CPU and memory estimates as above.

### 2026-12-11 · Packed search

37728 passed all six cases in [the synthetic test](../../tests/test_discovery_open_formula_score.py), 3.721 process CPU-s, .957 GiB peak RSS, .497 GiB sampled anonymous peak, .689 GiB cgroup memory peak including cache. Ruff passed. The direct native joint score was byte-identical to Writer.score_formulas on six formulas including the largest allowed count. The native menu agreed under ties, nonuniform logits, duplicates and nearest fallback. The uncatalogued C6H10 route followed all three repeated native slots. A skipped bank formula offered separately was identified in the bank. Extraneous raw fields and invalid counts failed before scoring.

Removing masked padding retained agreement within 8.11e−6 nats of the original FP32 head on those six formulas. Both 6,057-row searches produced identical top seven extras under each head. Prefix filtering evaluated 6,057 tails on the diffuse model and 1,644 on the deliberately concentrated model. Hooks verified a single blind encoding, a shared projection of the unpadded memory for each layer and blocks of at most 64 tails. The 192-carbon prefix table uses two positions per carbon independently of this block limit. These observations establish the implementation on the CPU fixture. They give no trained-head estimate of pruning, ranking, throughput or downstream writing. Different kernels, batch shapes or precision may shift very close scores.

Use `score_stream(writer, rows, index, extra=k, score_batch=128)` with an authenticated LiveWriter and a prebuilt FormulaIndex. Each owner receives the measured neutral mass, read-only routes in Writer elemental order, native slot count, exact bank flags and number of extra tails scored. The first three slots, where available, retain the original 320, 128 and 64 draw budgets. Supply an independent allocation for any appended slots. Exhaustive scoring is the default. `bounded=True` uses the same fixed joint C,H table and the nonpositive log score of the other fourteen elements. The caller supplies the inclusive search bounds, each below 192. Neither route selection nor bank membership implies structural validity, novelty, decoder feasibility or correctness. No live producer or locked validator changed.

### 2026-12-11 · Shared acquisition for conditional decoding

[37771](2026-12-11_discovery_open-writer.md) factored the common query plan into `plans`, retaining donor indices and scores with the acquisition and menu for an optional token sampler. The six original CPU fixtures passed again, with unchanged packed error and tail counts. The no-extra control now skips index access and the bank lookup for native slots.
