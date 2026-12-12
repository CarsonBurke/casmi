---
date: 2026-12-11
line: board
arm: panel-nested
status: completed
result: "All 20 wrong global OOF substitutions rejected on synthetic data. Both 25-cell matrices passed nested ranker verification. TRAIN default plan shares 15 teachers, reducing one-pass row count from 8,480,384 to 5,300,240."
topics: eval-protocol, dev-panels, training-recipe, shortcut-leakage
code: scripts/discovery/panel_nested.py
---

## 2026-12-11 · Nested teacher features

### Before fixtures and TRAIN counts

Records search for panel-inner, nested-route and panel-training found [37845 and 37850](2026-12-11_board_panel-inner.md), [37774](2026-12-11_board_panel-training.md) and the [earlier pipeline fixture](2026-12-11_board_panel-grade.md). Every global out-of-fold feature can be valid for its own target while carrying an outer ranker's receiving labels through its teacher. Predict all twenty off-diagonal cells in that arrangement expose receiving families with full complement fits.

Declare a fixed teacher recipe and one ranker per receiving fold. Exclude both receiver and target from every teacher role. Exclude an optional ranker selector as well. Require complete physical training complements and bind the ordered physical target rows, teacher recipe and parent pins, score schema, feature bytes and a separate optional owner-target release at assembly. Test swapped models, mismatched columns or targets, omitted rows and individually clean global out-of-fold teachers. Require the real upstream and downstream family verifiers to agree on synthetic stores.

Expect 25 directed cells, ten three-fold fits shared across the 20 training cells and five four-fold fits for outer reads. Count approved scans admitted per one teacher pass, including the outer teachers. Forecast 5,300,240 rows vs 8,480,384 if every cell is trained independently, saving 37.5%. Also count the cyclic selector policy, excluding the following fold for each receiver. No measured training run or retained files. Use only the two signed training-family columns and approved training-pair bytes as in 37850.

The count needs a single assignment plus projection of every distinct complement. Minimum .4 CPU-s / .12 GiB, forecast .6–3 CPU-s (.00083 CPU-h), .35 GiB RSS, cpujob 1 CPU 2G 22s. The synthetic checks require actual producer fits on ten approved fixture observations. Minimum .6 CPU-s / .16 GiB, forecast 1–6 CPU-s (.0017 CPU-h) and .4 GiB RSS per targeted cpujob with 1 CPU 2G 30s. Zero GPU, no private observations or assessment.

### 2026-12-11 · Results

37874 passed nine [synthetic tests](../../tests/test_discovery_panel_nested.py) in 1.245 CPU-s with .279 GiB RSS. Added a common teacher policy check, source binding for the scoring callback and complete-owner alignment at the downstream step. 37877 passed all ten in 1.296 CPU-s and .277 GiB. Ruff passed. For each policy, 15 fresh synthetic producers supplied all 25 directed cells, then five new downstream products passed the actual [panel_inner](../../scripts/discovery/panel_inner.py) verifier.

The globally pooled controls passed their own one-fold verifier. Each synthetic family lookup was cold on its scoring target, yet it remembered **every** outer receiving family when reused in another ranker's training. All 20 such substitutions failed at assembly even under their own fresh score digests. The fixtures also rejected a hidden warm start, incomplete complement, divergent training schedule, swapped producer or feature columns, stale weights, omitted or reversed scans, and shifted target labels. An outer receiving role cannot accept targets.

37878 projected the signed [530,024 TRAIN pairs](2026-12-11_board_panel-inner.md) in .850 CPU-s with .263 GiB RSS. Every receiving split covered those rows exactly once across its roles. No private or real target values were read. These are physical pair counts per teacher pass, with no inference about model throughput or score.

| Outer policy | Teacher fits | Pair visits without sharing | Pair visits shared | Ranker fit rows | Selection rows | Receiver rows |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 15 | 8,480,384 | 5,300,240 | 2,120,096 | 0 | 530,024 |
| Select on the following fold | 15 | 6,360,288 | 3,710,168 | 1,590,072 | 530,024 | 530,024 |

The respective plan SHA-256 values are `d3a5885d8317c86f32961ea8df56adc5360a2e9fa0285439e96593e9594898ac` and `baafb6948b982f16eec523853e99e793691e9a0953fa4813e0be252e53328964`. Reproduce the counts with a 1 CPU, 2G cpujob running `python -m scripts.discovery.panel_nested`.

### Use on a fresh producer

1. Create a [Plan](../../scripts/discovery/panel_nested.py) for one fixed teacher recipe. For each entry in `plan.teachers`, write `plan.fit_rows(key).tobytes()` to a fresh fit-role file. Keep the sorted exclusion tuple as its key. In the fixed plan, (0, 1) uses exactly folds 2, 3 and 4. Both directions share that one teacher. With selectors 1 and 3 for receivers 0 and 2, the corresponding (0, 2) and (2, 0) directions train on different complements.
2. Freeze each `plan.plan_sha256(key, **declaration)` and named ancestor pins. Use `plan.fit` with the [physical trainer](2026-12-11_board_panel-training.md) declaration. Pin every resulting model receipt externally. `plan.verify` checks the full bank, exact fit pairs and all transitive exclusions. Teacher selection is fixed. Separate recipes require separate banks.
3. Create [Features](../../scripts/discovery/panel_nested_features.py) with the verified bank, scoring module, callback and ordered columns. Issue each distinct `(cell.teacher, cell.target)` once. The callback receives the bound model reference and physical lookup rows, then returns the observed pairs and finite per-scan features in the same order. Freeze all score digests before target assembly.
4. Assemble each receiver and role independently. The trusted target process supplies sorted unique TRAIN owner IDs, one canonical 14-byte key per owner and an independently published `target_pin`. Keep labels out of the scoring process and the receiver matrix. Preserve the matrix digest in the downstream training declaration. Merge all training and selection matrix parents, project `plan.ranker_rows`, and fit the ranker with `panel_inner.fit`. `Matrix.for_step` returns per-scan features and one key per intact owner. Verify the five fresh rankers before routing.

The wrapper authenticates declared file inputs, recipes and row alignment. It cannot discover a scoring callback secretly reading labels, prove arbitrary feature semantics, or validate an answer table against a pin generated from the same changed table. A real fit needs independently trusted control pins, audited label-free adapters and active use of the nested path. Existing signed producers and consumers remain unchanged.

### 2026-12-11 · Route mutation after verification

Review identified a concrete defect in the 37877 revision. Reassigning a cached cell could redirect an outer training slot to a diagonal teacher while keeping that teacher's own score digest. The external per-receiver pin would have caught it, but assembly should reject the route independently. Add that exact regression and attempt to change the assignment arrays and scorer fields. Replace the cached routing graph with immutable selectors and byte-backed axes, derive each role from the original selectors and guard matrix headers during step alignment. Predict rejection and unchanged row totals. Repeat the targeted file and TRAIN counts under the same resource budget. Both plan digests will change because the source participates in them.

37880 passed all 11 tests with warnings from deliberately setting NumPy array shapes. 37882 repeated the suite with that specific deprecation warning scoped out on the adversarial fixture, 11 passed, 1.565 CPU-s and .280 GiB RSS. Scoring and route definitions are frozen. Cells and target menus are derived separately from the same immutable selectors. Physical and family axes use fresh headers over immutable bytes. Producer mappings are read-only and the verifier rechecks their references. Attempting to change a matrix header aborts step alignment. A caller can still alter its own detached row list or callback state. Downstream users must explicitly carry the trusted matrix pins and all verified model parents into the ranker declaration.

37883 verified the same 25 cells, 15 teachers and pair counts for both policies in .831 CPU-s and .262 GiB RSS. Use these plan digests in place of 37878.

| Policy | Current plan SHA-256 |
|---|---|
| Fixed | `a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0` |
| Cyclic selection | `9894a6e6297f23e6cba69c437086d37c3776dc86a561b1282b1ed04607e7bfff` |
