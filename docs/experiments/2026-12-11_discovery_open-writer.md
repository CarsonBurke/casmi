---
date: 2026-12-11
line: discovery
arm: open-writer
status: completed
result: "Synthetic CPU 11/11 passed. An extra 64 draws for off-bank C3H8O wrote CCCO and CCOC while preserving the native 512 token sequences, scores, completion masks and ordered proposals exactly."
topics: writer, generation, formula-adduct, retrieval-recall, metric-key, speed
code: scripts/discovery/open_writer.py
---

## 2026-12-11: open-writer (discovery)

### 2026-12-11 · Before synthetic checks

Can the [open formula head](2026-12-11_discovery_open-formula-score.md) supply a separate writing path while retaining the [query-local V5 writer](2026-12-11_discovery_live-writer.md) exactly? The [paired development decoder](2026-12-11_discovery_free-writer.md) ran a different sampler and schedule. Use the current LiveWriter as control, its original three 320, 128 and 64 draw positions, 173 plus route number for randomness and unchanged native top 16 after resolution. Compare the raw token IDs, score bytes, completion masks and ordered proposals with extensions both disabled and enabled. Exercise query renaming, isolation, bounded and exhaustive extra selection, different budgets and failure cleanup.

Add an opt-in stream using the same measured evidence and donor lookup once per owner, one formula-window search, and one formula-specific condition for each distinct sampled composition. Keep extra route draws explicit in multiples of LiveWriter's width. An unfilled route consumes no draws. A selected extra outside the heavy-element vocabulary or requiring more heavy tokens than the sequence can fit remains visible with zero draws. No reassignment. Resolve extras by unmodified conditional token score with stable ties, completed spellings, exact formula and canonical-key checks, excluding native keys and capping the additional set at 16. No mixing with the native list and no new weighting.

Predict identical native outputs, a valid extra missing from the synthetic bank, failure on raw auxiliary columns and no change in earlier draws from extra draws on another route. Exercise the actual V5 classes on a synthetic model and synthetic acquisitions, including adversarial resolution fixtures. No released assets, assay, labels, trained checkpoints, protected data, GPU, training, submission or production changes. No claim of accuracy. Run only the new test file and the affected open-formula-score tests through cpujob. Per iteration two CPUs, 3 GiB cap, 45s. Floor .55 GiB RSS and 2 CPU-s for Torch, chemistry and a direct call. Predict .8–1.5 GiB RSS and 4–16 CPU-s (.0045 CPU-h) using jobs 36534 and 37728. No retained artifacts.

### 2026-12-11 · Conditional sampling and resolution

37771 passed [five decoding fixtures](../../tests/test_discovery_open_writer.py) and [six formula checks](../../tests/test_discovery_open_formula_score.py). Process CPU 4.810 s and peak RSS .950 GiB. Scope measured .480 GiB sampled anonymous and .864 GiB including cache. Ruff passed.

The [opt-in stream](../../scripts/discovery/open_writer.py) defaults to the original three routes. `stream(writer, rows, index, draws=(64,))` allows one extra composition with 64 additional draws. Pass an independently authenticated LiveWriter and a prebuilt FormulaIndex. Each owner receives the menu, actual draw counts, per-slot skip reasons and two separate proposal tuples capped at 16 distinct keys each. The caller controls extra budgets, final ranking and any combined cutoff. Unfilled routes disappear, selected impossible routes consume zero draws, and unspent budgets never move. Extras compete by native conditional token score, with native keys excluded. This leaves the native proposals untouched.

With the toy C/O vocabulary and a box over C,H,O,N, the head selected C3H8O outside the synthetic bank from precursor evidence. Its 64 draws yielded CCCO and CCOC. Native draws and ordered proposals matched LiveWriter under both controls and extensions, including changed identifiers, stream positions and a doubled extra budget with bounded selection. The first 64 extra trajectories were identical after doubling. Hooks saw one acquisition, donor search, native window, open search and blind encoding, plus one condition per sampled composition. The unsupported N case reported zero draws. A 17-key adversarial test checked the separate cap, full formula, completion, ties and native exclusions. No reference labels, real checkpoint, GPU, throughput claim or end-to-end rank read. The result establishes a synthetic decoding path only.
