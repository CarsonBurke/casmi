---
date: 2026-12-11
line: board
arm: panel-ancestry
status: completed
result: "54 synthetic checks passed for recursive TRAIN-only producer admission, changed physical pairs, role drift, parent cycles and substituted outputs. No real refit or held predictions."
topics: eval-protocol, dev-panels, shortcut-leakage, training-recipe
code: scripts/discovery/panel_ancestry.py
---

## 2026-12-11 · Training inputs of prospective producers

### Before fixtures

Records search found the [positive pair release](2026-12-11_board_panel-allowlist.md), [37422 role lock](2026-12-11_board_panel-feasibility.md) and [historical parent correction](2026-11-24_iso-unified_lists-s3-ancestry.md). The [refit review](../reports/prospective-refit-2026-12-11.md) requires a consumer of actual training ancestry. A legal recipient can still consume an out-of-population teacher or donor.

Predict that preflight can admit a shared upstream model exactly once, validate authorized draws with replacement, then reject out-of-scope, stale, aliased, substituted or unbound inputs at any declared depth. Exercise producer output hashes, named parent pins, physical roles, namespace and in-run changes on synthetic files only. Check a cycle, a diamond and an apparently valid local reissue with a stale dependency. No real training data, evaluation inputs, scoring, queue intervention or release.

The lower bound is one import plus one read per unique temporary file and exact pair check. Estimated .5 CPU-s and .2 GiB minimum, forecast 1–4 CPU-s (.0011 CPU-h) and .5 GiB RSS including pytest startup. Use cpujob with 1 CPU, 2G and 24s per targeted synthetic file. Zero GPU.

### 2026-12-11 · Producer admission

[Guard](../../scripts/discovery/panel_ancestry.py) and [adversarial fixtures](../../tests/test_discovery_panel_ancestry.py). 37671 passed 52 initial tests. The revised guard checks actual [measurement receipt](2026-12-11_board_panel-spectra.md) bytes at admission and completion. It requires at least one observed physical batch per declared role. Catching a failed batch check still prevents publication. 37705 passed all 54 tests, .367 CPU-s and .079 GiB peak RSS via `casmi.usage.process`. Initial import estimates were conservative for this single file. Both jobs used synthetic temporary files and no GPU.

All paths are project-relative, without symlinks or hard links. Each role uses a sorted, unique physical subset in [37611 format](2026-12-11_board_panel-allowlist.md). For a role admitting all TRAIN acquisitions use the original pair file directly. Use the sampler's physical `scan` and `mol_id` before any local reindexing. Metadata `spec_id` identifies a different axis.

```python
from scripts.discovery.panel_ancestry import Parent, preflight, verify
from scripts.discovery.panel_spectra import observed_sources

sources = observed_sources()
parents = {"teacher": Parent(weights, teacher_receipt, pinned_teacher_sha256)}
run = preflight(
    producer=driver, output=new_weights, roles={"fit": fit_pairs, "selection": selection_pairs},
    parents=parents, expected_input_sha256=frozen_input_sha256, **sources,
)
# At every input boundary, before transforming the admitted physical rows
run.require_pairs(role, physical_scans, observed_mol_ids)
# Only after the producer has written new_weights
model = run.seal(new_receipt)
actual_hashes = verify({"forward": model}, **sources)
```

A producer with no learned inputs supplies `parents={}`. Every ancestral leaf requires at least one physical role. Record `run.input_sha256` during plan construction and supply it independently before fitting. Changing a named parent, role, source or calibration input then changes the plan. Pin every root receipt independently at the consumer. A parent cannot supply its own trusted pin. Verification rebuilds canonical receipts recursively from observed files, including source namespaces, role pair bytes, producer script, parent identities and actual output bytes. It checks a shared ancestor once, rejects cycles and conflicting aliases, and makes no authorization to evaluate or promote.

**Scope.** These checks establish the admitted set and checked input boundaries. They cannot discover a producer reading undeclared files, prove exact gradients or certify family separation inside TRAIN. Drivers must bind configuration and code dependencies, enforce inner splits separately, read approved peaks through `TrainingSpectra`, validate every batch and expose every warm start, teacher, prior, donor and selection input. A newly signed receipt alone cannot rehabilitate historical weights. No live producer was trained or certified here.
