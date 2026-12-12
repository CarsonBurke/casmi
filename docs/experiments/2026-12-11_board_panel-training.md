---
date: 2026-12-11
line: board
arm: panel-training
status: completed
result: "33 synthetic tests passed. Identical model bytes across two source partitions, native Writer inputs verified, no release after interrupted epochs, substituted parents or stale measurements."
topics: training-recipe, eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/panel_training.py
---

## 2026-12-11 · Complete training reads before publication

### Before fixtures

Records search found [verified physical blocks](2026-12-11_board_panel-spectra.md), [ancestor admission](2026-12-11_board_panel-ancestry.md) and [the blind issue boundary](2026-12-11_board_panel-issue.md). An individual approved batch cannot certify that a trainer consumed the entire requested population. Test that a driver using these actual APIs can isolate owner-complete role subsets, preserve every native peak and scan, repeat only the declared epochs and issue a new verified product exclusively after a complete, ordered training read.

Predict synthetic training results will agree across owner block partitions and with direct arithmetic over the allowed physical inputs. Attempts to split held-selection owners, substitute other approved rows, alter the schedule or restore a partial iteration must not publish a verified product. A declared donor may also be a fit owner. Observe publication failure on an interrupted writer and on stale parent input. No real data, new model selection or evaluation. Minimum one read per tiny synthetic fixture plus imports, ~.35 CPU-s and .08 GiB. Forecast .6–3 CPU-s (.00083 CPU-h) and .25 GiB RSS including pytest. Use cpujob with 1 CPU, 2G, 24s per targeted file. Zero GPU.

Include an actual `TrainingBatch.writer(None)` native conversion on the synthetic multirole source. The NumPy projection is negligible. Extra module imports and a possible Numba compile add a .2 CPU-s / .1 GiB floor. Forecast 1–5 CPU-s total, .65 GiB RSS under the same cap.

### 2026-12-11 · Measured fixtures

37766 passed 30 [fixtures](../../tests/test_discovery_panel_training.py) at 1.604 CPU-s and .289 GiB peak RSS. Added per-epoch counts and final comparison of producer inputs to the initial declaration. 37774 passed 33 at 1.447 CPU-s and .281 GiB RSS, including role truncation during a repeated epoch, changed peaks between epochs and a removed parent during training. Ruff passed. Zero real data, GPU work or retained models.

On the miniature two-store fixture the weighted mean over three scans is 1,100/3. The resulting NumPy model files matched byte-for-byte across one two-owner block and two single-owner blocks. The separate mixed-role read issued donor, fit, selection and fit epochs in that order. After projection the native Writer saw matching CE, precursor and peak offsets. A fresh downstream product read its teacher and used only the three approved scans. Changes to the teacher's bound recipe broke recursive verification.

### Consumption

Supply one physical pair file per role in [37611 format](2026-12-11_board_panel-allowlist.md). Use complete owners, every approved scan in each selected owner, one row per scan in ascending physical order. The same owner can supply declared fit and donor roles. Selection owners must be separate from every other direct role. The [driver](../../scripts/discovery/panel_training.py) preserves intact roles without copying every peak. Mixed blocks gather only the matching owner runs and rebuild peak and owner offsets.

```python
from scripts.discovery.panel_training import fit, plan_sha256

declaration = dict(
    producer=driver_path, roles={"fit": train_pairs, "selection": selection_pairs},
    parents={"teacher": trusted_parent}, output=weights_path, receipt=receipt_path,
    schedule=("fit", "fit", "selection"),
)
pin = plan_sha256(**declaration)  # freeze independently before use

def trainer(steps):
    for step in steps:
        update_or_select(step.role, step.epoch, step.block, step.batch)
    return save_native_model  # accepts a binary stream

model = fit(**declaration, expected_plan_sha256=frozen_pin, train=trainer)
```

Use project-relative paths and fresh destinations. Each scheduled role is read in source order. The iterator must exhaust, including its final stop. An interrupted execution needs a fresh declaration. Any restored weights must enter as pinned parents. The output receipt binds the native product and its adjacent `.training.json` recipe through [producer ancestry](2026-12-11_board_panel-ancestry.md). Keep all three together. Check the external plan pin against the producer hash in the trusted model receipt.

This guard establishes which blocks reached the trainer. A trainer can still ignore a block or read unregistered inputs. The caller must review the training callback, configuration, label transforms, and inner family separation across upstream fits. There is no result here on a real model or held population.
