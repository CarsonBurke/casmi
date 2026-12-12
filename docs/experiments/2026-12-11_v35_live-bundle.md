---
date: 2026-12-11
line: v35
arm: live-bundle
status: completed
result: "37765 passed 15 synthetic packaging checks. 37769 ran the isolated four-arm reader through CSV. The literal OCC primary winner at ranks 27 and 43 reached first under synthetic evidence. Missing, short and unsupported owners required explicit fallback. No real checkpoint scoring."
topics: eval-protocol, neural-ranker
code: scripts/v35/live_bundle.py, tests/test_v35_live_bundle.py, tests/test_v35_bundle_emission.py
---

## 2026-12-11: live-bundle (v35)

### 2026-12-11 · Before the checks

The [bridge package](2026-12-11_v35_live-stage.md) loaded in isolation but passed no acquisitions to the reader. The [roster](2026-12-11_v35_live-roster.md), [literal store](2026-12-11_v35_live-store.md), [wide reader](2026-12-11_v35_live-wide.md) and [score bridge](2026-12-11_v35_live-bridge.md) worked separately on synthetic examples. The [replay audit](../reports/current-replay-2026-12-11.md) identifies operator-supplied exact search, inverse, writer and Direct dependencies. No earlier live-bundle experiment found.

Can a single isolated program use a full supplied roster and its literal winning drawings to produce a local CSV? Extend the exact CPU package a1a635c6 with source only. Keep frozen V34 and V35 contents verifiable and retain the original three physical and four neural arms. Require a separately held manifest digest. Predict two independent builds on identical synthetic inputs will match, every loaded local module will originate under the staged root, and changed or missing dependencies will fail before prediction. Exercise a genuine temporary molecule store, aliases, explicit fallback and the complete score-to-CSV path with synthetic assets. Compare with independently checked expected owners, ranks and literal drawings. Include opt-in wide ties when the supporting adapter is available. No actual checkpoints, observations, held results or external release.

Two admissions per synthetic test file through cpujob with 2 CPUs, 4G each, 54s limit, zero GPU. One isolated import plus small tensors and file checks require about 3 CPU-s and .65 GiB RSS per run. Predict 6–16 CPU-s (.0045 CPU-h) and 1.6 GiB RSS including subprocess. A second pass covers fixture or implementation corrections. Retain this record and tests only.

### 2026-12-11 · Synthetic package and isolated handoff

[37765](../../tests/test_v35_live_bundle.py) passed 15 checks in 3.28 pytest seconds, 5s elapsed, .44 GB peak anonymous and .44 GB resident. Rebuilding from the same generated assets and extending the existing test parent produced identical inventories. The original V34 verifier accepted the combined files. Changed inherited weights, roster code, writer contract and a newly computed manifest advertising a changed Direct issuer were rejected. A linked parent directory could not redirect writes. The test trust anchors exist only in temporary launcher copies.

[37769](../../tests/test_v35_bundle_emission.py) ran a separate Python process with `-I -B -S`, adding the installed third-party library directory explicitly. Every imported project module resolved under the staged root. It exercised the real scan packer, literal store, metric keys, Direct ranking, physical projections, four neural arms and CSV writer. Inputs, model parameters, writer output, encoding, search, Forward evidence and padding examples were synthetic. The package contained the current V34 source closure for this fixture. The historical 37599 serving file `b74e2b1c` predates the replay revision and remains unchanged in the production parent.

One owner supplied two scans and 27 retained keys. A second supplied two keys. All 56 candidate observations reached the synthetic Forward, including the winning `OCC` spelling of the shared key on the first owner and `CCO` on the second. The higher-scoring alternate hypothesis was excluded. The constructed full arm promoted the shared rank-27 key to first place. A 43-key case used the opt-in wide path and preserved every key through scoring, again emitting `OCC` first. The independent fixture compared the entire CSV contents, including the quoted owner ID, required order, 23 short-list replacements, two wholly missing lists and all 25 unchanged Direct ranks for an unsupported owner. Without explicit fallback an unsupported owner produced no file. A final inventory check passed after the private stores closed.

Parent and child used 2.387 and 13.810 CPU-s, respectively, .00450 CPU-h total. The child includes imports, real molecule processing and both ordinary and wide paths. Their individual peak RSS values were .729 and 1.106 GiB. The shared scope measured 1.02 GB anonymous, 1.03 GB resident and 1.49 GB including page cache. Pytest flagged 1,062 MB incremental memory for the isolated imports. No GPU, retained package or release.

### Reproduction and boundaries

The [launcher](../../scripts/v35/live_bundle.py) has SHA-256 `fb7963d014391a59b329cfcad534d929dc364ff916ea1b0cce43cb0042ac4a2b`. It pins the [37599 parent](2026-12-11_v35_live-stage.md), plus exact hashes for Direct, LiveInverse, the literal roster and store, and the [wide path](2026-12-11_v35_live-wide.md). It extracts only the raw field sets and Proposal from the pinned writer. This avoids importing the generator and training modules for the data contract. The operator must separately authenticate the writer, full pre-cutoff search, inverse projection, Direct weights, raw acquisitions, required IDs and external dependencies. The [native v32 search](2026-12-11_discovery_live-search.md) has additional archived dependencies outside this package.

Build from the source checkout with `python -m scripts.v35.live_bundle stage RAW_PACKAGE V35_FIT NEW_DIRECTORY` and keep the printed digest outside the package. In a clean Python interpreter use a trusted launcher and construct all provider objects after loading. Imported `scripts` and `casmi` modules must belong to the package.

```python
import runpy

load = runpy.run_path(trusted_launcher)["load"]
runtime = load(directory, manifest_sha256, cache=external_cache, wide=False)
# Construct the independent providers here.
issued = runtime.submit(
    acquisitions, output_csv, required_ids, inverse=inverse, writer=writer,
    search=search, issuer=direct_issuer, fallback_ids=approved_fallback_ids,
)
```

Use `wide=True` for complete wider ties under the [published budget](2026-12-11_v35_live-wide.md). Reproduce the checks with one file at a time under `scripts/host/cpujob --mem 4G --threads 2 --name v35-bundle-check --time-limit 54s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q FILE`. The two files are `tests/test_v35_live_bundle.py` and `tests/test_v35_bundle_emission.py`. The synthetic comparisons establish contract behavior. Deployment with real search and checkpoint assets, literal ranking parity, cost at actual scale and model accuracy remain unverified.
