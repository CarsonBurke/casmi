---
date: 2026-12-11
line: v35
arm: raw-equivalence
status: completed
result: CPU CLI 4d873f23 exactly reproduced all three scores and rankings from 817be55c for 197 and 485 synthetic slots, including 17,113-edge parallel dispatch. Three rejection cases clean. No score or deployment claim.
topics: release, kaggle-serving
---

## 2026-12-11 · Black-box CPU contract for the live scorer

The [original isolated package](2026-12-11_v34_raw-reader.md) had exact CPU margin parity for seven comparisons, tested in a harness that used its internals. Its delivery interface also matters. Freeze reference CLI 817be55c76e376667b01df75fb602bbbf364e9bcbf7ad3c794018fc1de5d67f1 before assessing the independently refactored runtime. The [whole-slate comparison](2026-12-11_v35_slates.md) used archived development evidence. No development spectra, labels, evaluator, archive or rank tapes are inputs here. Use only fabricated acquisitions and drawn small-molecule structures, an independent Python process with a separate working directory, physical FoldA package and writable cache. Never import the scorer from this verifier.

Predict exact numerical parity across cold reference and replacement for each supplied slot and all three score columns. Report numerical and rank differences if this fails. Scores must be finite for retained scans, null with zero accepted scans, centered across distinct roster drawings, identical for an exact duplicate, and unchanged by reversal and irrelevant source, prior, label and score columns. Verify explicit slot and input keys, counts, stdout and output schema. Include singly charged acquisitions of both signs, multiple domains, an exact repeated acquisition, more than four scans on one owner, singleton, precursor-only, empty and unsupported cases. Exceed the 511-key Forward block width. Expect clean rejection and no finalized output for a wrong package identity, unsupported structure or missing coverage. Reject drift in the historical source subset or three inference assets independently of numerical checks. No target platform, reserve panel, deployment or score claim.

Unit checks under cpujob, two CPUs, 2G cap and 30s limit. Expected .001 CPU-h and .3 GiB RSS for tiny Polars frames and NumPy, minimum .1 GiB and .5 CPU-s. Stage under cpujob, two CPUs, 2G cap and 30s limit. One source parse and digest of the 94 MB inventory, ~.5 CPU-s and .1 GiB minimum, expect .001 CPU-h and .3 GiB RSS. Each CLI comparison under cpujob, two CPUs, 3G cap and 72s limit. Floor per package five authenticated model starts, two complete small multi-block passes and three parser cases, ~10 CPU-s and .8 GiB runtime. Predict 16–42 CPU-s (.012 CPU-h) and 1.7 GiB peak anonymous including the harness. Reuse graph and compiler caches across child processes. Zero GPU-s.

### 2026-12-11 · Freeze and parallel branch

37255 froze [the CLI scores](../../data/tmp/v35_raw_equivalence_20261211/reference.parquet) SHA-256 238f6f724cb3dd3979e00ded019b7d38c4f212026d30b1391a63eeff70f68477. The 197 slots comprise 627 unique acquisition and graph keys across 11 synthetic owners, 196 supported slots, 7,177 unordered edges and one unsupported slot. Both full runs were identical after restoring slot order. All three rejections and an all-empty query passed. Measured 27.32 CPU-s, 1.36 GiB peak anonymous, 1.85 GiB with page cache. 37258 staged the candidate [manifest](../../data/tmp/v35_raw_equivalence_20261211/package/manifest.json) 4d873f23d5e98b49cca9be7ab0991411aed86190451bd50c582efa19e6d45489. It adds the serving module and updates raw_reader.py.

The new parallel path requires at least 16,384 unordered edges, independently of the 511-key Forward blocking. Exercise it by adding twelve more owners with three scans each using the same 24 drawings. Expect 485 slots, 1,491 distinct measured keys, 17,113 edges, 1 unsupported slot and exact three-arm parity. Each larger run uses one ordinary positive CLI invocation. Preserve the original rejection and permutation checks on the 197-slot fixture. Two CPUs, 3G cap, 45s limit per extension. Floor one model startup and 1,491 small Forward rows, 6 CPU-s and ~1 GiB runtime. Expect 8–24 CPU-s (.0067 CPU-h) and 1.6 GiB peak RSS. Retain the granted two CPUs so the candidate schedules two workers.

### 2026-12-11 · Independent CLI comparison and remaining release work

37271 ran the full comparison against 37255 with maximum absolute differences 0 and no stable rank changes across all three columns. The ordered keys, duplicates, scan counts, null support, all-empty query and singleton agreed. An ordinary precursor-only measurement stayed supported through global evidence. The label, source and prior perturbation plus roster reversal was exact after restoring slots. Missing coverage, a malformed structure and a wrong external digest each returned the expected error and no score file. Measured 33.57 CPU-s and 1.52 GiB peak anonymous.

37270 froze the [larger CLI output](../../data/tmp/v35_raw_equivalence_20261211/wide.parquet), SHA-256 acf9fdf3e9ea28b199c3acb86cd4e5b7ab4fcdde850a53449900143fb4141cdb. 37282 compared the same 485 slots, 1,491 keys and 17,113 edges with two CPUs, above the candidate's dispatch threshold. All three score columns and their stable orders were numerically identical, with one explicitly unsupported slot in each result. CPU-s 14.74 and 15.32, peak anonymous 1.51 and 1.53 GiB respectively. These cold calls share other host activity and include compilation, imports and input validation. They do not isolate kernel speed. 37290 passed all six [unit tests](../../tests/test_v34_live_contract.py), including detection of a one-ULP score change with unchanged order.

The [verifier](../../scripts/v35/raw_equivalence.py) checks the complete inventory before launch. The candidate has 144 payload files plus manifest, 94,033,294 bytes. Exactly two source differences were observed, raw_reader.py ea77c740 and [casmi/v34/serving.py](../../src/casmi/v34/serving.py) b74e2b1c. The serving adapter still selects molecule_id and smiles alone from roster rows. Acquisition fields are restricted to measurement columns, ID, instrument, adduct, mode, collision energy and base peak intensity. The new module receives packed arrays, offsets and frozen model evidence. The three inference assets, historical packer, model, physical issuer, projection and scan parser retain their original bytes. No new data payloads are admitted.

The checks establish conditional equivalence for these inputs. They cannot establish the provenance of a future roster, raw precursor or instrument metadata, particularly if an upstream builder used labels, scores or owner IDs. Exact repeated MolStore rows vote once. Separate alias drawings can still alter the graph and centered scores. Synthetic input distributions do not establish performance or parity on competition data. Shipping still needs verified raw candidate generation, a selected scoring policy, null and unsupported-query handling, unique top-25 ranking, measured replay and target hardware validation. No platform, reserve or protected measurements were used.

To compare this staged package with the frozen outputs from the repository root, use the independent identities below. The optional `--freeze` action requires the original 817be55c package and a new destination.

```bash
folder=data/tmp/v35_raw_equivalence_20261211
candidate=4d873f23d5e98b49cca9be7ab0991411aed86190451bd50c582efa19e6d45489
scripts/host/cpujob --mem 3G --threads 2 --time-limit 72s --name v35-raw-equivalence -- \
  env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 .venv/bin/python -m scripts.v35.raw_equivalence \
  --package "$folder/package" --identity "$candidate" --reference "$folder/reference.parquet" \
  --reference-sha256 238f6f724cb3dd3979e00ded019b7d38c4f212026d30b1391a63eeff70f68477
scripts/host/cpujob --mem 3G --threads 2 --time-limit 45s --name v35-raw-equiv-wide -- \
  env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 .venv/bin/python -m scripts.v35.raw_equivalence \
  --package "$folder/package" --identity "$candidate" --wide --reference "$folder/wide.parquet" \
  --reference-sha256 acf9fdf3e9ea28b199c3acb86cd4e5b7ab4fcdde850a53449900143fb4141cdb
```
