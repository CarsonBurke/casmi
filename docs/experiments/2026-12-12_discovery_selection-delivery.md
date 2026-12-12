---
date: 2026-12-12
line: discovery
arm: selection-delivery
status: completed
result: "39898 public serving aggregate. 39908 production reader 0.247s, every composition matches the alias policy, relative probability mass error 1.37e−13. No measures or grades."
topics: catalogue-prior, formula-adduct, kaggle-serving
code: scripts/discovery/selection_delivery.py, src/casmi/inverse/selection_production.py
scratch: data/tmp/discovery_selection_delivery_20261212/production/
---

## 2026-12-12 · Production-only public aggregate

Search for deployment-only, catalogue authority and visible serving found [production custody](2026-12-12_discovery_deployment-measurements.md), [conditional menus](2026-12-12_discovery_deployment-menu.md) and the [public deployment](2026-12-12_discovery_observed-path-serve.md). Authorized by the lead as a separate production primitive for [population selection](../ideas/source-population-selection.md). The competition reader admits physical catalogue representatives modulo its own four duplicate aliases. Use only the pinned catalogue axes, public source flags and the competition reader manifest. No historical inputs, no private data, no measurements or targets, no comparison of aggregate tables and no offline grading. Count once per visible physical representative at each composition. Preserve all original source overlaps, give equal global mass to all, literature and natural registry populations. Deliver a portable density and authenticated production reader as a distinct namespace, refusing any inventory, alias or checksum mismatch.

Predict exact competition visibility at every composition, global normalization error below 1e−11 relative, compressed table <6 MiB, read including verification <1.0s warm. No score forecast on this ungraded aggregate. One CPUjob 2 CPUs 3 GiB 32s estimated .003 CPU-h, 1.6 GiB RSS/.85 anonymous vs .001 CPU-h for inventory authentication, one linear source pass, packaging and verification and .5 GiB minimum imports and arrays. Fixture and production mount read 1 CPU 2 GiB 23s, .002 CPU-h 1.1 RSS/.55 anonymous vs .0008 and .25 minimum. GPU zero.

### 2026-12-12 · Production read verified

[39898 release](../../data/tmp/discovery_selection_delivery_20261212/production/receipt.json) 07c4f1b8 contains a 3,562,813-byte [table](../../data/tmp/discovery_selection_delivery_20261212/production/density.npz), SHA-256 2170819e070762e8f75ecf2fe386e1a5a63ba082425774d3752b2776ff96c35a. Verified every composition against the independent physical alias eligibility rule, relative mass error 1.37e−13. Isolated builder restricted project data access to four public physical axes, source flags, competition manifest and the new production destination. 4.68 CPU-s, 1.45 GiB RSS, .71 anonymous. Counts .44s, packaging .64s, verification .53s including repeat processing. 39901 two fixture tests passed, including wrong inventory, alias type, order, changed table and wrong receipt.

[39908 production check](../../data/tmp/discovery_selection_delivery_20261212/check.json) 16aa3ccd, .247s complete archive authentication and projection through [selection_production.read](../../src/casmi/inverse/selection_production.py) at ordered serving aliases. 3.45 CPU-s including imports and physical index authentication, 1.11 GiB RSS, .47 anonymous. In a competition reader call selection_production.read(directory, inventory, banned).dense() once and pass the result to selection_density.project on each batch of inventory indices. Banned is the integer vector of physical alias rows in serving order. The reader has no query or truth argument. Deployment only. There was no comparison with offline tables, historical data, model training or evaluation.
