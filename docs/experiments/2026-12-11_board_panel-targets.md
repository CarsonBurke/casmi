---
date: 2026-12-11
line: board
arm: panel-targets
status: completed
result: "88,940 TRAIN owners, unique canonical keys and exact drawings. All 530,024 physical routes agree, zero missing graphs. All 15 nested teacher exclusions, five fit projections and 12 adversarial fixtures passed."
topics: training-recipe, eval-protocol, dev-panels, metric-key, data-sources
code: scripts/discovery/panel_targets_issue.py
scratch: data/tmp/panel_targets_20261211/
---

## 2026-12-11 · Before TRAIN projection

Search for panel-targets, panel-training, panel-allowlist, panel-spectra and natural-incidence found the [positive owner roster](2026-12-11_board_panel-allowlist.md), [physical alignment](2026-12-11_board_panel-spectra.md), [training guard](2026-12-11_board_panel-training.md) and [nested matrix](2026-12-11_board_panel-nested.md). No signed owner target projection surfaced. Expect 88,940 unique metric keys and exact registered drawings, 530,024 matching physical scan routes and zero family crossings. Test equality explicitly across signed owner rows, signed physical scan routes and the cached key for each exact library drawing. Count every missing or inconsistent target before publication. Use only approved TRAIN projections and authenticated family assignments. No access to selection or reserve labels, scores, reference donors or protected evaluations.

Plan one approved identity and coverage census plus one signed publication. Each requires verifying the source digests, sparse key and graph lookups, one sorted owner projection and physical row comparisons. Predicted 0.001–0.004 CPU-h per pass at 2 CPUs and 1.5–4 GiB RSS including file-backed rows, 6 GiB cap. Floor around 0.0003 CPU-h and 0.2 GiB for hash streaming, loaded runtimes and selected columns. Fixtures and authenticated loader checks each predict 0.0003–0.0015 CPU-h, 0.2–0.6 GiB RSS, 2 GiB cap on one CPU. Their floors are import plus one fixture or complete verified TRAIN projection, around 0.0002 CPU-h and 0.15 GiB. Zero GPU-s throughout.

## 2026-12-11 · Census and fixture checks

37889 filtered the signed family-route key and physical scan tables and the library inventory by the positive allowlist. All 88,940 owners had distinct metric keys, distinct exact drawings and status-zero drawn graphs. Every cached metric key matched its signed owner and all 530,024 scan-to-owner routes agreed. Byte lengths of the exact drawings peaked at 157. Measured 3.13 CPU-s, 2.875 GiB process RSS including mapped cache indexes, 0.25 GB anon.

37905 passed all 12 fixture tests on real cache and plan APIs with synthetic contents. Measured 0.98 CPU-s, 0.278 GiB RSS and 0.11 GB anon. Replace the deprecated NumPy shape mutation with a fresh-header identity assertion and rerun on the same budget. For publication, use the previously declared second full pass to prepare and a separate authenticated loader check to pin and publish. Check all 15 teacher masks and five fit-only ranker label pins using that load. No selection projection.

## 2026-12-11 · Published TRAIN targets

37909 ran `python -m scripts.discovery.panel_targets_issue prepare`, using 4.63 CPU-s, 2.831 GiB peak RSS and 0.22 GB anon. The file-backed sparse lookups accounted for most resident memory. 37912 passed all 12 tests in `tests/test_discovery_panel_targets.py` without warnings, using 1.10 CPU-s, 0.271 GiB peak RSS and 0.10 GB anon. These include a jointly swapped owner and physical scan key mapping caught by the independent exact drawing lookup, missing or unsupported graphs, conflicting acquisition keys, overlong keys and drawings, duplicate identity, changed parents and replacement of payload plus receipt.

37916 published via `scripts.discovery.panel_targets_issue.publish()`, then verified the independent receipt pin, default nested plan, immutable arrays, complete physical teacher masks and fit labels in 1.29 CPU-s, 0.293 GiB RSS and 0.14 GB anon. All 15 teacher fits exclude the intended families. The 53,345 TRAIN families partition the 88,940 owners into five receiving sets of 18,038, 17,662, 17,614, 17,727 and 17,899. No roles outside TRAIN enter this product.

`data/tmp/panel_targets_20261211/{targets.npz,receipt.json}` occupies 2,709,900 bytes. Receipt SHA256 `c662d70045abe932a790137c155a7cee05e06c766e1e8865a8eef4178035e4fe`, payload `1af7fad6bda8424de345a833c37631b7f7ed74e006ec5c518d119fb3aea7399c`. The public loader takes no input path or caller-provided digest. Each row contains an ascending physical owner, S14 metric key, S157 exact drawing, drawn-graph row index, compressed zero-based family ID and fold. The drawing bytes are authoritative. Consumers dereferencing the graph pointer must use the same registered graph generation and authenticate their own derived tensors. Graph features and fingerprint values stay in their respective stores.

Use `t = scripts.discovery.panel_targets.load()` and `t.teacher(plan, (0,))` for the 70,902 fit positions excluding fold zero. Other teacher keys follow [the same nesting contract](2026-12-11_board_panel-nested.md). `t.for_plan(plan, receiver)` returns immutable fit owner IDs and keys together with a pin suitable for `Features.assemble`. It refuses receiver and selection requests. For default plan `a635b0832480ca9054a0f75e5356bd12b99860e37757a28659e9767e94f083b0`, 37916 measured the following label pins.

| Receiver | Fit owners | Target SHA256 |
|---|---:|---|
| 0 | 70,902 | `1dabadea7c7799ab1f7e2f945222b62d479ec9ff4fb8adb4c437878b0ffa4263` |
| 1 | 71,278 | `ee88e80d01c5cad4d34b8a53e579e11cdee274110b97bd5f6531897795532911` |
| 2 | 71,326 | `7200f10adbeadb755b8b8efbb821112f5415bf90fd27859c203474b8f9209324` |
| 3 | 71,213 | `9eaf6e9dbc39f3060eebe4c1bed08a3f1700aae3ea0818f90f34e87c80fb2a2b` |
| 4 | 71,041 | `f14ddcc1477f08364135bc2004efe7270d33adb6d1faef8e2ca70afb78c63a7b` |

The full signed TRAIN table is available to the trusted trainer. Training callbacks and inference processes should receive their own projections only. The role checks protect the routed interface. Code that directly hands the entire table to a model can still leak inner labels. Verify all derived features, normalization, donor sets and checkpoint ancestry independently. No evaluation or promotion claim.
