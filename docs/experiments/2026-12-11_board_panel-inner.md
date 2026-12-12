---
date: 2026-12-11
line: board
arm: panel-inner
status: completed
result: "Old guards accepted direct sibling and two-hop teacher leakage. 24 synthetic tests passed. Of 88,940 TRAIN owners, 50.86% would have a fit relative in expectation under independent five-way owner splitting. Family allocation has zero crossings."
topics: eval-protocol, dev-panels, training-recipe, shortcut-leakage
code: scripts/discovery/panel_inner.py
---

## 2026-12-11 · Nested family separation on approved training sources

### Before measurement

Records search for panel-training, panel-allowlist, panel-ancestry, panel-capacity and inner-fold found [37774](2026-12-11_board_panel-training.md), [37611](2026-12-11_board_panel-allowlist.md), [37705](2026-12-11_board_panel-ancestry.md), the [training chemistry projection](2026-12-11_board_panel-capacity.md) and [an earlier nested cross-fit](2026-12-06_specworld_clean-slim-issuer-v23-phys-arbiter.md). The current trainer excludes exact direct selection owners. Predict two actual failures on synthetic inputs that pass both existing checks. A fit owner can share a preclosed family with a selection owner. An admitted teacher can have used the exact receiving owner or its family in any ancestral role, even through a parent with no direct overlap.

Read only the signed training projection's physical owner and preclosed family arrays. Check their joint family digest before restricting to the 88,940 owners allowed by 37611. Work on those approved pairs only. No eligibility flags, targets, reserve, private grade, model training on real inputs, fingerprints, new graph construction or exported identifiers. Predict 53,345 remaining families. With independent uniform five-way owner assignment the expected share of owners with another family member in a different fold exceeds .35. For a family of size n, that probability is 1 − (.2)^(n−1). With a separate selection fold it is 1 − (.4)^(n−1) for a relative in the three actual fitting folds. Report the corresponding expectations for physical scans. These are potential training admissions, without modeling gradients.

Allocate complete families to five folds in descending scan workload, then owner count and ascending family ID. Minimize current load by scans, then owners, then fold index. Predict zero cross-family assignments and exact coverage. Each receiving fold requires a separate fit, with independent family checks on all named ancestry. A receiving fold and an optional selector must both be clear of upstream supervision.

Minimum signed metadata read and allocation ~.2 CPU-s/.08 GiB including imports. Forecast .4–2 CPU-s (.00056 CPU-h), .3 GiB RSS. One CPU, cpujob 2G cap, 20s. Fixtures use synthetic TRAIN files with the real preflight and consumer APIs. Minimum one import and small projected batch, .35 CPU-s/.08 GiB. Forecast .6–3 CPU-s (.00083 CPU-h) and .3 GiB RSS per targeted cpujob, 1 CPU, 2G, 24s. Zero GPU.

### 2026-12-11 · Family census and leakage witnesses

37825 verified the signed `mol_id, family` projection and the positive pairs, .497 CPU-s and .253 GiB peak RSS. No other cohort columns entered the [allocator](../../scripts/discovery/panel_inner_folds.py). Family closure from [37079](2026-12-11_board_panel-capacity.md) preserves links through acquisition copies, Murcko groups, heavy skeletons and Morgan similarity ≥.65 even when intermediate owners are later removed. Among 53,345 approved families, 12,776 have multiple owners, covering 48,371 owners and 267,989 scans. Maxima are 435 owners and 2,144 scans. The following expectations assume independent uniform assignment of owners, evaluated once per receiver.

| Owner split | Expected owners with another family member admitted to fit | Corresponding receiving scans |
|---|---:|---:|
| Four folds used for fit | 45,237.15 of 88,940 (50.86%) | 250,091.99 of 530,024 (47.19%) |
| Three folds used for fit, one for selection | 41,176.19 (46.30%) | 227,079.04 (42.84%) |

The observed family allocation crosses zero families. Fold totals follow the pinned owner, family and fold digest `f18a9e08c98d84fe280b95b2418c6b357ff0b0cb6973ff5fb7a488c00f466a6c`.

| Receiver | Families | Owners | Scans |
|---:|---:|---:|---:|
| 0 | 10,668 | 18,038 | 106,004 |
| 1 | 10,669 | 17,662 | 106,005 |
| 2 | 10,669 | 17,614 | 106,005 |
| 3 | 10,669 | 17,727 | 106,005 |
| 4 | 10,670 | 17,899 | 106,005 |

37840 passed 22 synthetic tests (1.012 CPU-s, .278 GiB RSS). 37845 passed all 24 (.995 CPU-s, .281 GiB) after adding the locally rebound receipt and exact expectation checks. Ruff passed. [Fixtures](../../tests/test_discovery_panel_inner.py) use real training, measured block and producer APIs with synthetic stores. A lookup keyed by a shared precursor memorized a sibling's synthetic class and recovered the lone selection answer. The same lookup trained on an unrelated family had zero hits. Cold child rows still recovered the answer when a teacher trained on that owner or its sibling, then passed its table to an intermediate warm start. Both examples passed the earlier trainer and recursive ancestry checks. These are constructive failures of scope, with no estimated score effect.

Before confirming the final materialization, require the pinned projection, all scan-owner pairs assigned exactly once, and agreement between owner and scan routes. One pass over the approved pairs, no output beyond totals. Same census budget plus .05 CPU-s and .03 GiB for the indexed coverage check. No role files retained.

### 2026-12-11 · Verified physical routing and consumption

37850 reproduced the assignment digest and all five counts, 1.034 CPU-s and .246 GiB RSS. All 530,024 scan-owner pairs appeared exactly once, in strictly increasing scan order per fold, under the fold of their preclosed family. Nothing on disk was relabeled. No reserve, private grade or real model run.

Use [panel_inner](../../scripts/discovery/panel_inner.py) at both boundaries. The original signed training and issue modules are unchanged. For each receiving fold `i`, `Split(i, selection=j).rows()` gives sorted positive `fit`, `selection` and `receiver` pairs. Use separate fresh role files in [37611 format](2026-12-11_board_panel-allowlist.md) for the first two. Keep the receiver out of every training role. Omit `selection` if the producer is fixed without a selection pass.

```python
from scripts.discovery import panel_inner

split = panel_inner.Split(receiver=i, selection=j)
pin = panel_inner.plan_sha256(split=split, **declaration)
# Freeze each plan and all external parent receipt pins independently.
models[split] = panel_inner.fit(
    split=split, **declaration, expected_plan_sha256=trusted_plans[split], train=trainer,
)
# Once all five model receipt pins have been independently recorded
routes = panel_inner.verify_oof(trusted_models, expected_plans=trusted_plans)
```

The declaration and callback follow [panel-training](2026-12-11_board_panel-training.md). The new checks reserve the entire receiver and optional selector across every upstream physical role. Every ancestor's own selection must also be separate by family from its remaining roles and parents. The consumer rechecks the graph, schedule pin, product hashes, assignment and coverage. Use each `routes[i].model` only on `routes[i].pairs`. Bind the resulting feature rows to those exact physical identities before reindexing.

**Remaining scope.** Fitting a real stack requires fresh upstream models and references under each receiving complement. An inner ranker fitted for fold i cannot take a globally pooled table of five out-of-fold teacher predictions. The other four teachers may have trained on i. Generate its training features inside that complement, keeping i and any reserved selector out of every parent. Exclude each feature row's family again from the teacher producing that row. Refit the fixed final recipe on the authorized training population. Separately check feature-to-receiver joins, callback code, undisclosed teachers, reference lookups and aliases outside the frozen graph. Existing callers can bypass this new wrapper and ordinary ancestry verification alone still cannot certify these properties.
