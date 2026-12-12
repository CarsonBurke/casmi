---
date: 2026-12-12
line: discovery
arm: cleavage-context
status: completed
result: "38913–14. Rooted radius 1 and 2 at each endpoint reduce full cut aliases from 14,662 to 244 on supplied formulas and 2,539 to 67 historical. Fixed joint RR loss .00143 and .00651 vs .01259 and .06025 if considering observed cuts alone."
topics: inverse, architecture, dev-panels
code: scripts/discovery/cleavage_context.py, tests/test_discovery_cleavage_context.py
---

## 2026-12-12 · What would context at the two cut endpoints buy?

Records search for rel-collision found [38579](2026-12-12_discovery_rel-collision.md), only one full alias using rooted sites at every position. [38882–83](2026-12-12_discovery_cleavage-alias.md) instead found 14,662 full directed cut witnesses on supplied composition and 2,539 historical, with .0845 and .2413 strict-order RR@25 losses at fixed transfer offsets even in the best case. Restrict to those same owner and rival pairs and compare observed-cut collisions separately. Preserve the prior side code, observed channel and exact assignment conditions. Add (1) the four raw bytes at a root, (2) its immediate neighbors as a typed bond and element multiset or full neighbor descriptor, (3) actual emitted rooted codes at radius one, one and two, then one to three. Last compare adding all-site emitted codes. Check whether remaining witnesses include any contracted graphs. No GPU, new training, score adjustments or physical stores. Give the same fixed-offset bound on supplied and exposed historical only. Counts measure recoverable identities in principle.

Prediction before running. Rooted one and two at both endpoints reduce full witnesses at least 60% in both corpora, leaving over .005 recoverable strict-order RR at joint on supplied and .015 historical relative to access to the entire graph. The difference between the full descriptor of direct neighbors and emitted radius one should be <.001 on supplied. Expect more than half the remaining historical aliases on uncontracted graphs, suggesting long-range structure. A failed separation would call for all-site context and evidence from cuts within rings.

CPU tests via cpujob two CPUs 3 GiB 32s, forecast 5–9 CPU-s (.0025 CPU-h) and 1.1 GiB peak RSS vs ~3s and .5 GiB imports. Then both roles by cpujob each two CPUs 4 GiB 41s, estimated 11–17 CPU-s (.0048 CPU-h), 2.7 GiB peak RSS with 1.0 anonymous vs earlier 6s for checks, signatures and matching, .75 GiB plus roughly 65 MiB for active endpoints and code tables. Restrict to the previous positive witnesses, evaluate each active drawing once, preserve compartment identities and verify original class hashes before reading the labels in context. Profile first full role per operation.

### 2026-12-12 · 38909 and 38913–14

Seven fixtures passed in 4.04s and .51 GiB anonymous. The same two witness hashes as 38882–83 held before any extension. Compressing all endpoint descriptors into the existing side comparator's 23 injective bits left all statuses intact. Script 0120b84d.

| Evidence added to each endpoint | Supplied full pairs | Historical full pairs | Supplied joint RR lost | Historical joint RR lost |
|---|---:|---:|---:|---:|
| Nothing | 14,662 | 2,539 | .06383 | .11606 |
| Raw root | 14,662 | 2,539 | .06383 | .11606 |
| Neighbor elements and bond types | 7,483 | 1,741 | .04054 | .09282 |
| Neighbor full descriptors and bonds | 2,247 | 433 | .01483 | .03274 |
| Emitted radius 1 | 2,248 | 433 | .01483 | .03274 |
| Emitted radii 1–2 | 244 | 67 | .00143 | .00651 |
| Emitted radii 1–3 | 69 | 17 | .00018 | .00140 |
| Radii 1–2 plus all-site tuple counts | 1 | 5 | .00000 | .00102 |

Radii 1–2 leave 177 affected supplied owners, zero contracted pairs, and 51 historical owners, four contracted or degree-limited pairs, 18 masked pairs. Transfer losses .00213 and .01323. The forecast underpredicted separation. All-site availability would buy less than .005 on supplied and .015 historical in this setting. The unobserved cuts matter. Ignoring the unobserved cuts, the same radii 1–2 leave 4,937 supplied and 1,901 historical aliases. The resulting joint loss rises to .01259 and .06025, transfer .01911 and .13047. A useful priority is therefore learning presence and absence in context. These bounds do not indicate how many of the newly distinguishable choices the data can teach. See [context grade](2026-12-12_discovery_context-grade.md).

The supplied role cost 8.98 CPU-s, 2.64 GiB RSS with .86 GiB sampled anonymous. Historical 9.29 CPU-s, 2.40 GiB with 1.05 GiB anonymous. Receiver baseline assembly and comparison .65s, typed bonds .25s, producing rooted codes and the radius-one comparison .15s, each subsequent radius .043s.
