---
date: 2026-12-12
line: discovery
arm: atom-bridge-store
status: completed
result: 41382 and 41390. Native endpoints for 55,175,024 FIT bridges, 6,477,520 W1 and 103,458,614 combined production. 41396 GPU checks passed, max relative mass error 1.13e−7. One W1 graph had three cyclic edges lacking ring flags.
topics: architecture, inverse, forward-model
code: scripts/discovery/atom_bridge_build.py, scripts/discovery/atom_bridge_store.py
scratch: data/tmp/discovery_atom_bridge_20261212/
---

## 2026-12-12 · Bind exact uncharged side masses to native atom attention

Records find bridge attention and atom endpoints found no direct match. Search 41331 found the production-only [supplement](2026-12-12_discovery_atom-deployment.md), separate from [41207](2026-12-12_discovery_atom-context-store.md). [41316](2026-12-12_discovery_masked-partners.md) learned statistical associations across severed components. This [adapter](../ideas/atom-ion-foundation.md) supplies physical observation coordinates. No spectra, labels or ion matching. For each non-ring bond use the native undirected endpoints u,v and compute the mass of both components including attached H. Shift neither side by proton, electron, adduct nor H transfer. Retain complete parent atom mass separately. Accumulate in FP64, then round all three independently to FP32, preserving the small complement. Require exactly one entry per graph bridge and verify uncontracted local endpoints.

Reuse FIT 39793 signed cuts and whole inventories in raw 41207 order. Their restored slot digests agree exactly. In the separate B4 deployment extension, reuse the signed deployment coordinates where available and only append missing physical accessions. Catalogue holds in evaluation use their own role's signed raw drawings. W1 ordered literal graphs retain all positions. When an exact inventory is absent, find every side by one rooted traversal and subtree sum per graph. Verify a representative sample independently by edge deletion and atom inventory. No per-spectrum incidence, target assignment or learned model enters this table.

Predict all 55,175,024 FIT cuts recoverable without adjusted endpoint numbering, 597,505,664 bytes compact payload. B4 about 440 MB. CPU fixtures 5 CPU-s, .7 GiB RSS vs .45 imports, 2 GiB cap 33s. Profile signed FIT prefix 131,072 drawings and native W1 prefix, ~10 CPU-s, 1.4 GiB RSS and .7 anonymous vs two signed input passes and ~.45 interpreter. 4 GiB cap 38s. Full role builds ~19 CPU-s, 3.4 GiB mapped RSS and .9 anonymous vs ~4s hashing and packing, 4 GiB cap 51s. B4 separate ~16 CPU-s, 3.7 GiB mapped and 1.1 anonymous vs .6 GiB compressed inputs and interpreter, 5 GiB cap 54s. Independent loader check with all roles and combined extension ~8 GPU-s, ~10 CPU-s, 1.7 GiB RSS and .9 anonymous, 3G host 4G device 31s. Minimum one verification plus transfer of each requested payload, few reductions. No spectrum grade.

### 2026-12-12 · Resolve endpoint orientation before packing

41376 failed closed on the first native endpoint check. [39793](2026-12-12_discovery_fit-routes-bridge.md) stores the side excluding atom zero first in ion_bridge_graph._finish, reversing some native edges. Verify equality as unordered edges and equal order, complement the inventory when the stored direction differs, then require bitwise equality to the independent tree over the full profile. Same profile budget.

### 2026-12-12 · W1 ring indicators

41378 FIT 798,138 cuts now exactly match independent traversal, including FP32 side and parent masses. W1 prefix encountered a non-tree unmarked edge. Identify and inspect the exact native components before deciding whether a topological bridge and a non-ring edge differ in W1. W1-only profile 6 CPU-s and .8 GiB RSS, 2 GiB cap 24s.

### 2026-12-12 · Resolve topological cycles

41379 isolates W1 drawing 56,005. Edge 14–15 has no stored ring flag yet vertices connect via 14–9–8–3–34–33–15. This explicit native cycle invalidates equating absence of ring flags with a bridge. Use lowlinks on every raw graph, override inconsistent inventories, and count overrides. No change to graph fields or original signed chemistry. Retest the FIT vs independent exact inventory prefix and W1 graph with this implementation. Additional analytical cost two edge traversals per graph, 150MB peak extra scratch. Profile same budget, full 31 CPU-s and ~1.2 GiB anonymous vs .7 GiB interpreter and outputs, 4 GiB cap 56s guard.

### 2026-12-12 · Profile and literal source audit

41381 verified raw native bridge traversal against all 798,138 FIT K1 profile edges. One W1 mismatch among first 131,072 drawings affected three ring flags. Profile 6 CPU-s, 1.00 GiB RSS and .51 anonymous. Verify all W1 mismatches by the literal name axis against drawn graph and inverse molgraph provenance. Count distinct owner slots and compare every atom word and bond code on affected graphs to their original literal sources before drawing conclusions about v13 exposure. 8 CPU-s / 1.2 GiB RSS (.7 anonymous) vs .45 imports and one 110 MB graph pass, 3 GiB cap 36s guard. No access to archived scores or labels.

### 2026-12-12 · 41382/83 output and W1 audit

41382 recovered 55,175,024 FIT, 1,702,779 history, 1,880,617 prospective and 6,477,520 W1 bridges, maximum 82/95/94/78. Exact native endpoint order. 11.96 CPU-s, 3.59 GiB RSS, 1.09 anonymous. All FIT, history and prospective graph topology agreed with the non-ring indicators. [41383](../../scripts/discovery/atom_bridge_flags.py) verified only W1 graph ID 56,005 (owner row 561, one position) differed on three cyclic edges 8–9, 14–15 and 15–33 lacking ring flags. Every atom and bond word of this graph equals the original cached row 110629069 (index part 000110613295.parquet dated November 29). Zero discrepancies from the 6,504 inverse fallback rows or the eight fresh fills. The GNN retains these edges and their single-bond indicators. This table excludes all three as nonbridges. These checks do not determine which labels or final predictions could be affected. Audit 4.11 CPU-s, 1.40 GiB RSS, .85 anonymous.

Use [B4 coordinates](2026-12-12_discovery_deployment-menu.md) only for the production training suffix. Reconstitute original graph lookup from the old menu SID column and first 128 columns of the 41331 physical graph index. Ignore its last column. Authenticate physical mapping and labels-free source only. Any remaining new graphs use the native subtree fallback, without access to their proposal or truth status. Earlier budget applies.

### 2026-12-12 · Final signed read

[41390](../../data/tmp/discovery_atom_bridge_20261212/deployment/receipt.json) 4,092,291 additional drawings, 4,086,538 with old B4 inventories, 5,753 computed directly. 48,283,590 extra bridges (max 107) and no non-ring discrepancy against lowlinks. 10.95 CPU-s, 3.65 GiB RSS and 1.05 anonymous. 41395 two fixtures passed, .51 GiB anonymous. 41396 [exhaustive GPU readback](../../scripts/discovery/atom_bridge_verify.py) passed device shapes, every endpoint range, non-self bonds, all per-graph capacities and mass conservation. Maximum relative deviation 1.127e−7 for independently rounded FP32 components. 5.25 CPU-s, 1.56 GiB RSS, .88 anonymous and 1.51 GiB allocator reserve. A single 496 W sample during 41394 and 41396 cannot measure power of staging alone. FIT .2815s, combined production .4348s to stage in this process. [Loader and pins](../../scripts/discovery/atom_bridge_store.py), [FIT](../../data/tmp/discovery_atom_bridge_20261212/fit/receipt.json), [history](../../data/tmp/discovery_atom_bridge_20261212/history/receipt.json), [prospective](../../data/tmp/discovery_atom_bridge_20261212/prospective/receipt.json), [W1](../../data/tmp/discovery_atom_bridge_20261212/w1/receipt.json). 1,219,286,943 bytes including the production-only extension. Endpoint learning is assessed [separately](2026-12-12_discovery_atom-endpoint.md).
