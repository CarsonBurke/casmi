---
date: 2026-12-12
line: discovery
arm: atom-sibling-store
status: completed
result: 41453 and 41455. 237,364 local drawings, 825,570 extra slots on 56,176 FIT rows. 41457 GPU exact concatenation passed. Roster seed support inherited pooled query-mass coverage.
topics: architecture, inverse, forward-model
code: scripts/discovery/atom_sibling_build.py, scripts/discovery/atom_sibling_store.py
scratch: data/tmp/discovery_atom_sibling_store_20261212/
---

## 2026-12-12 · FIT generated-rival coordinate extension

Search atom-siblings, atom-segment and atom-two-store found [generated rivals](2026-12-12_discovery_atom-siblings.md), [paired reader](2026-12-12_discovery_atom-segment.md), [41424–35](2026-12-12_discovery_atom-two-store.md). Extend [native FIT graphs](../ideas/atom-ion-foundation.md) from 128 to 144 candidates per owner by appending the new local drawing dictionary after the immutable base with one shared null ID. Preserve old graph indices and support new exact K1 and K2 on identical mass conventions. No donor targets, assignments or held query data in this builder. Sibling selection itself is an input from the upstream experiment. Only new native graphs require topological construction. Signature binds FIT owner hash, graph dictionary, K1 and K2 pins and local graph pin. Keep all old columns immutable. Recover all old positions via owner × 144 + slot and rebase appended positions.

Predict no mismatched native positions, no invalid retained or lost endpoint and fewer than 500 MB new coordinate columns for 1,134,432 possible novel drawings. No forecast of learned effect. Require byte-equivalent existing endpoint/drawing arrays, all old physical IDs at remapped slots, every extra slot equal the source after rebasing and every new valid position addressable. Independently check deletion-based products for a sample of local drawings and extremes. Reuse measured 41424 fallback rate ~.62s per 413,000 W1 graphs at 4 CPUs. Fixture budget 8 CPU-s including imports, .65 GiB RSS vs .5 baseline, 2 GiB cap, 26s. Full build budget ~17 CPU-s at 4 CPUs vs ~8 CPU-s minimum for 1.1M drawings at measured three coordinate passes plus serialization, JIT and imports. Predict 1.65 GiB RSS with <.40 GiB read-only graph and .48 GiB new coordinates, ~.65 GiB interpreter, 3 GiB cap and 43s. GPU check 14 GPU-s and 13 CPU-s vs 2.5 GiB base upload, hashing, .2s new columns and <.1s index checks, plus import. Host 3 GiB cap and 1.7 GiB RSS, device 8 GiB cap vs ~2.5 GiB immutable base plus one combined copy, 37s guard.

### 41442 fixture and 41453 publication correction

41442 one-file fixture passed, .48 GiB anonymous. 41453 computed and checked all local coordinates, then failed during receipt publication because keyword bridges referred both to the count and the payload hash. No payload was missing. Separate bridge_count and bridges fields. Reseal only the unchanged two files (70836555c80ab9d358be1ee946129b8619963e8a009a8d10a65b361625a0f705, 8d52b776526fde950e22314b3c48d53cc6ae26360977ca372c12c5595eecb741) with the 41453 log statistics and record the original generator hash. Predict 4 CPU-s vs imports + 57 MB hashes, .62 GiB RSS, 2 GiB cap 21s guard. 41453 peak anon .60 GiB, 4s real. Initial GPU check budget unchanged.

### 41455 and 41457 sealed coordinates

[41451 native sibling graphs](../../data/tmp/discovery_atom_siblings_20261212/graphs.json) after de-duplication provide 237,364 extra drawings plus local sentinel. [41453, sealed 41455](../../data/tmp/discovery_atom_sibling_store_20261212/receipt.json) computed 2,395,539 bridges and 3,863,416 cyclic prefix rows, 747 shared templates with 38,756 addresses covering 7,962,171 unordered ring pairs. Maximum 92 atoms, 58 bridges, 57 cyclic edges, 14 classes, 472 unordered ring pairs. No topology override. Direct deletion on 26 native graphs recovered all 3,352 central bridge-pair products and 2,696 directed cyclic products at absolute error ≤.000136 Da. 56,751,784 payload bytes in [bridges](../../data/tmp/discovery_atom_sibling_store_20261212/bridges.npz) and [pairs](../../data/tmp/discovery_atom_sibling_store_20261212/pairs.npz). Publication 2.95 CPU-s, .88 GiB RSS, .47 GiB anonymous for the separate metadata-only command.

[41457 verification](../../scripts/discovery/atom_sibling_verify.py) deployed the [extension](../../scripts/discovery/atom_sibling_store.py) onto the immutable FIT inputs and checked every original and appended physical address, atom, bond, bridge and cyclic table against its rebased reference. All matched, including native endpoint order, plus 257 representative full graph gathers. 5,956,792 drawing IDs including shared zero, 825,570 appended offers, 56,176 owners with offers, total 70,902 × 144 slots. 2.459s loaded base and .247s appended, 3.364s to finish checks, 7.63 CPU-s and 1.80 GiB RSS, 1.05 anonymous. Peak device reserve 5.33 GiB including both axes simultaneously. Single shared 352 W sample with 41456 and 41458 cannot isolate the transfer.

Provenance qualification from review of [roster builder](../../src/casmi/roster/build.py) and [data registry](../data.md). No query identifiers, peaks or answers enter this adapter. The available seed/edit combinations in roster v2 were computed for the union of precursor windows over train, enveda, np, eval and test. Inherited support, and the reservoir index using global CSR position, can therefore reflect aggregate mass coverage. No fully inductive claim from this store. These geometry checks say nothing about the ranking value of generated rivals.
