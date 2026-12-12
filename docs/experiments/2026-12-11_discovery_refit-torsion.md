---
date: 2026-12-11
line: discovery
arm: refit-torsion
status: running
result: unknown
topics: inverse, eval-protocol, architecture, metric-key, shortcut-leakage, speed
code: src/casmi/inverse/invariant_torsion.py, scripts/discovery/refit_catalogue_torsion.py, tests/test_inverse_invariant_torsion.py
---

## 2026-12-11 · Atom-order-independent triangle torsions

[38002](2026-12-11_discovery_refit-catalogue.md) found 323 torsion changes and zero differences on other channels over 16,643 equal-identity pairs. Every one of those 323 shared a three-membered ring. The [registered deterministic feature reader](../../src/casmi/structure/pickled.py#L433) identifies the mechanism. Triangle closures start and end on the lowest numbered atom, so a different spelling can change their endpoint code. Records searches for torsion order, pickled and graph-order found no v2 correction for the [refit target bank](2026-12-11_discovery_refit-structure.md).

### Before fixtures and real proof

Use the same three non-torsion families. Retain all ordinary four-atom paths and their reversal symmetry. Count each triangle exactly once. Canonicalize its three endpoint choices by the lexicographically least torsion code tuple after path reversal. This picks the smallest atomic torsion code as the repeated endpoint and sorts the remaining two. Reconstruct the entire torsion channel for affected rows, so removing a ring bit never removes a colliding ordinary path. Check identity of the reconstructed original channel before applying the correction. Detect potential triangles by cached minimum ring size. Require parity with a path that checks all rows. Iterate only the existing as-drawn graph tensor arrays, no chemistry per real row, no corpus rebuild or new permanent cache. Reject unsupported, clipped or unproven cases. A distinct packed v2 contract is required on both sides of a new fit and retrieval. No mutation of v1 weights, inputs, signed scripts or cache. A contract must reject absent, mismatched or mixed feature versions.

Expect exactly zero v2 mismatches over all 16,643 equal as-drawn identities including 323 formerly differing rows, no changed non-torsion bits, no effect on simple paths and unchanged unequal-graph differences on the first three channels. Test all synthetic atom orders of an asymmetric triangle, symmetric, polycyclic and ordinary examples, plus a collision and deliberate invalid inputs. Check against the real RDKit v1 bits on synthetic fixtures and all physical targets under the approved TRAIN permit. The entire 88,940-owner TRAIN projection is an equality check. It does not expand any fitted model's authority. Query comparisons use the exact receiver ledger from 37973 only, preserving the 446 misses. No model grading, selection, private, reserved or non-TRAIN queries. Profile cached tensor projection and the compiled transformation separately, checking byte count and rows touched.

Fixture jobs through cpujob 1 CPU 2G 42s, expected 2–10 CPU-s (.0028 CPU-h) and .55 GiB RSS, floor .9 CPU-s/.20 GiB for compiled checks. Real verification through cpujob 1 CPU 4G 64s, forecast 3–18 CPU-s (.005 CPU-h), .65 GiB anonymous and 1.8 GiB RSS accounting for mapped graph pages. Floor 1.3 CPU-s and .3 GiB for approved measurements and source blocks per 38002, plus a linear pass over ~3M atoms and the immutable 103 MB output. Any additional run is bounded by the same budget. Keep the combined catalogue and correction line within .2 CPU-h and zero GPU.
