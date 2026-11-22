---
date: 2026-11-12
line: legacy
arm: november-7-polars-clearing-guard-source-transition-without-a
status: legacy
result: PoE annotation-clearing guard rewritten columnwise in Polars: same semantics (24 old-vs-new tests pass), scratch drops from N x F Float64 copies to O(N); no speed or RSS benchmark run
topics: speed, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7758 at b2b89c7b
---
### November 7: Polars clearing guard — source transition without a new experiment

After both v3_add jobs completed and no CASMI fit remained active, replace only the annotation-
clearing safety check with columnwise Polars comparisons. It preserves the old check's semantics
while avoiding whole N×F Float64 NumPy copies of as-is/cleared features and their N×F difference
matrix. Scratch now scales with one column pair, O(N); feature construction, optimizer/readout
arithmetic and CLI are unchanged. Normalized AST comparison found no other
change apart from the helper and guard call. This is not a claim that all PoE NumPy work was removed.

The pre-transition source is archived as
`data/tmp/refactor_20261106/source_snapshots/poe_pre_polars_guard.py`, SHA256
`0a6ea67ca4150940a5f789c5aa9b0e5aa7beb03764b04a352213edbc86d13b55`, verified against the
completed v3_add_full binding. New source SHA256:
`1431b199720c04ca8ac7aa0769e154731d3d42bcaee9e148c590d1ad117c5f9d`.
Twenty-four old-versus-new guard semantic tests passed in 3.55 s; Ruff and independent review
passed. No peak-RSS or speed benchmark, heavy job or new experimental fit was run for this change.
Transition receipt: `data/tmp/refactor_20261106/source_snapshots/poe_polars_guard_transition.json`.
Future unstarted fits bind the new source; completed arm files retain their actual earlier
source hashes and results. No queue setting changed; all pending jobs stay priority 0.

