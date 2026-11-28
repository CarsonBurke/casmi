---
idea: antisymmetric-pair-arbitrator
title: Antisymmetric pairwise arbitrator between finalists
status: building
since: 2026-11-27
pitch: judge two same-formula finalists jointly on what differs between them, the atoms unique to each against the peaks neither cut tree explains, a pair interaction that no pointwise scorer can express
topics: neural-ranker, architecture, shortcut-leakage
---

# Antisymmetric pairwise arbitrator between finalists

## Claim

The shortlist losses concentrate in the top 5. In the frozen-frontier autopsy, all four heads missed the top 5 on
120 shared queries, and 117 of them had a same-formula consensus blocker ([record](../experiments/2026-11-26_codex-frontier-autopsy_frozen-frontier.md),
NP500 29/29, W1 55/57, H1 33/34). A pointwise scorer compares each candidate with the spectrum separately. The
question that decides those queries is which of two finalists the spectrum prefers, and the answer lives in their
difference: the atoms and neighbourhoods unique to each, read against the peaks one explains and the other does not.
A pairwise head reads exactly that, with cross-attention between the pair's difference masks and the spectrum's
unexplained and differential peaks. It expresses interactions a pointwise score f(i) - f(j) cannot.

Antisymmetry, A(i, j, S) = -A(j, i, S), makes the pair's order irrelevant, but it does not by itself exclude a
structure prior: f(i) - f(j) is antisymmetric for any pointwise prior f. Keeping the prior out takes the spectrum
gating the difference, e.g. A built from terms that vanish when S is replaced by an uninformative spectrum, checked
by the table-permutation gate.

## Attempts

### 2026-11-27: IsoDiff (codex worker cf589904, `.worktrees/e2e-v10-4`)

Assigned; nothing committed. The work now continues as SpecWorld module 3 (ComplexJudge).

Failure locus: pending

### 2026-11-27: ComplexJudge v1 IsoDiff head (codex worker 3c2ff9b2, 22f59711, mlq 28030/28044)

Exact antisymmetry `A = -A^T` and Top-16 WL subgraph-diff cross-attention ran cleanly at `9.43 ms` CUDA and held
`table_perm = .0649`, lifting overall `ComplexJudge` over frozen `physics-v1` on all three panels (`NP500 .3163 ->
.3206`, `W1 .0631 -> .0658`, `H1 .0487 -> .0533`), but `IsoDiff` itself stayed dormant (`median_max_isodiff .004-.011`
vs Stage-A span `1.88-4.07`; `isodiff_delta` ~`0.0000`, [record](../experiments/2026-11-27_specworld_judge-v1.md)).

Failure locus: objective (no direct auxiliary pairwise ranking loss on `diff_matrix`, plus frozen weak `physics-v1`
inputs starved the pairwise residual gradient)
