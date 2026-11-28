---
date: 2026-11-28
line: ranker-union
arm: incumbent-plus
status: planned
result: unknown
topics: ranker-gbdt, shortlist, forward-model, retrieval-recall, shortcut-leakage, eval-protocol
parent: 2026-11-28_ranker-union_incumbent-shelf-replay.md
scratch: data/tmp/ranker_union_20261128/incumbent-plus/
---

## 2026-11-28: incumbent-plus (ranker-union)

Extend the historical Stage2-v5.3 capped-prior input shelf with issued
V7 candidates, then fit the exact historical LightGBM recipe on its
original five family folds. Preserve the incumbent's RAG, writer,
and capped PubChem features on witnessed old drawings. Add Physics
v5, V7 likelihood/rank, blind formula posterior and source flags.
Reuse exact stored scores only when their query and drawing match.
Unavailable engine evidence stays missing. Recompute query-relative
features against the issued slate. Give the model only label-free
candidate context. The W1 truth supplies the training target and
catalogue C3 veto prescribed by the evaluation. Preserve independently
issued generated rows. H2 stays sealed.

Freeze three comparisons before fitting. The verified archive is the
primary control, with plain .63792 and chemistry-weighted .80782 on
the 1,713 W1 donor-disjoint qids. The old shelf with the additional
channels measures covered-row ranking. The extended shelf with the
same channels measures the full intervention. Break the paired gain
into newly proposed truth, lost truth, and ranking where both shelves
contain truth. Report MRR@25 by evidence class, the .16/.45/.39
class weights, and the approved chemistry weights. Use 5,000 paired
family resamples. Use the same stock-source control on H1 and NP500
using a predictor fit on all historical W1 training folds. Keep the
two release artifacts separate from the W1 OOF diagnostic.

Predict the full intervention gains .003–.012 plain W1 MRR and
.004–.018 chemistry-weighted MRR, predominantly C2. The added
V7 lanes retain only three truth keys absent from the historical
incumbent shelf within the already scored append menus, so most
gain must come from ordering or better coverage of old candidates.
Predict at most .004 W1 loss from shifted normalization or missing
old channels. We expect a larger H1 proposal contribution than W1.
NP500 same-slate improvement is uncertain given the native guard.

Produce the raw Physics arm on the exact same assignments. Use the
NP500 candidate-null measurement to choose whether to carry the null
feature through both W1 training and external inference. An NP500-only
offset is a diagnostic and cannot stand in for matched training. Read
the official raw SwapGuard permutation with cap .090, fixed-drawing
rho with cap .12, and the shuffled-spectrum control before any
release recommendation. Source flags have the same gates as scores.

The verified fit processed 853,685 historical rows and 119 fields
in 907.67 CPU-s and saw 6.10 GiB anonymous. The blind W1 append
contains 244,542 rows, of which 50,114 share old metric keys. For
the signed shelf build expect 15–120 CPU-s from two acquisition/feature
scans and exact drawing joins (10 CPU-s and 1.0 GiB floor), 2–4 GiB
anonymous, four CPUs, 5.5 GiB host and 160 wall seconds. Each
five-fold fit needs at least five scans of roughly one million rows,
and should stay within 850–1300 CPU-s including the native compiled
tree loop, 6–7.8 GiB anonymous, four CPUs, 9 GiB host and 410 wall
seconds. Queue each arm via cpujob. Confirm final declarations once
the feature matrix width and expected old/new coverage are sealed.
No GPU work for the W1 fit. Record separate costs for missing held
score issuance before submission. This experiment runs alongside
the independent V4-wide set ranker work.

[Exact incumbent replay and component reads](2026-11-28_ranker-union_incumbent-shelf-replay.md).
