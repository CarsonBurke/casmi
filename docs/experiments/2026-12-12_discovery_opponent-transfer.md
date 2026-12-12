---
date: 2026-12-12
line: discovery
arm: opponent-transfer
status: running
result: unknown
topics: training-recipe, neural-ranker, dev-panels
code: scripts/discovery/opponent_pairs.py
scratch: data/tmp/discovery_opponent_20261212/
---

## 2026-12-12: opponent-transfer (discovery)

### 2026-12-12 · Rival identification without answers

Search opponent and [rival inventory](../reports/rival-inventory-2026-12-12.md) found no unordered opponent-distribution assay. [41513–40](2026-12-12_discovery_head-contest.md) recorded 1,499 exposed top-15 graph/peak comparisons. [41535](2026-12-12_discovery_atom-contest.md) and [41654](2026-12-12_discovery_atom-orbit.md) found weak transfer. [41899](2026-12-12_discovery_guided-joint.md) offers a wider source mix and a future response to a measured mismatch. [39785](../../scripts/discovery/fit_routes_menu.py) is the only large, current FIT source here. No legacy training, protected roles, answer arrays, fitted production policy or GPU work.

Predict first vs second eligible, same-composition pair origin (FIT vs exposed incumbent) is identifiable at >.70 ROC AUC without scores, labels, orientation, rank, or membership fields, using structural overlap and symmetric observed fragment contrasts alone. Predict weaker identification on both-member W1 and strongest on mixed-origin. More stringently, pair the exposed W1 and [40569](../../scripts/discovery/atom_contest_data.py) database menus for the exact same owners and spectra, with grouped folds and a paired decision. Predict v13 is closer in bridge-mass overlap by >.05 but harder to identify (<.70). Repeat on first available same-formula rival anywhere through 15 and report availability. Acquisition controls include scan/peak counts, precursor, polarity, CE and strong peaks. No labels for answer presence or outcome. Test if the difference persists after matching on acquisitions. Use within-owner sampling, held owner folds and descriptive uncertainty. Distinguish discriminating acquisition style from a shift in plausible rivals. No generalization claim across distinct chemistry from this source-discrimination task.

Use existing signed K1 evidence columns only on exposed v13. For 39785 and 40569/70 compute the identical contrasts against the fixed leader over all 128 physical candidates, using cached atom codes and K1 graph sides. Deduct no weights for same mass reactions with differing endpoint chemistry. Test predeclared alternative nominations against a **frozen** FIT vs v13 discriminator and paired contrasts. Earliest same-formula rival, closest by joint atom/bridge overlap, strongest shared ion current, greatest shared current with different explanations, and low combined structural and spectral distance with a mild log-rank penalty. A candidate that fools an audit classifier has no demonstrated label benefit. Never carry any parameters fitted on v13 or diagnostic/exposed inputs into training.

Profile real 40569 history first, include older head-contest implementation equivalence on a few fixed rows. 2 CPU 3G 65s .012 CPU-h, 1.6 GiB RSS .92 anon vs .55 imports, small input maps, compiler and sparse per-owner writes. CPU fixtures 2 CPUs 3G 39s .003 CPU-h ~1 GiB RSS vs .55 imports. Then projected FIT population (one in eight rows by fixed owner hash) plus prospective, and small diagnostic comparison, ≤.05 CPU-h, 0 GPU-s. Anticipated minimum one sequential hash of signed FIT columns ~2.5 GiB, ~1.1M contests × 60 binary-search probes, resident matched features ~45 MiB plus memory maps and imports. Estimate 3.9 GiB RSS/1.25 anon. Budget after profile.
