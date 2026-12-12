---
date: 2026-12-11
line: board
arm: panel-grade
status: running
result: unknown
topics: eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/panel_grade.py, tests/test_discovery_panel_grade.py
---

## 2026-12-11: panel-grade (board)

### 2026-12-11 · Before synthetic tests

Can a private, pure grader implement the [prospective plan](../reports/prospective-refit-2026-12-11.md)
without silently conditioning on hits or supported slates? Records search for prospective-refit,
panel-feasibility, panel-grade, paired-bootstrap and slate-judge found [37422](2026-12-11_board_panel-feasibility.md),
the [training-only allowlist](2026-12-11_board_panel-allowlist.md) and the earlier
[family intervals](2026-12-11_v34_slate-judge.md). No existing prospective grade was located.
The earlier global family bootstrap and the new fixed within-stratum sample sizes differ.

Use synthetic arrays only. The blind issue and a separate private mapping must agree on every
opaque ID and acquisition count. Require exactly one owner per family, 2,338 members and 262
natural absences, 36,094 scans. On a common complete menu grade the four vectors with
`casmi.metric.grouped_rr(keys=...)`, retaining empty slates and missing targets at zero.
Predict .02 RR for a two-way tie starting at position 25 and exactly zero paired improvement
for identical orders and ties or empty bags. Report all denominators, fallback and paired losses.
In each stratum order by family, sample its original size uniformly with replacement 8,192 times
using PCG64(0) on members then absences. Reuse each draw for both priors and both mixtures,
mixing absence means at .15 and .39. Use linear percentile endpoints .025 and .975. The joint
criterion requires all four lower endpoints strictly above zero. Predict invariance to independent
permutations of private rows and whole issued bags. An unchanged or losing comparison must block
the conjunction even if the other prior wins.

No historical, private or reserve inputs, no model, training, real scoring, publication or promotion.
Synthetic cpujob only, 1 CPU, 2G, 24s, zero GPU. Minimum about .7 CPU-s and .15 GiB imports plus
one linear pass through the fixture and 21.3 million paired family draws per complete test.
Forecast 1–6 CPU-s (≤.0017 CPU-h) and .7 GiB RSS. Stream draw blocks to avoid panel-sized
resampling matrices. The tests write no persistent data.
