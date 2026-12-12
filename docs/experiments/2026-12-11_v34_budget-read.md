---
date: 2026-12-11
line: v34
arm: budget-read
status: completed
result: "159/845 owners in 16 merged families spanning folds. Purged held-fold RR changed −.003758 (16 arms), −.000750 (40). Seed reproduced, 0/118 simultaneous calls changed."
topics: eval-protocol, dev-panels, shortcut-leakage
---

## 2026-12-11: budget-read (v34)

The [historical selector](2026-12-11_posterior_selection.md) used 611 exact families. The [slate audit](2026-12-11_v34_slate-judge.md) found merged families crossing archived folds. The [leaderboard](2026-12-11_posterior_leaderboard.md) and [118-contrast initialization](2026-12-11_board_cumulative-screen.md) already report 581. Predict exact reproduction of the latter digest, nonzero cross-fold exposure but <.005 absolute movement of the pooled selector score after purging, and no change in simultaneous positive calls.

One parameter-free read via `python -m scripts.v34.budget_read`. Rebuild the pinned posterior menu and W1/v13 closure using all views before restricting to 607 members and 238 masked owners. Report split components, affected owners and exclusions. Replay the first 16 historical choices and apply the same full-score argmax to the 40 distinct outputs as a retrospective extension. Compare old versus merged leave-family-out, and archived folds versus keeping those same test folds and excluding their entire merged families from selection. No anchors or cleared arms in selection. Pool expected RR@25 with misses zero and .85/.15 class means. Recompute all 118 contrasts with the original 8,192-draw max-t procedure under each partition. Require the merged initialization hash. No fitting, journal mutation, independent holdout or transfer claim.

Job 36300 took 4.202 CPU-s, .917 GiB RSS. Minimum here one streamed archive verification and grade plus two family draw matrices (~2.3 billion multiply-adds), ~3 CPU-s, .45 GiB RSS for imports, slots and one study. Predict 4–10 CPU-s (.0028 CPU-h), .8 GiB RSS, zero GPU-s. cpujob priority 2, two CPUs, 2G cap, 28s limit including shared disk variance. No data outputs. If signed inputs are absent, synthetic fixtures only (.0006 CPU-h, floor .4 CPU-s/.15 GiB, estimate .3 GiB, 1G one CPU 12s).

### 2026-12-11 · Output correction

37099 passed the seed check but failed to serialize a NumPy integer before printing any results. Peak anon .40 GB, 4s wall. Cast the affected-block count to a Python integer. Repeat unchanged analysis under the same budget to obtain the report.

### 2026-12-11 · Development replay

Job 37106, [reader](../../scripts/v34/budget_read.py), 3.110 CPU-s, .540 GiB peak RSS, .40 GB anon, zero GPU. Projecting owner columns and reusing the signed slot ledger avoided the acquisition and full candidate tables. All five external grades matched. No new data files.

The W1 and original family links across 1,012 views collapse 50 of the 611 exact blocks into 20 components, leaving 581. These 20 contain 127 members and 43 masked owners. Sixteen components (119 members, 40 masked) cross historical folds. All five folds have relatives in the remaining selection set. Relative exclusion removes 232 owner appearances across five decisions (maximum 115), or 316 across the 611 old family decisions (maximum 78). Counts include repeated appearances across decisions. No scored owner was dropped.

| Full-score menu and held block | Original RR | Purged RR | Δ | Changed choice / changed RR, owners |
|---|---:|---:|---:|---:|
| Historical 16, family | .758213 | .758213 | 0 | 0 / 0 |
| Historical 16, fold | .753694 | .749936 | −.003758 | 210 / 52 |
| Retrospective 40, family | .758670 | .757970 | −.000700 | 1 / 1 |
| Retrospective 40, fold | .755294 | .754544 | −.000750 | 158 / 31 |

For 16 arms, no_mass remained every family choice. Fold purging moved 210 owners from no_mass to residual. For 40 arms, 158 held-fold owners switched from groups/support to repaired/formula, moving the comparison to fixed source_open (.754764) from +.000530 to −.000220. The sign is sensitive at this scale. Purging changes the selector's sample composition and size, so this difference cannot isolate bias.

The merged run exactly reproduced the 118-contrast initialization SHA256 `a53bf294887e9a25d3423dba816b63a4640891ad4e893e58187b5649c1d79e69`. Counterfactual 611 versus actual 581 family cutoffs were 3.461551 versus 3.439987 SE. Both yield zero positive and 12 negative simultaneous calls, none changed. The journal already used the closure. The selector replay is separate. All 845 owners contributed to the original menu evaluation, leaving zero untouched families here. This read cannot undo earlier design or fitting exposure and supplies no independent validation.
