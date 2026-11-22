---
date: 2026-11-21
line: kaggle
arm: c2-transfers-on-this-board-no-kaggle-action
status: completed
result: c2 transfers on the board: W1 .484 -> +c2 fusion .498 -> +inserts .510 (+.026), offline pub +.053; transfer factor k ~.3-.5 (.49 at pub), board SD .009-.023 per step; no_lit and no_ana probes declined
topics: kaggle-serving, prior-shift, eval-protocol
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24742 at b2b89c7b
---
### 2026-11-21 · kaggle: c2 transfers on this board (the incumbent chain read as a paired ablation) · no Kaggle action

The lead declined the no_lit and no_ana probes (both expected |D| ≤ .006 with 90% intervals near ±.035, each costing
a slot and about 7 T4-hours). The only revisit condition is the bundle landing below .510; the probe then would be one
no_ana run on the new stack. The (c) arm needs no submission because the board already holds it. The incumbent
chain W1 → +c2 fusion (weight 2) → +c2 inserts was submitted as 56972319 .484 → 58492694 .498 → 58583159 .510. Offline
reads come from `ablation_power.py` (`arms.csv`), as .510 minus the arm, against the exact .510 replay.

| step | board Δ | offline Δ: pub / np / e180 | eval-uniform | posterior mix (e180 .14, pub .43, np .43) | k at pub / posterior / eval-uniform | board SD of the step |
|---|---|---|---|---|---|---|
| c2 fusion + inserts (W1 → .510) | +.026 | +.053 / +.065 / +.156 | +.091 | +.072 | .49 / .36 / .28 | .018 (pub) – .023 |
| inserts alone (.498 → .510) | +.012 | +.012 / +.001 / +.135 | +.056 | +.024 | 1.0 / .49 / .21 | .009 (pub) – .018 |
| fusion alone (.484 → .498) | +.014 | +.041 / +.064 / +.020 | +.035 | +.048 | .34 / .29 / .40 | — |

- **Result: c2 transfers on this board.** Both steps moved the public score in the offline direction, and together
  they move +.026. As a transfer factor this is k ≈ .3–.5 depending on the mix the offline read is weighted to (k ≈ .5
  at pub). That sits between `lb_power`'s near-incumbent k (.23 ± .16) and its all-arm k (.72).
- Each step is one board draw, with paired SD .009–.023, so k's own uncertainty is wide (about ±.25 on the combined
  step). What is settled is the sign and rough size: c2 is not a dev-only gain. Lines should stop treating its
  transfer as open.
- The insert step reads k ≈ 1 against pub but ≈ .2 against eval-uniform: its offline gain is almost all e180 C3, which
  the board carries at about .14. So the board's response to inserts is consistent with a small e180-like share, not
  with inserts helping pub truths.
- Use in predictions: c2-family changes at k ≈ .3–.5; other near-incumbent changes at k = .23 ± .16.

**Addendum to the v5 pre-registration** (added 21:37 UTC, before any v5 score exists; the registered point and interval
are unchanged). Through c2's k (.36 posterior, .49 pub), the release-harness offline +.023 gives +.008 to +.011,
public .518–.521. With those two bases added, the median of six is .5175. It is inside the registered .49–.55 and
does not move the registered point of .516.

