---
date: 2026-11-21
line: kaggle
arm: channel-transfer-probes-design-and-power-cpu-only
status: completed
result: probe design: one-sided MDE80 .03-.05 so only strong disagreement decisive; offline no_lit pub -.013, no_ana pub -.002 (np -.032); analogs help non-member truths (np non-member -.105 if removed), popularity helps members
topics: eval-protocol, popularity, analogs
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24627 at b2b89c7b
---
### 2026-11-21 · kaggle: channel-transfer probes, design and power (lead's request) · CPU only, nothing submitted

`scripts/kaggle/ablation_power.py` pairs rival-ranker's stage-2 refits without one feature group (`w1_drop`, per-query
on the 2,750 eval queries) against the served boosters, using `lb_power`'s paired model. Outputs are in
`data/tmp/kaggle_20261121/ablation_power/`.

| arm (vs .510 stage 2) | pub Δ | np Δ | native-judge Δ | board SD (pub/np) | registered board D |
|---|---|---|---|---|---|
| no_lit (popularity, membership kept) | −.013 | −.025 | −.003 | .013/.014 | −.006 [−.033, +.019] |
| no_ana (analog features; library kept) | −.002 | −.032 | +.016 | .017/.020 | −.004 [−.040, +.030] |
| no_ana gated by library sim < .6 | −.004 | −.014 | +.020 | .013/.015 | (not proposed) |
| no_member (control) | +.001 | +.007 | +.005 | .006/.008 | (not proposed) |
| no c2 + inserts (= W1) | −.053 | −.065 | −.037 | .018/.016 | board already read: −.026 |
| no inserts (= .498) | −.012 | −.001 | −.006 | .009/.003 | board already read: −.012 |

- The runtime C1 rule (best candidate library similarity ≥ τ) is weak: at τ .6, recall .75, precision .13, firing on
  37% of queries.
- Decision rule: removing the channel at D ≥ +.02 drops it; |D| < .02 is inconclusive; D ≤ −.02 means it transfers.
  One-sided MDE80 is .03-.05, so only a strong disagreement with offline is decisive.

**By stratum (lead's rule d119b47; `strata.csv`).** Eval Δ against .510's stage 2, 90% interval. The truth's NP
membership comes from its row in the frozen eval lists: not_member n = 1,553, np_member n = 1,058, and 139 truths on
no list. The reads are rival-ranker's per-ik14-row expected RR, neither best-of-spellings nor one-representative. No
NP-series QTOF read exists for these refits.

| arm | pub member | pub non-member | np member | np non-member | e180 (non-member) |
|---|---|---|---|---|---|
| no_lit | −.025 [−.034, −.016] | +.005 [−.005, +.014] | −.041 [−.060, −.023] | +.002 [−.028, +.032] | −.018 [−.025, −.010] |
| no_ana | +.013 [+.002, +.023] | −.028 [−.043, −.013] | +.014 [−.010, +.039] | −.105 [−.153, −.058] | −.005 [−.013, +.004] |
| no_member | +.001 [−.003, +.005] | +.001 [−.004, +.006] | −.000 [−.012, +.012] | +.018 [+.002, +.033] | +.000 |
| no c2 + inserts | −.019 | −.123 | −.044 | −.098 | −.163 |
| no inserts | +.002 | −.040 | .000 | −.002 | −.142 |

- Analog features help non-member truths and cost NP-member truths. Popularity helps member truths and does nothing
  for non-members. So each of the two board reads (a) and (b) nets two opposite strata, weighted by the board's
  member share, which np_head .390 puts high.
- On a member-heavy board, (a) is expected to read near zero or positive, and (b) negative.

