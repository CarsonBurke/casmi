---
date: 2026-11-22
line: omni-scale
arm: the-red-team-s-cheap-checks-multi-domain-units
status: unknown
result: unknown
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
---
### 2026-11-22 · omni-scale: the red team's cheap checks, multi-domain units and R's share of the ranking · CPU only
Script: data/tmp/omniscale_20261121/audit/routes.py; output routes.json.

- **Units with more than one domain (kmine).** A member's modal domain is the most common domain of its spectra; 5.4% of members' spectra span two domains.
  - Of 51,152 groups with two or more members, 51.6% have members of two or more modal domains. They hold 54.1% of members.
  - m1's units draw 6 members, and the unit share equals the group share to four decimals. So nearly every multi-domain group has six or fewer members and is drawn whole.
  - So about half of training units carry a domain contrast inside the unit. There, donor centring does not cancel a domain × candidate interaction, and the shortcut is trainable.
- **R's contribution (W1, fp16; top1 by score against score − r_cell, 90% paired query bootstrap).**

  | cell | n | m1 top1 / without R | m1 R gain | kin2 top1 / without R | kin2 R gain |
  |---|---|---|---|---|---|
  | e180/C2 | 517 | .652 / .592 | +.060 [+.029, +.091] | .665 / .604 | +.062 [+.033, +.089] |
  | e180/C3 | 111 | .604 / .531 | +.072 [+.009, +.144] | .622 / .549 | +.072 [−.009, +.153] |
  | np/C2 | 113 | .159 / .159 | +.000 [−.044, +.053] | .186 / .159 | +.026 [−.035, +.089] |
  | np/C3 | 95 | .084 / .074 | +.011 [−.042, +.053] | .179 / .095 | **+.084 [+.021, +.147]** |
  | pub/C2/orbitrap | 403 | .233 / .199 | +.035 [+.005, +.065] | .211 / .191 | +.020 [−.010, +.047] |
  | pub/C2/qtof | 332 | .184 / .145 | +.039 [+.009, +.069] | .145 / .127 | +.018 [−.012, +.048] |
  | pub/C3/orbitrap | 216 | .232 / .204 | +.028 [−.009, +.065] | .227 / .222 | +.005 [−.042, +.046] |
  | pub/C3/qtof | 192 | .214 / .146 | +.068 [+.021, +.115] | .219 / .130 | +.088 [+.047, +.125] |

  (48 queries have no cell label and are left out.)
  - **m1's np/C3 loss is mostly in R.** m1 trails kin2 by −.095 top1 on np/C3. Without R the gap is −.021, so about −.07 of it is R's term: kin2's R adds +.084 there and m1's +.011. On pub, m1's R adds as much as kin2's or more.
  - This is observational: score − r_cell is not what a network trained without R would score.
- **R's candidate-only part** (c's mean r_cell under other W1 queries listing it, queries where c is the truth left out). Truth-vs-decoy AUC is .57–.62 on np for both models, .18–.27 on e180 and .30–.56 on pub.
  - Only 4–83 queries per cell have a value, and only 6–19% of decoys. So it is not measured well.
  - Where it is, it does not separate m1 from kin2. The own-query r_cell AUC is .85–.99 everywhere.
  - The gauge's 1.79 nat² spread is not shown to be a candidate-only reordering on W1. Its truth-favouring part in training includes each member's own r(i, c_i).
- **The R swap (lead), registered before the read.** Swap score = m1's score − m1's r_cell + kin2's r_cell, on W1 by stratum, paired against m1 and kin2.
  - If it recovers np/C3 without costing e180 or pub, R is separable, and m2 can take kin2's R recipe or regularise R toward it. If not, R's difference is entangled with m1's ll scale.
  - Predictions (top1):
    - np/C3 .14 [.10, .18], about +.05 on m1's .084 and short of kin2's .179;
    - np/C2 about .17;
    - e180 within ±.01 of m1;
    - pub/C2 qtof and orbitrap −.01 to −.02 against m1, where m1's R adds more than kin2's;
    - pub/C3/qtof about +.01.
  - That is: partly separable, at a small pub cost.
- **The R swap, result** (audit/rswap.py, rswap.json; top1, swap − m1 with its 90% interval):

  | cell | n | m1 | kin2 | swap | swap − m1 | swap − kin2 |
  |---|---|---|---|---|---|---|
  | e180/C2 | 517 | .652 | .665 | .656 | +.004 [−.021, +.029] | −.010 |
  | e180/C3 | 111 | .604 | .622 | .631 | +.027 [−.045, +.091] | +.009 |
  | np/C2 | 113 | .159 | .186 | .168 | +.009 [−.053, +.071] | −.018 |
  | np/C3 | 95 | .084 | .179 | .168 | **+.084 [+.032, +.147]** | −.011 |
  | pub/C1/orbitrap | 74 | .216 | .149 | .135 | −.081 [−.149, −.014] | −.013 |
  | pub/C1/qtof | 54 | .167 | .111 | .111 | −.056 [−.111, −.019] | .000 |
  | pub/C2/orbitrap | 405 | .235 | .215 | .207 | −.027 [−.054, .000] | −.007 |
  | pub/C2/qtof | 330 | .182 | .139 | .151 | −.030 [−.064, +.003] | +.012 |
  | pub/C3/orbitrap | 220 | .223 | .223 | .204 | −.018 [−.050, +.014] | −.018 |
  | pub/C3/qtof | 189 | .222 | .222 | .217 | −.005 [−.048, +.037] | −.005 |

  Both channels are joined per row, so n differs by a few queries from the routes table. Scales (SD over W1 rows): r_cell 3.23 (m1) and 2.72 (kin2); score − r_cell 5.04 and 2.50.
  - **Against the prediction.**
    - np/C3 recovers more than predicted: .168 against .14, within .011 of kin2.
    - pub costs more: −.03 on C2 against −.01 to −.02, and −.06 to −.08 on C1.
    - e180 is as predicted.
  - **Reading: not separable.**
    - With kin2's R, m1 ranks like kin2 in every cell (swap − kin2 within ±.02 outside C1).
    - m1's ranking differences from kin2 are nearly all R's: the np/C3 loss and the pub gains together. That holds even though m1's ll has twice kin2's spread.
    - So R is not one good piece and one bad piece. m1's R learned one trade, pub for np, the same trade the domain swap and step 0 locate in R.
    - Regularising m2's R toward kin2's would return kin2's results, not keep m1's pub gain.
  - **The target for m2.** R's pub gain without its np loss. Step 0 says the np loss rides the domain's calibrated consequences into R, so the domain arm acts on R's inputs ((i) or (ii) in step 0's decision).
  - An instrument-gated R (kin2's on timsTOF, m1's otherwise) would score about m1's pub and kin2's np on W1. But that is a selection on W1's own strata at n = 95, and gating on instrument is the shortcut made explicit. Not proposed.
- **Next.** Does m1's R lose np/C3 through the domain? Step 0's route read gives R's channel under each token route (the route tables' channel scores hold r_cell). Splitting the route effects into ll and r_cell says which term carries the token's np effect.

