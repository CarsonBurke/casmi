---
date: 2026-11-28
line: ideate-prior
arm: forward-stock-75
status: completed
result: "Full stock .45740 versus mean .44149 across four 75% complements, paired +.01590 [+.00317,+.02785] on 1,181 exact same-formula W1 bags. Joint data-and-update slope; 4× tapered point gain +.05140, 2× +.03011."
topics: forward-model, eval-protocol, training-recipe, data-sources
---

## 2026-11-28 · Score four existing Forward-v4.0 complements on locked W1

The [archive audit](2026-11-28_ideate-prior_forward-data-scaling.md) established .457396 standalone MRR@25 at full stock data and four signed fixed-recipe 75% fits without this outcome. The lead approved scoring all four at priority 3, without any training. Reuse admitted stock monoisotopic Forward parameters, count-backed graph and spectrum arrays and native14 features. Repack only the exact 1,181 competitive same-formula W1 bags, using the signed physical drawing identities, query scans and rights from the archived score tape. Preserve the exact expected reciprocal rank rule. The archived full-data score stays fixed. H2 stays sealed.

Predict mean 75%-dose MRR .451, with the full dose higher by .006 (80% judgment range for the gain −.006 to +.019). This is a local forecast, informed by the wide slope range and the smaller dose contrast, without assuming the archive identifies the answer. Formula-block bootstrap the paired full-dose difference, with one draw shared across endpoints. Report complement-specific results and sensitivity to endpoint heterogeneity. Full minus mean-75% paired upper bound below .01038 kills the +.05 bet at both 2× and 4× under the nonaccelerating log-dose family described in the parent audit. A strong effect still requires truly incremental training measurements.

Minimum CPU work is to load each signed projection and trim to its registered drawing and scan instances, separate native shapes, then write packed evaluators once. Estimate 15–60 scoped CPU-s, 0.8–2.4 GiB anon, and 3 CPUs, 4G cap, 150 s, at priority 2. GPU floor is four native likelihood replays over the same 327,674 candidate-acquisitions (1,310,696 total). From archived per-instance rates, forecast 190–420 GPU-seconds including capture and held-scope seals. Declare 3 CPU slots, 6G mlq, 5G gpuscope and 5.5G VRAM, 540 s including bounded setup/variance. No reduced-quality precision, alternate holdout or new fit.

### 2026-11-28 · Continuation claim and frozen external checks

The **+.05830** [+.04226,+.07335] on locked W1 is the Forward-v3.1 peak EMA against its own guarded Forward-v3 parent, .35326 → .41157. Stock Forward-v4.0 scores .45740 on these exact bags. The continued v3.1 trails by .04583 [−.06219,−.02978]. The measured effect estimates an optimizer/EMA-reset continuation of the earlier v3 recipe. It does not establish stock undertraining beyond 12 passes. [Continuation record](2026-11-26_forward-v3_continuation-ablation.md) · [Matched W1 projection](../../data/tmp/ideate_prior_20261128/forward-w1-archive-projection.json)

The native peak checkpoint is `runs/forward/v31-peak-long/ema_fixed.pt`, SHA256 `7c5cc914e135e3cb476a528bd515e69d4d826f0332e84365416e531b62901eca`, scored by 27150 and reported by 27151 after fit 27149. Its 7,308 additional updates follow 2,436 updates from its guarded parent. Both v3.1 and stock total **9,744 updates, 12 passes and 19,220,376 draws** on the same 240,400 owners and 1,601,698 scans. The independently reopened ancestry and score hashes match. The V4 audit protects 2,750 W1, 156 H1 source and 500 NP500 keys, with 77,019 identity vetoes, 26,448 owner vetoes and 477,600 physical mirror vetoes. Training overlap counters are all zero. The current active-v7 adapter's config and weights strictly loaded in a META contract check. A live swapped composition has no measured parity or leaderboard qualification.

| Competitive same-formula slate | Guarded v3 | Peak v3.1 | Stock v4.0 | v3.1 − v3 [95%] | v3.1 − v4 [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| H1 K128, 126 bags | .18868 | .24805 | .26429 | +.05937 [+.01147,+.10846] | −.01624 [−.06684,+.03175] |
| NP500 K128, 475 bags | .57884 | .59790 | .61737 | +.01905 [−.00134,+.03879] | −.01948 [−.04099,+.00144] |
| NP500 right K64, 470 bags | .58699 | .60613 | .62475 | +.01914 [−.00114,+.03918] | −.01862 [−.03998,+.00333] |

NP500 SwapGuard uses original right and permuted K64 lists. Native peak v3.1 has permutation MRR .09436 with and without the frozen tail, and median Spearman .20706. Both pass the .100/.25 thresholds. Stock gives .09589/.20140, and the parent .08679/.15410. Keep stock in the v8 composition. A future duration experiment would have to extend stock itself under a predeclared independent held-loss criterion. [Signed external replay](../../data/tmp/forward_data_scaling_20261128/continuation-held.json) · [Replay code](../../data/tmp/forward_data_scaling_20261128/continuation-held.py)

### 2026-11-28 · Scoring admission

Preparation 29996 seals 132,312 drawings and 327,674 acquisition terms in 2,230 native tiles while preserving all 1,181 bags, the archived measured peaks and count-backed monoisotopic capacities. It used 19.23 scoped CPU-s, .96 GiB anon and 518 MB compressed. The first two CPU attempts stopped on archived filesystem identities before producing scores. The final admission binds the original native W1 stage and proves old/current packed graph ordinals using the independently sealed quarter-reader graph scope, with only the filesystem device number changing. Jobs 29992–29995 skipped on the failed prep dependency and opened no GPU lease. Replacement jobs 29999, 30000, 30001 and 30002 use priority 3 and 210 s per attempt under gpuscope. CPU job 30003 depends on all four. [Scoring code](../../data/tmp/forward_data_scaling_20261128/stock75.py) · [Locked native stage seal](../../data/tmp/forward_data_scaling_20261128/stock75-stage/w1/manifest.json)

CPU preflight 30010 opened and validated all four checkpoint and ancestry seals at 7,452 / 7,296 / 7,296 / 7,200 updates. It also reopened the sealed W1 subset and native14 sidecar. The worktree uses the canonical shared data path for historical relative receipts, and the scoring process imports the exact native14 source from `46d61740`, whose digest is signed by both fit and held sidecars. Preflight peaked at .93 GiB anon. The 84 focused record and idea tests passed under CPU job 30005. [Pinned native14 source](../../data/tmp/forward_data_scaling_20261128/forward_data_46d61740.py)

### 2026-11-28 · Completed paired dose read

All four scoring jobs and CPU reducer 30003 succeeded. Each job evaluated all 327,674 physical terms with identical 54,815,613 native matching edges and zero overflow. W1 MRRs are .43634, .43555, .45051 and .44357, with mean .44149 against stock .45740. Stock gains **+.01590** [+.00317,+.02785], paired by the same 1,122 formula clusters. Native GPU replay wall was 179.9/180.2/86.3/86.1 s across the endpoints, with 3.69 GiB peak Torch reserve.

The preregistered .01038 upper-bound kill does not fire. The observed dose gain exceeds the +.006 forecast. Tapered conditional gains from the [parent dose audit](2026-11-28_ideate-prior_forward-data-scaling.md) project +.03011 [+.00600,+.05273] at 2× and +.05140 [+.01024,+.09004] at 4×. The corresponding constant log-dose forecasts are +.03832 [+.00764,+.06711] and +.07663 [+.01527,+.13423]. Intervals carry only formula resampling through the conditional extrapolation. Fold composition, schedule length and data mix add uncertainty. The dose arm is matched at 12 passes, with 7,200–7,452 updates for the four subsets and 9,744 for stock. Additional owners, independent acquisitions and additional gradient steps move together. The full-dose fixed-corpus duration arm provides an orthogonal comparison at a different schedule. [Paired result](../../data/tmp/forward_data_scaling_20261128/stock75-result.json) · [Scaling sweep](2026-11-28_ideate-prior_forward-scaling-sweep.md)
