---
date: 2026-12-12
line: discovery
arm: odds-allocation
status: running
result: unknown
topics: inverse, architecture, training-recipe, dev-panels
code: src/casmi/inverse/odds_allocation.py, scripts/discovery/odds_allocation_fit.py
scratch: data/tmp/discovery_odds_allocation_20261212/
---

## 2026-12-12 · Proper ranking utility with no hard posterior boundary

Searches for generalized cross entropy, proper scoring, spherical loss, reciprocal rank loss, posterior-award, logistic top-k and allocation found [38488](2026-12-12_discovery_objective-audit.md), [38570](2026-12-12_discovery_rel-reader-grade.md), [39425/84](2026-12-12_discovery_withheld-ion.md), [40469](2026-12-12_discovery_conditional-innovation.md). 38570 recovered +.03454 over a tightly overfit reader. In 39425 the sharp quadratic award had heavy-tailed gradients, a hard active set at a fixed absolute probability distance and lower supplied RR. An information-rich model with real cross-formula competition and corrected prior overlap may behave differently. No previous implementation found for the odds allocation below.

[Mechanism](../ideas/odds-allocation.md). For each k=1..25 let x be inclusion probabilities with sum k on all n admitted candidates. Maximize sum q_i g(x_i) for reported posterior q with logit z. g(0)=0, g(1)=1, g'(x)=((1−x)/x)^(1/r) / C, C=π/(r sin(π/r)), r>1. Strict concavity gives x_i=sigmoid(r(z_i−t)) with a unique threshold t. For k≥n every live item gets 1. Pay g(x_true) at each k, weighted 1/k−1/(k+1) for k<25 and 1/25 at k=25. As r grows this approaches exact reciprocal-rank credit on strict orders. For any r a true report maximizes expected utility by construction, so adding a positive weight on NLL preserves honest probability as optimum. Training conditions on an admitted truth just as 40469. Presence and reach remain separate.

Implicit derivative per cutoff is r g'(x_y) x_y(1−x_y) times (onehot(y)−p), with p proportional to x(1−x) over the offered set. Every live gradient is aligned and bounded. The training signal concentrates on uncertain boundaries without paying for each easy decoy. Sort once, bracket the threshold between the midpoint of logits k and k+1 plus or minus log(n+1)/r. At the upper endpoint the k-th line's exclusion alone dominates the total inclusion below k, similarly for the other end. Bisect with paired summation of top leaks vs lower inclusions. Test against independently integrated utilities, direct optimization, exhaustive tiny-menu reports and numerical Jacobians with arbitrary padding.

Three 40469 scalar refits. Rank r=2, sharp r=4, and winner r=2 with only k=1. Set 30% NLL and 70% decision loss, scaled to equal the magnitude of the NLL logit derivative on an equiprobable binary decision (8C/r for rank and 4C/r for winner). All reader and schedule parameters, 70,902 FIT rows and signed pre-admission controls unchanged. Primary rank vs 40469 scalar .75774/.54529 on products 1,438/845. Secondary sharp, winner, differences vs angular and final NLL and first-place turnover. Forecast rank .764/.551, sharp .759/.547 and winner .760/.549. Strongest concern a confident wrong prior exerts too little force, and softer alphas retune the native contribution without new ordering signal. No leaderboard attribution or protected roles.

CPU fixtures .008 CPU-h vs .002, 1 GiB RSS vs .5 imports. Real GPU profile 3 ×96, 19–29 GPU-s vs 16 startup and 3 updates. One update B128 baseline 9.05ms, ~3,200×128×20 logistic boundary operations and ~17MB read/write vs 90TB/s shared-cache and 1.8TB/s device ceilings, target overhead <.55ms including sort and reductions. Device 24–26GiB vs 23.50 measured, host 3GiB anon and 3.5 RSS vs 1.95/2.94. At 3 ×2,216 steps predict 83–98s vs 60.1s baseline updates and 16s staging. One raw two-panel release 20–34s vs ~16s, host 4GiB 5GiB device vs 2.2/2.6. CPU grades .018 CPU-h vs .006, 3.2GiB RSS vs 1.3. Pin and refine after a matched profile.
