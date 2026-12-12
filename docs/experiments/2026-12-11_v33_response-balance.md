---
date: 2026-12-11
line: v33
arm: response-balance
status: completed
result: "261 near pairs. Balance .87069 single vs raw .84004 and conditional .86494. Static graph offsets cost .01054. Strict cross-channel replacements hurt 845 Direct RR by .02302 [−.03747,−.01104]."
topics: forward-model, training-recipe, eval-protocol, shortcut-leakage
scratch: data/tmp/v34_balance_20261211/, data/tmp/v34_balance_graph_20261211/
---

## 2026-12-11 · Learn the shared graph preference at fixed spectral response

[Physical correction](2026-12-11_v33_physical-correction.md) increased near single from .84004 to .86494, with no net exchange change. [Reciprocal score](2026-12-11_v33_reciprocal-score.md) found nine incomplete reversals with positive assignment on another set. [Exchange balance](2026-12-11_v33_exchange-balance.md) projected excess error onto a shared preference. Test whether recalibrating that preference alone explains the conditional intensity benefit, and whether adding a contrast or balance loss improves it. Use only frozen FoldA [single-acquisition evidence](2026-12-11_v33_response-physics.md) and a separate graph-only control. Fit data are the immutable 13,646 paired examples from local folds 1–4. Preserve the original assignment X then Y, scoring each graph pair in X-minus-Y order on each observation independently. Never use another spectrum, the acquisition role, graph identity or relative candidate popularity at inference.

With scores s and t on the two acquisitions, r=(s−t)/2 is the response and b=(s+t)/2 the shared preference. Starting from frozen raw or conditional scores, add one linear potential g(X)−g(Y) from immutable MolStore graph counts. The response must remain exactly unchanged up to arithmetic. Optimize excess negative log probability of assigning different winners, log[(cosh(r0)+cosh(b))/(cosh(r0)+1)] with r0 fixed at its starting value. Also test physical-only corrections to raw using the same conditional coordinates, train RMS scaling, clipping, fourfold close weight and ridge 16 as 36731. Include its frozen ordinary sum of two binary CE as control. Primary arm adds one excess preference term evaluated at raw r0 to that CE. Compare adding assignment CE softplus(−2r), adding both terms, and preference-only with response drift penalty .5((r−r0)/(1+|r0|))² replacing ordinary CE. No optimization on the diagnostic cohort or transfer nominations.

Primary endpoint near single for balance minus conditional, assignment and both-correct as mechanism checks. Also score raw, endpoint moves and the full 3,204 component-held pairs, with 4,096 paired formula/skeleton bootstrap samples and the ordinary matched control. Predict small improvement from balance over conditional (0–.01), at least .01 over raw. Predict graph-only offsets recover under half of the +.0249 single gain with no assignment flips. Preserve all weights before scoring observed diagnostic and 9,212 [Direct transfer](2026-12-11_v33_response-transfer.md) votes. Use the unchanged physics-filtered transfer judge with strict cross-channel primary, within-channel and top-two sensitivities. Predict blanket replacements harm Direct despite better matched performance. No claim about all-candidate retrieval or rank beyond the fixed intervention. All diagnostic populations have seen prior analysis.

Before fit, publish reusable cached drawing descriptors from the two signed row arrays. Keep ordered raw candidate descriptors per pair and per transfer vote, no labels or fold features. One sorted distinct-row pass over atom/bond and CSR count columns. Minimum 2 CPU-s, .5 GiB plus mapped graph pages. Forecast 4–16 CPU-s (.005 CPU-h), 2.4 GiB RSS, .8 GiB anonymous. CPUjob 4G/2 CPUs/49s. All tiny fixtures 3G/2 CPUs/43s per batch, minimum ~1 CPU-s .25 GiB, expected 3–12 CPU-s, .8 GiB. Fit and issue frozen tapes 4G/2 CPUs/58s, floor 36731 plus another ~.5M peak reductions and a handful of matrix solves ~3 CPU-s .5 GiB, forecast 5–23 CPU-s and 1.3 GiB RSS. Diagnostic judgment and transfer judgment separately 4G/2 CPUs/56s each, floor ~2 CPU-s .5 GiB for imports and resampling, forecast 4–19 CPU-s and 1.7 GiB RSS. No GPU.

### 2026-12-11 · Before fit

36784 passed the synthetic drawing test. 36785 projected [111 count and multiplicity terms](../../scripts/v33/response_balance_graph.py) on 37,774 distinct cached drawings. [Graph receipt](../../data/tmp/v34_balance_graph_20261211/receipt.json) b2b90ff9 binds the two signed candidate axes. 1.03 CPU-s, .89 GiB RSS, .19 GB anonymous. No formula, pair, candidate or role identifier informs the model. 36798 passed 15 CPU checks including finite-difference gradients, independent single-scan calls, exact graph swap, an ordinary CE refit and unchanged response under graph-only correction. 2s job, .10 GB anonymous.

[Fit and issue](../../scripts/v33/response_balance.py) with one BLAS thread. Reuse the unchanged frozen physical control 82065f59. Verify its feature and fitting code, training-only scaling and input hashes. All new terms have unit weight in the paired loss, with the same fourfold multiplier for Tanimoto ≥.50 and the same coefficient penalty. RMS-scale graph differences without clipping so one potential applies to all opponents. Emit the complete eight-arm diagnostic and transfer archives. The transfer contract requires a tie if a scan has no observed peak.

### 2026-12-11 · Issued before either grade

36804 used 2.13 CPU-s, .62 GiB RSS, .24 GB anonymous. [Frozen coefficients](../../data/tmp/v34_balance_20261211/frozen.json) 665f1d4b, [diagnostic tape](../../data/tmp/v34_balance_20261211/diagnostic.npz) ffc39081 and [transfer tape](../../data/tmp/v34_balance_20261211/transfer.npz) 0e15ddcc. Every margin negated on swapping the input contrast sign. Sixteen diagnostic and twenty transfer rows also checked the underlying physical coordinate swap. Graph-only controls preserved all responses to 1e−12. No post-grade adjustments.

### 2026-12-11 · Reversals on the signed development pairs

36814 [diagnostic grade](../../data/tmp/v34_balance_20261211/report.json) 89ec212b. 1.99 CPU-s, .88 GiB peak RSS. [The judge](../../scripts/v33/response_balance_judge.py) reproduced the raw and conditional controls in all five strata. Direction scores split ties. Both requires two strictly correct answers. Assignment requires a positive response.

| Model | Near single | Near both | Near assignment | Near NLL | One-end single | All single |
|---|---:|---:|---:|---:|---:|---:|
| Raw v10 | .84004 | .69732 | .90421 | .51732 | .76389 | .98034 |
| Conditional | .86494 | .74330 | .90421 | .31279 | .80754 | .98393 |
| Balance | .87069 | .75479 | .89272 | .37105 | .81151 | .98502 |
| Assignment | .86303 | .74330 | .90421 | .30832 | .80754 | .98361 |
| Both losses | .86303 | .74330 | .89272 | .36054 | .80357 | .98439 |
| Preference plus drift penalty | .84387 | .69732 | .91954 | .51664 | .76389 | .98221 |
| Raw + static graph | .82950 | .68199 | .90421 | .51732 | .75000 | .97971 |
| Conditional + static graph | .85441 | .72797 | .90421 | .31283 | .79365 | .98315 |

The primary balance gain over conditional was .00575 [−.00772,+.01931], eight directions recovered and five damaged. Both changed +.01149 [−.01219,+.03614], assignment −.01149 [−.02996,+.00387]. Compared with raw the gain was .03065 [.01138,.04981], 24 recovered and eight damaged. Fifteen of 16 net directions came from pairs with a correct assignment under both models. The 126 one-end moves gained .04762 [.01600,.08145] over raw, the 94 equal one-cut moves gained .05851 [.01630,.10000] and all 3,204 gained .00468 [.00243,.00699]. These intervals condition on a reused component holdout and fixed observations.

The additional balance term reduced mean absolute offset .951 → .335 and mean response 4.289 → 1.659 versus conditional. Its NLL rose .05825 [.04140,.07377]. Some of the change is scale, and the primary single gain is unresolved. The response-preserving graph potential made zero assignment changes, yet single decreased .01054 [−.02640,+.00484] from raw and .01054 [−.02011,−.00290] from conditional. These counts do not support a fixed linear graph offset as an explanation for the intensity gain. This leaves more expressive physical calibration open. The drift penalty increased assignment point accuracy while leaving both unchanged. Assignment accuracy alone does not measure a single-scan deployment.

### 2026-12-11 · Actual Direct transfer, no rank preservation

36806 used the original independent `scripts.v33.response_transfer --physics` [judge](../../scripts/v33/response_transfer.py) on frozen [margins](../../data/tmp/v34_balance_20261211/transfer.npz) 0e15ddcc. [Full report](../../data/tmp/v34_transfer_20261211/score_0e15ddcc6ac70e05c69245d19832b48b3f588aa1f8331334997bd74b1e200c2a_physics.json) 40bcbf07. 2.04 CPU-s, .74 GiB RSS. Every policy uses all 845 owners in the weighted RR@25 denominator. The table isolates eligible comparisons after the fixed chemistry, family and Forward screens.

| Model | Cross-channel, 190 | Within-channel, 461 | Top-two, 201 |
|---|---:|---:|---:|
| Raw v10 | −.02530 | −.03930 | −.02128 |
| Conditional | −.02444 | −.03686 | −.02216 |
| Balance | −.02302 | −.03966 | −.02395 |
| Assignment | −.02444 | −.03709 | −.02146 |
| Both losses | −.02381 | −.03979 | −.02356 |
| Preference plus drift penalty | −.01788 | −.03649 | −.02184 |
| Raw + static graph | −.02136 | −.03800 | −.02363 |
| Conditional + static graph | −.02116 | −.03687 | −.02184 |

Primary balance changes Direct .78721 → .76419, −.02302 [−.03747,−.01104] with simultaneous interval [−.05306,−.00429]. Among 190 strict challenges, 130 require defending the incumbent and only 22 allow recovery. The rest do not involve the answer. Balance recovered 18 but damaged 35. Its +.00722 recovered credit was outweighed by −.03024 lost despite rank AUROC .83776. The within-channel change was −.03966 [−.05643,−.02638], top-two −.02395 [−.03624,−.01419]. The tighter 80 unseen-formula cross comparisons still gave −.01513 [−.02620,−.00643].

On the 63 masked comparisons the study recovered 17 of 20 and damaged four of 29, contributing +.00530. On 127 member comparisons it recovered one of two and damaged 31 of 101, contributing −.02832. Mask status depends on truth and cannot control inference. Stratifying by the observable incumbent source still gives losses for both catalogue-first (−.02250) and generated-first (−.00052). Do not replace the incumbent on these signs alone. A conversion to decisions needs incumbent reliability and alternative support learned on the same proposal mechanism. This study does not estimate a new candidate generator or a refitted full ranker. Nothing here qualifies for release.
