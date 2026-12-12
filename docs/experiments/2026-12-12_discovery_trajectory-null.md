---
date: 2026-12-12
line: discovery
arm: trajectory-null
status: completed
result: "39651/52. Inventory reference at ladder 128 .71781→.72213 prospective and .45596→.48346 historical (+.02750 simultaneous [.00212,.05288]). Products .71621/.49034 below marginal .71856/.49307."
topics: inverse, formula-adduct, architecture, shortlist, dev-panels, eval-protocol
code: scripts/discovery/trajectory_null*.py, tests/test_discovery_trajectory_null*.py
scratch: data/tmp/discovery_trajectory_null_20261212/
---

## 2026-12-12 · Are the apparent between-inventory effects just the ordinary response of that formula?

Searches for unselected, partition function, formula mass, null and 39551 found [39524/25](2026-12-12_discovery_trajectory-ladder-raw.md), [39167](2026-12-12_discovery_cleavage-peer-shift.md), [39283/84](2026-12-12_discovery_observed-path-mass.md), [39347/48](2026-12-12_discovery_path-opportunity.md) and [raw contamination](2026-12-12_discovery_path-contamination.md). The exact number 39551 was absent when searched, but the lead and physical_audit reported completed 39551/52 on the latter's signed db94d88b treatment, weighted historical/prospective marginal .493067/.718557, native independent .481198/.718066. Check that anchor. Blanket centering on the post-selection result harmed prospective RR. Here 381 exposed C2 natural products improve within-formula RR .5449→.5508 yet lose .0484 overall when 39524/25 change only who is offered. At fixed pair-local prices the strongest displaced solution can have a different absolute inventory shift from the peers on which those prices were fitted.

[Physical null inventory](../ideas/physical-null-inventory.md) estimates the ordinary unselected response separately on each owner's composition. For every product or ladder gate inventory, exclude that gate's selected physical positions. Measure up to 16 uniformly sampled unused draws with the same K2 reader. Use exactly the same deterministic priority sequence per formula, independent of owner observations, answer or lab, and sample each gate without looking at the other. Exact visibility and global erasures apply. Draws can include an unknown truth and remain in the background regardless. Never add a sampled drawing to either decision set. Reuse original effects on previously priced pairs under the exact physical scope. The candidate comparison stays within one reader. No fitting or submission, no reserve and no raw visible test queries.

Let m be the number retained from a formula of N live physical representatives, d the independent K2 score before adding its previous base price. Subtract a common estimate of the mean over those N representatives, (sum of m selected d + (N−m) × sample mean of d) / N. For N=m the reference is exact. This makes within-inventory odds invariant to any per-observation per-formula offset, while letting a strongly supported subset shift the inferred formula. Compare to unchanged, the same shift using only selected candidates, unselected mean with exact fallback, arithmetic likelihood rather than log-likelihood centering (log mean exp on this design), a four-draw approximation and half shift. On products compare to 39551/52 marginal, half readers and fixed prior. Primary contrast full geometric centering vs unchanged on both signed 128 gates. Price every policy for both roles before reading any outcome. Historical .85 members + .15 masked and 1,438 prospective RR@25, tie-aware, all misses charged zero. Report conditional NLL split into formula and within, resample 8192 family clusters with simultaneous intervals within role. Measure balanced numerical transfer and detection of unsupported formulas. Mechanical changes to relative-tie credit are counted separately. These comparisons reuse development populations.

Predict full geometric centering .489/.716 on products vs unchanged .4812/.7181, .478/.717 on ladder vs .4560/.7178. The desired effect is recovery of heavy false firsts without losing ordinary reversals. Prospective has less room cross-formula. Risk: unselected support can vary by composition even without model bias; a good formula can make almost every isomer more compatible. The arithmetic estimate can be unstable and the off-menu background includes a sampling variance absent in the previous retained-only study.

First take a physical-only census and issue immutable sampling addresses. Expect 16,182 products inventories, ~20–27k on the ladder menu and 260–455k unique unobserved owner/drawing contacts after merging. Fixtures 2 CPUs, 3 GiB cap 39s, forecast .002 CPU-h, .65 GiB anonymous and 1.1 GiB mapped RSS vs ~2s import and .48 GiB floor. Selection cpujob 2 CPUs, 4 GiB cap 56s, expected 10–28 CPU-s (.0078 CPU-h), 2.1 GiB RSS / 1.3 anonymous vs .8 GiB sparse raw and role imports plus 4–7s of source checks. No GPU until count and projection read. Full physical forecast .02–.054 CPU-h and ~12–22 GPU-s at 39501/09 costs with reused controls, minimum one streamed drawing pass plus K1 and K2 matching over only novel pairs.

### 2026-12-12 · 39591 unselected references

39587 three fixtures passed. [39591 census](../../data/tmp/discovery_trajectory_null_20261212/plan/receipt.json) 7af8c8d36f91a928c621d210373fd02a7c624e7231fd8e0b6447b68c576f9024. 16,182 products inventories including 4,703 with no unselected representative and 9,097 with exact coverage by combining retained and sampled scores. 19,848 ladder inventories with 4,194 and 9,847 respectively. 229,627 distinct owner/contact pairs, 17,411 with previous prices and 212,216 new pairs. 2,253 rebatched controls. 4.66 CPU-s, 1.06 GiB RSS and .60 GiB anonymous. The 39551/52 control now appears in records.

Project merged contacts once on the mounted portable graph, 4 CPUs, 5 GiB, 81s. Expect .007–.014 CPU-h, 2.2 GiB RSS and 1.5 GiB anonymous vs ~.005 CPU-h at 39501 for 125k slots, 440–800MB estimated axis and .5 GiB imports. Score with unchanged K2 independent and the same control tolerances as 39509. Profile and verify 2,253 control rows in the same complete scoring invocation. Forecast 9–16 GPU-s, 1.9 GiB anonymous, 2.9 GiB mapped RSS and 1.2 GiB device at 39509 rates, ~.004 CPU-h. Single-branch floor ~2s active graph, imports, verified input pass and actual ragged stores. Priority 2, 2 CPUs, 3 GiB host, 4 GiB device, 24s. Confirm from real exposure.

### 2026-12-12 · 39610 physical sample

39609 four fixtures passed. [39610 inputs](../../data/tmp/discovery_trajectory_null_20261212/projection/receipt.json) 95203ce8764c45aa9f2a30e183b970776b2900dca7a61d4623fe685eefe0e55e. 197,704 distinct structures support 214,469 physical pairs, 2,402,664 primary and 32,588,239 secondary observations. 691 MB, 26.9 CPU-s, 2.17 GiB mapped and 1.55 GiB anonymous. 39581 reports shape-dependent BF16 bias rounding in the acquisition layer. The unchanged event_issue.increments pipeline always uses exact 128 × 96 exposure blocks with masked placeholders on the remainder, including on this new geometry. Retain 2e−5 max absolute and 2e−6 RMS agreement gates. Proceed under the declared 24s reservation.

### 2026-12-12 · 39618 unselected likelihoods

[39618 corrections](../../data/tmp/discovery_trajectory_null_20261212/issue/receipt.json) bf36aead7954f4e4a9b9d09bffcebf8b87347cd8c1fcebecb9799d7550451862. 2.20s independent inference over 6,749 virtual subqueries and 1.014 GiB CUDA reserved. 7.42 CPU-s total, 2.66 GiB RSS, 2.009 GiB anonymous. 843 historical controls max absolute 7.63e−6 and RMS 3.79e−7, 1,410 prospective controls max 1.91e−6 and RMS 8.97e−8. No observations added to either decision set.

Release full prices for every policy by signed deterministic reconstruction. Recompute 39551/52 native, marginal, half and fixed prior products controls and require exact hashes. Preserve the log partition of the raw independent decision for new arms. CPUjob 2 CPUs, 3 GiB, 42s, ~8–15 CPU-s (.0042 CPU-h), ~1.6 GiB RSS and .96 GiB anonymous vs ~4s imports and mandatory source and group reading .65 GiB. Grade per role 2 CPUs, 4 GiB, 55s, .004–.007 CPU-h based on 39524/25 and 39551/52, 3.1 GiB RSS, 1.45 GiB anonymous, minimum ~10s and ~1 GiB raw geometry, checks and paired draws. Retain fixture limits.

### 2026-12-12 · 39641 prices locked

39632 fixture exposed a missing sparse owner index for the formula normalization. Bind the same index as 39551/52. 39636 five tests passed, including exact full and sampled arithmetic means, changed inventory offsets, and shift-invariant conditional probabilities. [39641 price hashes](../../data/tmp/discovery_trajectory_null_20261212/prices/receipt.json) dcf8634ca4048f0566fcd34f7ffe6d015414c94e9394c05f2fd9bcfa5fd6a001, 5.08 CPU-s, 1.16 GiB RSS and .65 anonymous. All four products controls match 39551/52 byte for byte. Among inventories with unselected draws the median gap between the retained and unselected average responses is .634 and 3.767 on history products and ladder, .889 and 4.174 on prospective. Different formulas survive the two gates. This statistic alone does not isolate selection conditional on each inventory. Resolve against unchanged firsts, within-formula probabilities, true formula cost and 25 registered paired RR contrasts on each exposed role.

### 2026-12-12 · 39651/52 comparison

[39651 prospective](../../data/tmp/discovery_trajectory_null_20261212/prospective_grade.json) and [39652 history](../../data/tmp/discovery_trajectory_null_20261212/history_grade.json), 14.17/15.91 CPU-s, 2.93/2.96 GiB RSS, 1.35/1.27 GiB anonymous. Exact 39524/25 and 39551/52 reference prices reproduced. Zero within-inventory tie-credit changes, with identical conditional probabilities. All RR intervals below simultaneous 95% across the 25 registered paired contrasts within each panel. Formula NLL is conditional on reaching the answer, so the two gates have different supports.

| Reader correction | Prospective products | Prospective ladder | Historical products | Historical ladder |
|---|---:|---:|---:|---:|
| Independent | .71807 | .71781 | .48120 | .45596 |
| Full geometric | .71621 | .72213 | .49034 | .48346 |
| Four unused | .71559 | .72125 | .48494 | .47748 |
| Only selected | .71363 | .71818 | .48745 | .48750 |
| Only unused, complete-group fallback | .71594 | .72352 | .48794 | .47788 |
| Full arithmetic | .70738 | .71254 | .47426 | .47502 |
| Half geometric | .71848 | .72265 | .49166 | .47738 |
| Half formula update | .71741 | .72130 | .49123 | .48202 |
| 39551/52 marginal | .71856 | — | .49307 | — |

The full geometric lift on products is −.00186 [−.00679,.00308] prospective and +.00914 [−.00576,.02404] historical, consistent with forecasts −.0021 and +.0078. On the ladder gate +.00432 [−.00229,.01093] and +.02750 [.00212,.05288]. Historical ladder true-formula NLL falls 1.960→.732, difference −1.228 simultaneous [−1.981,−.475], wrong first formula 95→63 on 533 retained, with 21 rescued firsts and 9 displaced. Prospective ladder true-formula NLL .294→.173, 13 rescued firsts and 5 displaced.

The early gate's changed rival set magnifies formula calibration costs. The selected-only shift and half of the native formula increment explain most of the historical ladder improvement too. The extra unselected computation is unresolved, and products marginal remains the comparison to beat. The most demanding test compares against that decision. Ladder geometric minus products marginal +.00357 [−.00559,.01273] prospective and −.00960 [−.02720,.00799] historical. Keep this as mechanism evidence and a reusable unselected physical input for further design, with no gate or serving change. Public transfer remains unknown.
