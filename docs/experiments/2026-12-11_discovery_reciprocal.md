---
date: 2026-12-11
line: discovery
arm: reciprocal
status: completed
result: "37801 scored 2,891 directed comparisons. 37807 found 21/22 correct assignments but both directions correct on 13/22. Only 17 independent family groups."
topics: writer, generation, likelihood-q, shortcut-leakage, eval-protocol
code: scripts/discovery/reciprocal.py
scratch: data/tmp/discovery_reciprocal_20261211/
---

## 2026-12-11 · Can the decoder identify which spectrum belongs to which isomer?

[The v33 reciprocal control](2026-12-11_v33_reciprocal-score.md) correctly assigned 31 of 35 pairs but ranked both directions first for only 22. [37753](2026-12-11_discovery_density-grade.md) and [the uniform traversal control](2026-12-11_discovery_uniform.md) compare likelihoods across candidates. They cannot separate a candidate's popularity from what the decoder learned from its assigned spectrum. Records search found no reciprocal V5 read on this roster. Take every 37736 owner-formula group with two or more distinct owners at the identical complete count vector. Give each supported original slot the other owner's measured inputs and corresponding analogs at that formula. Score matched original and uniform spellings and both spectrum-alone (F) and spectrum-plus-context (N). Whole acquisition bundles move together. This is a swap control on fixed search proposals. No model is permitted to use the assignment target, the original role or any grade.

### Predictions before counting pairs

Predict 52 unordered owner pairs with both distinct supported retained true keys at the matched formula, 70% chance of at least 25. Among those on 839 after the announced exclusions, uniform N joint direction .79 (75% above .65), both winners .52 (80% below .65), uniform F joint .76. Joint assignment compared to randomized assignment cancels every logit term depending only on the candidate or only on the bundle. A high assignment rate with a much lower two-way rate would favor learning relative evidence against close rivals. If joint is below .60, expect little useful extra separation from V5 for these isomers. Report whether the difference between uniform and original joint assignment exceeds .10 (25% chance). No confidence claim if the number of independent families is small. No promotion.

Count eligible groups only from the 37736 arrays now. One 126 MB streamed hash, projected counts with index rows, <1 CPU-s and .2 GiB RSS on the foreground (minimum ~.2 CPU-s, .06 GiB, zero GPU). Use this only for sizing and batching. No label or private read.

### 2026-12-11 · Matched inference plan

The 37736 projected index and compositions have exactly 158 repeated owner–formula rows in 82 unordered pairs, largest three owners at one composition. There are 2,775 distinct offered slots with at least one other owner at that formula and 2,891 directed slot–peer observations before requiring a common traversal. Process .513 CPU-s and .068 GiB. Keep each directed row even when one spelling is unavailable. A peer points to the lowest original supported slot for that different owner at the identical composition. Form no pairs from zero sentinel compositions. The judge must verify both labels independently because a proposed formula need not be the answer's.

Evaluate all 2 × 2 blocks with the two spellings of the same candidate against both owners. Formula-only is copied between bundles. Re-evaluate originals alongside swaps at identical attention widths to isolate arithmetic. The largest possible plate has fewer than 1.6 million next-token targets, expectation ~1.6 GPU-s for 2891 × 2 × 5 × 55 targets. Share the immutable inputs, model transfer and GPU lease of the [uniform issue](2026-12-11_discovery_uniform.md). Additional 2–6 GPU-s including encoder and read overhead, .002 CPU-h, total 3G host and 5G VRAM adequate from 37744. Use 1 CPU and a 58s joint limit, expecting 2.3 GiB process RSS, 3.3 GiB VRAM (minimum ~1.4 GiB and 1.8 GiB). Fixture cpujob 3G two CPUs 39s, floor 2 CPU-s and .4 GiB imports, predict 3–10 CPU-s/.003 CPU-h and .9 GiB RSS. No fitting. Publish a new signed output before the separate grade. Retain no per-owner grades.

### 2026-12-11 · Issue, grade and error

[37801](../../data/tmp/discovery_reciprocal_20261211/receipt.json) added 1,463,875 useful targets in 2.591s, 2.57 scoped CPU-s, same 4.53 GiB VRAM reservation as [the shared job](2026-12-11_discovery_uniform.md). Nine combined tests passed in 37794. [37807](2026-12-11_discovery_reciprocal-grade.md) verified the 2,891 directed comparisons. Only 22 answer pairs vs my guess of 52. The answer census limited the maximum to 26, even with perfect search.

Uniform N and F each assigned .9545 correctly vs my .79 and .76. Both individual N choices were correct .5909 vs my .52, up from 6/22 to 13/22. The difference in joint assignment was .0455. Removing the full formula prior improved both choices to 15/22 but lowered local rival AUC .74311→.69036. Under a peer's measurement those AUCs fall to .58467 and .49424. The candidate preference that spoils some reversals helps on other plausible alternatives. Only 17 family components support the 22 pairs, below the declared interval threshold. No general population inference.
