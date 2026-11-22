---
date: 2026-11-21
line: omni-scale
arm: m1-diagnosis-rival-composition-np-likeness-and
status: legacy
result: m1 np/C3 loss not explained by rival composition, NP-likeness, npdb removal or closer analogues (all null; analogue sim .356 vs .361); richer fragment sets get a size penalty not reward; m2 pool measured
topics: omni, np-chemistry, training-recipe
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27603 at b2b89c7b
---
### 2026-11-21 · omni-scale m1 diagnosis: rival composition, NP-likeness and the npdb removal · CPU only, and the round-2 masks
Scripts and results are in data/tmp/omniscale_20261121/: audit/composition{,_kin2}.py and .json, audit/ab.{py,json}, and maskfix/{check,attrib}.{py,json}. Classes come from data/db/structures.parquet by ik14: npdb is COCONUT or LOTUS; pubchem is PubChem and not npdb; nodb is neither.

- **The lead's hypothesis.** m1's mined negatives are DB members, while the served lists of non-member and C3 truths are generated rivals. **It doesn't fit.**
  - m1 trains against more generated and nodb rivals than kin2: 45–50% vs 39%.
  - m1's np/C3 new overtakers are no more generated than the ones it stopped ranking above (57% vs 64%), and no more npdb (11.6% vs 13.5%).
- **Composition, NP-like groups, as negative mass:**
  - kin2's kgroups lists: npdb 6.2%, pubchem 55%, nodb 39%.
  - m1, by importance weight: npdb **0.2%**, pubchem 55%, nodb 45%.
  - Served: all W1 rivals (non-e180) are npdb 11–14%, pubchem 18%, nodb 68–71%; kin2's top 10 are npdb 6–10%, pubchem 15%, nodb 75–78%.
  - Both regimes train against the wrong mix. The weights make the list CE an estimate over the whole uncut catalogue, which is mostly PubChem, not over the table serving ranks.
- **Margins: not ties.**
  - np/C3 |margin| < .1 for 3% (m1) and 4% (kin2).
  - Median margin −1.70 (m1) vs −0.99 (kin2); 40 vs 20 queries below −2.
  - m1's rival SD is 2.56 vs 1.85, which puts the margin at −.66 vs −.54 in SD units.
- **(a) NP-likeness: no signature.**
  - np/C3 NP_Score medians: truth 1.38, new overtakers 1.88, removed 2.05.
  - Per query, new minus removed relative to the truth: −.02 [−.14, +.09]. Every cell is null in the same way.
  - The whole-list rank shift is uncorrelated with NP_Score (domain_npl.json: r −.01 to −.02 in every cell × domain).
- **(b) npdb removal, by query formula.**
  - Only 4 of 95 np/C3 formulas had npdb negatives in kin2's lists.
  - Top1 loss: −.17 [−.31, −.06] where neither regime listed npdb (n=35), and −.04 [−.13, +.05] where no list group has the formula (n=56).
  - The npdb removal is not the cause.
  - The loss's concentration in trained formulas rests on top1 alone: the SD-unit margin moves alike (−.14 vs −.20).
  - Open check: whether m1's hard negatives in those formulas are close analogues of the eval truths.
- **Masks (commit 2d102b16).**
  - Fixed V1–V3 of the red-team (redteam/REDTEAM.md).
  - Per the lead, every row (truth or rival) of every read panel is banned (w1, w1-rest, w1-fix, enveda-s1, np-roster, enveda-roster), plus fresh-enveda's truths.
  - Round 1's store loses 41,041 of 3,865,296 candidates.
  - 8,686 of m1's 1,016,863 negatives would be banned: enveda-roster 6,086, np-roster 1,728, S1 828, S2 5, fresh-enveda 4.
  - So m1's enveda-roster panel read (+.003) was against rivals it partly trained on. No m1 retrain (lead).
- **Correction to (b).** The loss is not established as concentrated in trained formulas. In np/C3, trained minus untrained is top1 −.14 [−.31, +.01] and SD-unit margin +.10 [−.14, +.37]. The −.17 is one class's mean, not a difference between classes.
- **Analogue check (audit/analog.{py,json}): null.** For W1 queries whose formula has training lists, I took the Morgan-2 Tanimoto of the truth (best spelling) to its formula's listed negatives: kin2's unweighted, m1's by exp(logw).
  - np/C3 mean max similarity: m1 .356 vs kin2 .361, m1 minus kin2 −.005 [−.025, +.015].
  - Negative mass at Tanimoto ≥ .5: .005 vs .009.
  - Spearman of the per-query change with the top1 change: .01.
  - m1 did not train against closer analogues of the eval truths, and closeness does not track the loss. With domain_npl, proximity and near_truth also null, I have no mechanism for np/C3: 95 queries and about 9 flips.
- **Masks, round 2 (commit a093ae60).**
  - Added to the bans: H1 (panel_policy_fresh: key and drawing); each roster's (v1, v2) non-training query keys; the metric keys of rows whose roles include GUARD, LEGACY, C3_ABSENT or PANEL_TRUTH; and the clean series guard.
  - Banned keys: 2,175,728. Round 1's store loses 41,125 candidates in 4,754 of 18,418 groups. 8,697 of m1's negatives would be banned.
  - Every red-team panel's still-kept count is 0: before this commit, H1 had 7 and the v2 guard and roster test about 38 each (maskfix/check_all.json).
- **m2's target (lead: draw negatives from the served pool per group). Measured, not built.** Scripts are audit/strata.py, pools.py, pools2.py and pools_check.py.
  - Roster v2 reproduces serving's spectrum-free generation. On 300 sampled eval bags, the per-bag truth-formula edit products (`Roster.edit_routes_many`) match eval_v2g's served edit rows: Spearman .98, median count ratio 1.04.
  - Per kmine group, the served uncut truth-formula pool is a median of 2,832 catalogue identities plus 208 new edit products (3,584 groups have none). That is 115M rows in all, 21% generated in aggregate, with a per-group median of 5%.
  - m1's generated stratum is not serving's: kmine's reach rows' per-group size correlates with the served edit count at Spearman .37. GEN_SHARE then lifts that stratum to .43 of every group's mass.
  - Eval's uncut truth-formula pool (eval_v2g) is 35% PubChem catalogue, 46% edits and 19% guided. W1's post-cut table is about 15% PubChem and 75% generated. The stage-1 cut, which is spectrum-dependent, moves the mix.
  - Guided seeds and the cut both depend on in-sample models on training bags. Proposed: per-group strata weighted by their real sizes, with the cut carried by r0-hard rows across strata; guided only after a CPU pilot.
  - Price for edits at 128 per group: ≤1.53M records, about 3.4 CPU-h, about 27 GB and about 3 GPU-min of r0 scoring.
- **Fragment richness (lead, after npchem 0ebc6cbc; audit/fragrich.{py,json}): omni does not reward it mechanically.**
  - Method:
    - Per W1 candidate: U, its unique fragment formulas; coverage, the weight share of the query's peaks within 3σ of any valid omni item of those formulas.
    - Within-query OLS on log U, bootstrapped over queries.
    - Queries: np/C2 113, np/C3 95, pub/C2 241, pub/C3 244.
  - Alone, ll rises with log U in every cell: kin2 +.66 to +1.14, m1 +1.55 to +2.33, all CIs above 0. Total score's slope alone is null for kin2; for m1 it is null except pub/C3, +1.6 [+.4, +2.9].
  - Holding coverage fixed (coverage and its square), the slope turns negative:
    - kin2 ll: np/C2 −.51 [−.92, −.10], np/C3 −.68 [−1.06, −.32], pub/C2 −.45 [−.72, −.19], pub/C3 −.11 [−.37, +.12].
    - m1 ll: −.89, −1.07, −.74, −.21.
    - Total score: −1.0 to −2.8, every CI below 0.
  - Matched rival pairs (coverage within .02, U at least 1.1x): the richer candidate scores the higher ll in .45–.49 of pairs.
  - Reading: richer candidates cover more peaks (coverage on log U +.11 to +.15). At equal fit the emission's softmax over a larger item set costs mass, so the effect is a size penalty, not a reward. Normalising by fragment-set size would push the wrong way, so m2 doesn't.
  - In np/C3 the rivals are about 1.12x richer (U median 209 vs the truth's 186) and so reach the truth's coverage (.741 vs .746). In pub the truths keep their coverage edge (.75–.77 vs .71–.73).
  - So NP truths' own fragments explain the peaks barely better than a richer isomer's, which is a fragment-model question, not a likelihood bias.
  - Caveats: coverage is a proxy for fit (nearest item at the initial measurement model, not the learned shares), and the reading is observational within query.

