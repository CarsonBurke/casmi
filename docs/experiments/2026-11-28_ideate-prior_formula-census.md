---
date: 2026-11-28
line: ideate-prior
arm: formula-census
status: completed
result: "W1 C2 NP share medians .0041 full / .0300 shelf / .100 top ten. Full-bucket equal-mass tilt W1 +.00748 [.00130,.01383], H1 −.03309, native NP500 −.00177. Shortlist supplies stronger point gain on W1 and NP500."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Separate formula prevalence from nomination-induced enrichment

The [formula-local percentile and registry tilt](2026-11-28_ideate-prior_fixed-shelf.md) are computed on a selected shortlist. A formula's NP share on the shortlist can differ from its share in the catalogue because the searches prefer certain structures. The [published isomer store](../data.md) has exact sparse counts of representatives by np, annotated non-NP and bulk source stratum. The legacy and capped rankers read formula counts on their supplied lists. This test uses the whole-bucket denominator for a different dose.

Consider four next hypotheses. A catalogue-frequency denominator could expose exaggerated NP enrichment in the nominated set. Source flags can also split when alternative drawings of the same metric key carry different entries. Broad spectrum class evidence may set the dose on popularity without distinguishing the one correct isomer. Finally, the formula's representation in independent measured cohorts could provide an observable proxy for synthetic-standards selection. Begin with the indexed whole-formula count as the lowest-cost independent check.

For every formula on the signed frozen shelves read the exact non-radical representative counts from the existing isomer stratum index. Use NP = either LOTUS or COCONUT. Compare full bucket, native shortlist and first 10 same-formula ranked keys. On W1 C1/C2, compare the true NP stratum with estimated density and report the adverse effects of using selected lists. Keep W1 C3 replay unchanged because the global aggregate includes known placeholders for simulated C3 novelty. Treat all scoped H1 and NP500 rows as measured, while continuing to report native partial alias resolution for NP500.

Freeze two corrections on the native scores. Multiply each NP candidate's inverse local rank by up to fourfold according to the log odds of non-NP versus NP in the whole chemistry bucket, with symmetric 0.5 pseudocount and cap at ±ln(4). This gives equal prior mass to NP and other catalogue strata within a formula before spectral evidence. Compare to the same fixed rule using shortlisted keys. Also test a fourfold bounded correction based on NP shortlist-to-bucket log-odds enrichment. Where the full formula is unsupported, abstain. Preserve formula positions, expected ties, original truth reach and each panel denominator. Observed NP memberships come from native row flags; aggregate representatives need not share the native key convention. A high observed enrichment on data already filtered by v7-fix must not be taken as new spectral evidence.

**Prediction.** The median NP share on W1 shelves will exceed the global formula NP share (P=.8), and neither whole-bucket weighting policy will give a transferable ≥+.01 across W1, H1 and NP500 (P=.8). Expect whole-bucket rarity to act like a near-blanket NP boost in scarce isomer strata. Advance only if the whole-bucket correction beats the matched shortlist correction in W1 and also transfers, or if an observed acquisition subgroup keeps a >+.02 coverage budget and useful discrimination. Otherwise park this fixed density mapping.

Estimated 8–35 scoped CPU-s, floor ~5 s for projected tape and indexed count reads, .8–1.5 GB anon, floor .4. Use two CPUs and 2.5 GiB through cpujob at priority 2. No H2, GPU or new fit or representation exposure.

### 2026-11-28 · Read

Projected full formula ranges exist on 1,270 reached W1 owners, 145 H1 and 482 on the native NP500 projection. Among reached indexed W1 C2 queries, median formula NP share is .00414 in the full catalogue, .02997 in the shelf and .100 in the top ten same-formula keys. The median full/shelf/top-ten shares are .0504/.0706/.200 for W1 C1, .0914/.0443/.100 for H1 and .0416/.0217/.100 for NP500. The reached truth has a candidate-row NP flag on 52.3% of W1 C2, 11.7% of H1 and 66.2% of NP500. Nomination substantially enriches many W1 formula lists for the curated class. H1 and NP500 shelves have lower median NP share than their full formula buckets, despite opposite truth membership rates.

| Fixed correction | W1 C1/C2 contribution to class mix | H1 | NP500 native |
| --- | ---: | ---: | ---: |
| Whole bucket equal class mass | +.00748 [+.00130, +.01383] | −.03309 [−.05255, −.01589] | −.00177 [−.01271, +.00940] |
| Shortlist equal class mass | +.01162 [+.00782, +.01624] | −.03219 | +.01570 |
| Shortlist/full enrichment | −.05469 [−.06828, −.04209] | −.04050 | −.17600 |
| Fourfold blanket NP boost | +.01272 [+.00884, +.01739] | −.03502 | +.01699 |

Both primary forecasts held. Giving equal mass to NP and other candidates has no supported universal interpretation. Good observed retrieval may deliberately admit more low-prior alternatives. Likewise, enrichment can come from stage-1 priors already acting on the same choices, and does not imply evidence not already in the Stage-2 score.

Failure locus: objective. The recipe imposes a single target class mass and treats a selected shelf ratio like an independent spectrum likelihood. Neither explains the opposite observed H1 and NP500 truth occupancy. W1 C3 was kept unchanged in these policy scores.

CPU job 29903 spent 9.73 scoped CPU-s and up to 1.72 GB anon. It read indexed counts and never traversed the complete catalogue's drawings.

[Code](../../data/tmp/ideate_prior_20261128/formula_census.py) · [Bound replay](../../data/tmp/ideate_prior_20261128/formula-census.json)
