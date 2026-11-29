---
date: 2026-11-28
line: ideate-prior
arm: fixed-counterfactual-cap
status: completed
result: "Exact frozen-tree PubChem caps within top five give W1 −.00237 [−.00859,.00343] and H1 +.01212 [.00044,.02723]. Zeroed counts W1 −.04882 and H1 −.13582. W1 two-treatment oracle with absence +.01336–.01532."
topics: catalogue-prior, popularity, ranker-gbdt, dev-panels
---

## 2026-11-28 · Cap the incumbent's inputs while holding the trees fixed

The .518 v7-fix prior uses uncapped log counts. Stage2-v5.3 caps them before fitting different trees and reading different engines. The [exact attribution test](2026-11-28_ideate-prior_release-attribution.md) now confirms that subtracting the learned catalogue allocation can hurt. Replacing raw public counts in the frozen model is a separate counterfactual. It retains provenance information from curated sources and changes only the observed input vector. Strong gain would require credit on supported keys and an actual serving comparison.

On the same signed W1 donor-disjoint and exact native H1 shelves, recompute the four PubChem count features and every dependant feature, at their original list sizes including all drawing aliases. Apply log1p caps 4 for paper, patent and synonym counts and 3 for CID count. Keep the incumbent's composite weights (paper + patent + .5 synonyms), recompute its query and formula gaps, percentile and averages, and recompute formula literature from the capped pseudo-counts. Use the original counts, masses and all other spectral/provenance features for the baseline. As a contrast set all four public counts to zero with the same dependent-feature recomputation, giving monomorphic public counts rather than dropping features. Use none of the banned depositor counts. Keep all tree weights fixed.

First require uncapped feature parity for all eligible rows and native score parity on the evaluated top five. Read high-impact ranking by changing only the five distinct keys in their fixed formula slots, holding all other positions fixed. Report capped versus zeroed changes and the hindsight choice among unchanged/capped/zeroed. This truncated replay is comparable to the exact attribution test and excludes hypothetical movements of lower keys. Use H1 score dump and W1 feature-matrix row binding. No NP500 matched release feature matrix is available. Treat truncation and extrapolation under altered features as limits of the result.

**Before scoring.** Expect both caps to produce nonpositive or <+.005 W1 and H1 point gains (P=.75), with zeroing more harmful than clipping in both panels (P=.8). Expect limited useful effect where raw counts do not reach caps. Even if the oracle clears .02, reject the simple correction if it harms one panel without a separate blind support test. If original feature parity fails, report the exact discrepancy and do not infer what the cap changes.

Estimate 12–45 scoped CPU-s, floor ~8 s for frozen feature reconstruction and release prediction, <1.7 GB anon, floor .5. Process paired panels sequentially in the same job at priority 2 under two CPUs and 2.5 GiB. No new fits, GPU or V4 exposure.

### 2026-11-28 · Read

Original uncapped feature reconstruction agrees within 9.54e-7 on every touched feature. Frozen-tree original scores agree exactly on W1 and to 1.78e-15 on H1. Scores change for at least one slot in the reached truth's top-five formula on 961 W1 and 72 H1 owners. Candidate lists and formula positions remain fixed.

| Intervention on the old trees | W1 class mix [95%] | H1 [95%] |
| --- | ---: | ---: |
| Clipped PubChem counts | −.00237 [−.00859, +.00343] | +.01212 [+.00044, +.02723] |
| Zero all four counts | −.04882 [−.06328, −.03516] | −.13582 [−.17737, −.09670] |
| Truth-aware unchanged/clipped/zeroed selector | +.02091 [+.01464, +.02861] | +.01407 [+.00166, +.02957] |

Zeroing harms both panels more than clipping, as predicted. My point bound missed on H1. H1 benefits from capping some high-count alternatives in the old interaction function and from boosting formula-local popularity after issuance in a different replay. These directions are compatible with different treatment of weak and very strong popularity evidence. The mechanism still requires prospective testing. The W1 oracle with .20–.27 absolute hidden absence and zero transfer falls to +.01336–.01532 before harm. This is a narrower intervention than the separately trained Stage2-v5.3. The expected degradation of flat counts on the original tree paths cannot estimate a refit without those inputs.

Failure locus: comparison. Clipping only the native top five misses any movement elsewhere in a full release, and this observed clip changes the input distribution of the frozen trees. The W1 and H1 point directions differ at high-leverage positions. A production change needs held agreement beyond H1.

CPU 29926 used 4.99 scoped CPU-s and 1.38 GB anon. No fits or GPU.

[Code](../../data/tmp/ideate_prior_20261128/counterfactual_cap.py) · [Exact replay](../../data/tmp/ideate_prior_20261128/counterfactual-cap.json)
