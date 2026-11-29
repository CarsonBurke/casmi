---
date: 2026-11-28
line: ideate-prior
arm: naming-vs-reporting
status: completed
result: "H1 issued synonyms +.01148 [.00130,.02057], papers −.01241 [−.02399,−.00358]. Name-minus-paper cue +.00115 W1, +.00441 H1, +.00017 NP500. No transferable lift from subtracting paper counts."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Does naming carry transferable evidence after accounting for publications?

The [frozen input interventions](2026-11-28_ideate-prior_count-channels.md) show large H1 sensitivity to synonyms and a conflicting response to literature. The [shape test](2026-11-28_ideate-prior_moderate-popularity.md) rejects a uniform extreme-popularity penalty. The stronger competitive interpretation is that naming proxies actual standard availability, while literature alone can nominate broadly documented false peers. In the old trees, zeroing either count also changes how they split on query- and formula-level composite features. Test the explicit named-over-published cue on W1 and exact external issued lists, rather than extrapolate a nonlinear perturbation.

Reuse the exact PubChem count admission from the shape test on signed W1 native, exact issued H1, and exact issued NP500. Let S and L be log1p synonym and paper counts, divided by 4 and capped at one. Keep baseline formula slots and the fourfold log odds budget. Compare S alone, L alone, their average, and (S − L)/2, which pays for an unexplained abundance of articles and preserves a pairwise fourfold cap. Record missingness and keep all conditions at equal candidate support. This is an untrained directional interpretation. H1 input response motivates it and cannot independently validate it. Evaluate every panel and report rank-one changes and paired same-query differences against S alone. A finding that only generic naming drives H1 is useful even without a portable correction.

**Before test.** Expect the naming-minus-reporting cue to have no lower interval above zero simultaneously on W1 and NP500 (P=.85), and H1 S alone to beat L alone (P=.7). I put .6 on the difference cue failing to beat S alone on H1, since the dropped literature input counterfactual may not transport to inverse-rank odds. Retain the idea for this metadata only if the independent NP500 direction is positive and the control gains survive W1. The previously rejected depositor and vendor proxies remain excluded.

Estimate 8–25 scoped CPU-s, floor ~7 s for the deterministic indexed public metadata and replay joins. Use two CPUs at priority 2, 2.5 GiB cap, anon expected .9–1.6 GB. No fit, GPU, sealed panel or additional sources.

### 2026-11-28 · Read

| Cue | W1 native class mix [95%] | H1 exact issued [95%] | NP500 exact issued [95%] |
| --- | ---: | ---: | ---: |
| Synonyms | −.00240 [−.00717,+.00291] | +.01148 [+.00130,+.02057] | −.00237 [−.00767,+.00172] |
| Papers | −.00163 [−.00576,+.00264] | −.01241 [−.02399,−.00358] | −.00770 [−.01455,−.00194] |
| Named-minus-reported | +.00115 [−.00029,+.00410] | +.00441 [+.00237,+.00662] | +.00017 [−.00013,+.00056] |

Synonyms beat papers on H1 by .02389 [+.01411,+.03547]. The difference cue is .00707 below synonyms alone on H1 [−.01544,+.00255]. The H1 positive prior direction therefore comes from naming evidence. Subtracting publication prominence gives a smaller, imprecise improvement over synonyms on NP500 (+.00253 [−.00158,+.00779]) and leaves its net essentially zero. This tests the frozen count support and formula positions, and cannot determine why a molecule has synonyms. The preregistered directional forecasts held.

Failure locus: inputs. Standard naming carries a useful signal on the H1 assay, while these existing counts do not identify independent sample occurrence or improve the known incumbent across panels. No further selection of count profiles is supported.

CPU job 29959 used 11.53 scoped CPU-s and 1.46 GB anon. Same indexed public metadata and real issued orders as the shape test, no fit or GPU.

[Code](../../data/tmp/ideate_prior_20261128/naming.py) · [Replay](../../data/tmp/ideate_prior_20261128/naming.json)
