---
date: 2026-11-28
line: ideate-prior
arm: matched-nopop
status: completed
result: "Exact v7-fix vs matched nopop W1 class-mix Δ −.04523 [−.05927,−.03171], midpoint −.02686 and ion gate −.01284. Any-mixture oracle +.02666 [.01923,.03535] before harm, +.01901–.02099 at zero absent transfer."
topics: catalogue-prior, popularity, dev-panels, board-probes
---

## 2026-11-28 · Adaptive tempering ceiling

Read the [release's paired nopop experiment](2026-11-22_kaggle_the-e-m1-mk-300-release-on-the-lean-path-and-its.md), [board contrast](2026-11-24_lead_board-member-advantage-from-nopop.md) and [feature-family decomposition](2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence.md). The decomposition gives +.0125 to ideal C3 suppression on an older boardw +2q tape. The exact release SHAP subtraction is unavailable. The scratch attribution tape has matched coordinates and different model scores. Use frozen full and nopop rung-300 family-OOF scores on identical archived e-m1 release drawings, with full-score max parity tolerance 1e-6. Both endpoints retain retrieval and hidden provenance carried by readers. Their difference reflects refitting complementary features in the archive.

Freeze metric-key maxima separately per arm on each incumbent formula lane. Hold the incumbent's formula slots fixed. Transform each arm's descending within-formula rank to −log(rank), with average ranks at ties. Read the two endpoints and the fixed midpoint. Also read a fixed query gate using midpoint for mixed-polarity and other-carrier queries and full archive for proton/deprotonation-only single-polarity queries. Finally allow an oracle to choose any convex mixture per query, derived by sorting rival-margin zero crossings over [0,1]. The oracle knows the truth and measures capacity only. Count common higher rivals to get an independent upper bound. If more than one formula holds the same metric key as drawn, keep its incumbent-best formula and explicitly count any discordance. Use the same 1,713 disjoint primary W1 owners and class mix as the prior replay. Report C1/C2 contributions and two sensitivities that remove .20/.27 absolute C3 mass. No other supported panel has the matched two-model archived endpoints in scope; the replays remain W1 diagnostics.

**Before test.** I expect fixed nopop Δ <−.02 W1 class mix, midpoint Δ ≤0, and any-mixture oracle under +.02 after assigning zero gain to label-masked C3 at .27 absolute mass. If the oracle is larger, a usable adapter still needs fixed positive net RR and held transfer while paying false switches. Park temperature selection on the current blend if its capacity is below +.02, or if midpoint/gate losses dominate and a serving-visible separation of rescues and harms is absent. An independently calibrated likelihood ratio has different support and is outside this bound.

Budget 12–35 CPU-s, floor roughly 5 s to verify the release coordinates and read signed projected masks, 0.5–1.3 GiB expected anon, floor .3 GiB, priority 2 two CPUs and 2.5 GiB cap. Zero fit, GPU, new model inputs, or sealed exposure.

### 2026-11-28 · Read

All 853,685 drawings match release coordinates and keys. The full endpoint passes the 1e-6 raw-score parity check. The held class mix reproduces .59629. All arms use the same 1,713 query denominator. Incumbent-best formula resolves 46 key/formula ambiguities across the signed rows, as counted in the receipt.

| Within-formula rank control | Δ W1 [.025, .975] | Δ with zero transfer at .20 / .27 hidden absence |
| --- | ---: | ---: |
| Nopop endpoint | −.04523 [−.05927, −.03171] | −.04721 / −.04790 |
| Fixed midpoint | −.02686 [−.03799, −.01608] | −.02988 / −.03094 |
| Fixed ion gate | −.01284 [−.02040, −.00558] | −.01429 / −.01479 |
| Best endpoint given the truth | +.02455 [+.01713, +.03320] | +.01920 / +.01733 |
| Best mixture given the truth | +.02666 [+.01923, +.03535] | +.02099 / +.01901 |
| Count only rivals ahead in both models | +.03122 [+.02335, +.03994] | +.02490 / +.02268 |

The exact mixture recovers at most .02666 on 129 owners at 0.16/0.45/0.39 weights before any harm. It recovers .01561 from C1/C2 alone. At .20 absence, +.02 requires 95% of the oracle and permits .00099 net damage. At .27 absence the estimated capacity is already below threshold. All three predictions hold. The loose common-higher-rivals bound grants inconsistent mixtures across rival pairs and overestimates attainable gain. The midpoint and fixed gate harm more queries than they help (222 vs 102; 98 vs 46). An adaptive scalar blend between these two frozen orders cannot justify +.02. Calibration based on genuinely new observation likelihoods still has a separate hypothesis.

CPU job 29845 used 1.93 scoped CPU-s and 1.35 GB peak anon. No fits or GPU. The board result from the two original submissions uses different overlays and remains a separate comparison.

[Replay code](../../data/tmp/ideate_prior_20261128/matched.py) · [Signed reduction](../../data/tmp/ideate_prior_20261128/matched-replay.json)
