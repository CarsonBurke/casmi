---
date: 2026-12-11
line: discovery
arm: origin-tilt
status: completed
result: "37759 passed 8 synthetic tests. Adding a constant six to writer evidence flipped joint slope +.221→−.459. Conditional slope +.448 and original .550 writer mass stayed fixed. No empirical comparison."
topics: writer, neural-ranker, generation, eval-protocol
code: scripts/discovery/origin_tilt.py
---

## 2026-12-11 · Synthetic support and reversal

[37708 and 37722](2026-12-11_discovery_free-pricing.md) showed that writer-only positives fell from 20–27 in ordinary training folds to three with Enveda-180 held out. Extra writer terms helped 27 of 28 Enveda writer-only answers versus the original strongest wrong candidate in ordinary folds, and hurt 27 of 28 in whole-library transfer. [V33](2026-12-11_v33_context-evidence.md) and [source odds](2026-12-11_v33_source-odds.md) separate source probability from conditional order. [The earlier supplied-list experiment](2026-11-19_legacy_issued-list-ranking-budget-and-reader.md) held fixed within-origin scores while perturbing the source decision. Test [the converse](../ideas/origin-conditional-tilt.md) on generated numbers only. This is an API and counterexample. No corpus, signed artifacts, grading, GPU, leaderboard, model selection or deployment.

**Design.** For each owner and mutually exclusive origin, add linear evidence to an existing candidate logit. Fit one shared slope vector with a unit quadratic penalty and deviations per origin with penalty four. Minimize conditional log loss of eligible answers against supported alternatives of the same owner and origin. An owner has at most one answer. Absent answers, unscorable answers, singletons and constant-evidence sets supply no comparisons. A completely empty supervised set returns identity. For origins without any informative supervised comparisons preserve the original logits unless transfer of the shared effect is explicitly enabled. Apply the correction only to supported keys and subtract its change in log partition separately for each owner and origin. This preserves their original probability sum, every unsupported key and a fixed external outside score. No answer or domain input at application. Conditioning assumes existing prices are usable and cannot fix an originally incorrect total. A group's individual candidates can still cross a competitor from another origin.

**Counterexample frozen before tests.** Train on 24 fabricated owners with two catalogue and two writer-only alternatives each. Base logits (0, 0, .2, .2). Two features are a constant one and an evidence contrast (−1,+1) in each origin. In one condition add six to both writer values. Among 23 catalogue answers 14 prefer the high contrast, nine the low. The sole writer answer prefers high. Compare identical base logits, evidence, intercepts, shared and per-origin parameters and penalties fitted with either the joint all-candidate softmax or conditional objective. On eight repeated synthetic receiving examples set six answers to writer high, two to catalogue high. Report slope signs, writer mass, first choices and full NLL. Predict conditional invariance to the shift, positive conditional writer slope even with one informative writer answer and a negative joint writer slope after adding the offset, reducing writer mass. The control without the offset should have positive writer slope. This is a deliberate change in prior probabilities and an irrelevant within-origin offset. It makes no claim that protecting prices always helps.

Check analytic gradients by central finite differences, mass conservation and outside invariance, interspersed origins and owner permutations, sparse codes, singleton and missing groups, unsupported NaN evidence, no supervision, explicit shared fallback, malformed inputs and portable inference. Use a fabricated likelihood design to verify compatibility with [density evidence](2026-12-11_discovery_density-grade.md). Training callers must produce their frozen base logits without the receiving labels or their family relatives. In a nested fit a training owner's out-of-fold baseline cannot come from fits that saw the outer receiving population. No archive read in this study.

**Compute.** One-file synthetic suite via cpujob with one CPU, 2G, 24s, no GPU. A handful of tiny convex fits and vectorized gradient evaluations. Forecast 1–5 CPU-s (.0014 CPU-h) and .45 GiB against .6 CPU-s and .16 GiB for Python, NumPy, SciPy and pytest imports. No scratch or retained sample artifacts.

### 2026-12-11 · 37759

All eight [fixtures](../../tests/test_discovery_origin_tilt.py) passed in .47 pytest seconds, one measured wrapper second. The coarse .01 GB wrapper sample is too short to establish process peak. [Inference](../../scripts/discovery/origin_tilt.py) imports only NumPy and standard modules. The caller can disable the update with `model=None`. An unknown origin keeps its incoming logits by default and requires an explicit `unseen="shared"` to borrow the shared slope. The density adapter returns disjoint search-only, shared and writer-only codes, appended likelihood columns and an eligibility mask with the historical no-writer fallback disabled.

| Fabricated fit | Evidence offset | Writer slope | Writer probability | First of eight | Full NLL |
|---|---:|---:|---:|---:|---:|
| Joint | 0 | +.22147 | .18263 | 2 | 1.81584 |
| Joint | 6 | −.45876 | .06225 | 2 | 3.17298 |
| Conditional | 0 and 6 | +.44783 | .54983 | 6 | 1.02660 |

Both models used identical data, features and Gaussian penalties. The conditional intercepts cancel. The joint model can lower writer mass cheaply by making the offset-bearing feature's coefficient negative, reversing the within-writer contrast despite a separate intercept. The fixture deliberately fixes a plausible receiving prior while varying training prevalence. It proves a failure mode, without estimating frequency or the quality of incoming prices in real data.
