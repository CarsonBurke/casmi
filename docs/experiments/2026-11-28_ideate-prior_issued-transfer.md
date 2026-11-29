---
date: 2026-11-28
line: ideate-prior
arm: issued-transfer
status: completed
result: "Exact issued registry deltas H1 −.04773 [−.07336,−.02600], NP500 +.00794 [.00028,.01571], W1 simulated C3 −.00759 [−.01309,−.00246]. H1 local popularity +.02267 [.00732,.03874]."
topics: catalogue-prior, popularity, kaggle-serving, dev-panels
---

## 2026-11-28 · Price the prior at the actual issuer boundary

The [native prior replays](2026-11-28_ideate-prior_fixed-shelf.md) use pre-writer scores. The [issued order census](2026-11-28_ideate-order_shelf-audit.md) shows materially different native versus issued accuracy. Four follow-up hypotheses are that the final writer suppresses prior-sensitive losses, that independent occurrence matters more among the novel slots, that some observed prior gains only reflect native-rank tie policy, and that structural source priors should be deferred until after all routes share one metric key. Start with an issuer-bound replay because it can eliminate an incorrect comparison without new inference.

Bind exact v7-fix base-issued top-25 tapes on H1, blind NP500 right and the separately recorded 739-query W1 C3 diagnostic. Metric-key all existing issued drawings, preserve their first distinct-key order and reproduce the archive baseline. Keep original omitted keys absent and bind the published exact drawings to corresponding query and SMILES on the native feature rows. Only exact available drawings with shared formula and pre-existing cue support can move through their occupied formula slots. An unmatched writer drawing retains its original position. COCONUT/LOTUS are on the native rows. Project public curated flags by candidate native ik14. H1 supports capped popularity and the same-formula local percentile. The NP500 right and W1 C3 ranking tapes lack raw popularity and test the registry correction only.

Apply the frozen same fourfold registry and absolute/local popularity tilts to the inverse order rank within eligible formula slots. Measure exact issued-order MRR@25, top-one changes, coverage and perfect promotion inside the eligible slots. Any C3 registry exposure through simulated absence remains a separate diagnostic. The 739 W1 C3 set has no real-board C1/C2 denominator. No reward is given to off-list truths or source substitutions. Use a calibrated posterior for any future actual production rerouting, a separate intervention.

**Before test.** H1 local popularity's ≥+.02 native direction will shrink to <+.02 on the issued archive (P=.65). The six-registry NP500 gain will shrink relative to +.01622 native but remain nonnegative (P=.55). I expect H1 registry still nonpositive (P=.8). A robust full-release candidate needs positive held direction and a credible way to clear +.01 on board weights. A positive result in the C3 simulation would require genuine-absence replay before credit.

Cost expected 10–55 scoped CPU-s, floor ~7 s for hashing and semi-joining the signed owner/drawing rows. Peak .8–1.8 GB anon, floor .4. Two CPUs and 2.5 GiB cap at priority 2, zero fits and GPU.

### 2026-11-28 · Read

| Exact issued shelf | Base MRR@25 | Registry Δ [95%] | Registry true-first gained / lost |
| --- | ---: | ---: | ---: |
| H1 | .48523 | −.04773 [−.07336, −.02600] | 0 / 9 |
| NP500 right | .82126 | +.00794 [+.00028, +.01571] | 8 / 3 |
| W1 simulated C3 | .59790 | −.00759 [−.01309, −.00246] | 1 / 11 |

The actual issuer has 118/154, 480/500 and 606/739 reached truths. Matching the exact drawing to a signed native formula row preserves eligibility for 118, 480 and 314 respectively. On H1, local popularity moves +.02267 [+.00732,+.03874] and absolute capped popularity moves −.00516 [−.01421,+.00077]. The H1 local forecast missed. Its +.03244 native effect shrinks when other keys are protected, and remains over .02 at the point. The NP500 shrink and H1 registry sign forecasts held. NP500's issued gain is smaller than its native point gain and its paired interval spans the +.01 threshold. H1 rejects global deployment even though its population favors a different popularity cue. The W1 simulated C3 issuer loses from registry promotion, with about half of its reached truths outside the native metadata-supported subset.

Every W1 C3 base RR matches the signed issued archive exactly. The H1 and NP500 issued means reproduce the prior report's displayed values within .000003. The two first assembly jobs reached H1 and NP500 before setup failures in W1 C3 path binding, then the Polars scalar reduction. The final job 29924 used 8.40 scoped CPU-s and 1.58 GB anon after those fixes. No GPU or fits.

Failure locus: data. Stage-bound coverage and the actual rank competition differ, and registry value changes across assays. Single-stage W1/NP500 gains overstate the evidence for a portable final-ranking correction.

[Code](../../data/tmp/ideate_prior_20261128/issued.py) · [Signed issued replay](../../data/tmp/ideate_prior_20261128/issued-transfer.json)
