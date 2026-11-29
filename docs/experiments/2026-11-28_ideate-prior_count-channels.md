---
date: 2026-11-28
line: ideate-prior
arm: count-channels
status: completed
result: "Zeroing synonyms on exact frozen top-five features costs W1 −.02252 [−.03343,−.01213] and H1 −.11872 [−.15930,−.08048]. Literature removal H1 +.03063 [.01289,.05267], W1 −.00618. W1 selector ceiling +.01927–.02143 after absence."
topics: catalogue-prior, popularity, ranker-gbdt, dev-panels
---

## 2026-11-28 · Isolate the public count channels in the exact frozen GBDT

The [frozen-tree counterfactual](2026-11-28_ideate-prior_fixed-counterfactual-cap.md) finds benefits from capping H1's counts and substantial harm if all counts go to zero. The literature, patent, synonym and CID channels can measure different selection effects. It is possible that clipping helps H1 by suppressing a nuisance channel while preserving the standard-naming signal. A separate possibility is that all legacy count interactions are fragile, another is that the H1 benefit depends only on compound source coverage, and another is that W1 pools harbor opposite operating regimes. Begin with the exact dissection.

Recompute the same four direct PubChem features and all dependent formulas as in the frozen-tree cap record. Individually set literature, patents, synonyms or CIDs to zero. All other public counts and native feature channels remain unchanged. Reuse the full candidate list context when recomputing relative features. Read every treatment on the fixed top-five same-formula slots of the same W1 and H1 heads and require uncapped feature and native score parity at the earlier tolerance. Read the truth-aware selector that can choose a single knockout or keep the incumbent for each query. This partial-dependence test is an intervention on a released formula-score function, not on actual published information or a refit. Registry availability and measured library features are held constant.

**Before test.** I put .70 on synonym removal harming H1 more than patent removal, .70 on no knockout providing +.01 point gain on both panels, and .65 on the W1 loss from literature removal exceeding the CID knockout. If the selector exceeds +.02 after the genuine-absence sensitivity, need a separately verified gate that predicts beneficial direction. If no channel supports an external positive correction, stop treating inverted count dose as a substitute for actual sample-selection evidence.

Budget 6–25 scoped CPU-s, floor 5 s and .5 GB for the projected exact feature matrices and two native model parity reads. Expected peak anon 1.2–1.7 GB. Two CPUs, 2.5 GiB cap at priority 2. No fit, GPU or new external sources.

### 2026-11-28 · Read

| Zeroed count with dependent features recomputed | W1 top-five class mix [95%] | H1 [95%] |
| --- | ---: | ---: |
| Papers | −.00618 [−.01314,+.00084] | +.03063 [+.01289,+.05267] |
| Patents | −.00346 [−.01099,+.00377] | +.01212 [−.00544,+.03169] |
| Synonyms | −.02252 [−.03343,−.01213] | −.11872 [−.15930,−.08048] |
| CIDs | −.00884 [−.01806,−.00040] | −.00346 [−.01477,+.00484] |
| Per-query truth-aware best arm | +.02762 [+.02062,+.03622] | +.03366 [+.01575,+.05603] |

Original features and scores agree to the earlier tolerances. Synonym zeroing harms H1 more than patent zeroing, and no knockout gives +.01 on both panels. The W1 CID comparison goes against prediction. H1 gains from literature zeroing even while synonym zeroing hurts. That narrows the signal driving the purchased-standard result to which public metadata channels matter. The unchanged feature law cannot claim a prediction-time causal effect of changing how papers are written.

The truth-aware W1 selector gives +.01927–.02143 with zero transfer on .27–.20 absolute hidden absence, requiring nearly perfect conversion for +.02. The most favorable H1 literature effect would need .65 absolute H1-like board weight to clear +.02 even if all other queries were unaffected. Current panels provide no basis for that mix. No channel adjustment graduates to a board arm.

CPU job 29940 used 6.70 scoped CPU-s and 1.45 GB anon. No fit, H2 or GPU.

[Code](../../data/tmp/ideate_prior_20261128/count_channels.py) · [Bound results](../../data/tmp/ideate_prior_20261128/count-channels.json)
