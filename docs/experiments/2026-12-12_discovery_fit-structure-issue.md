---
date: 2026-12-12
line: discovery
arm: fit-structure-issue
status: completed
result: "39594/39600, supplied-formula FIT 70,902. Donor-only Structure .471485 RR@25 vs .471986, Δ−.000501 simultaneous 95% [−.002579,+.001578]. First choice matched on 61.22%."
topics: training-recipe, inverse, eval-protocol, retrieval-recall
code: scripts/discovery/fit_structure_issue*.py, tests/test_discovery_fit_structure_issue.py
scratch: data/tmp/discovery_fit_structure_issue_20261212/
---

## 2026-12-12 · Price all FIT candidates using Structure with direct-only exclusions

Search for fit-structure, 38539 and rotation found [38539](2026-12-12_discovery_rel-issue.md), [the immutable FIT catalogue](2026-12-12_discovery_rel-bank.md) and [39469](2026-12-12_discovery_fit-prior-exposure.md). The latter predicts 15,885 scoring answers in the negative stream under direct-only sampling, against none in the former model. Use the same two positive roles and acquisition partitions. Verify the [new draws](2026-12-12_discovery_fit-structure-audit.md). Produce one score per candidate from the sole model excluding that owner's family. The published top 128 must use the original full-precision policy including ascending representative ID within exact ties. No access to labels, answers or witnesses in the scoring or selection process. Only after independent sealing, compare on 70,902 FIT owners in a separate process with unchanged missing and metric-tie treatment.

Predict 360,990,403 prices, exactly 52,155,788 projections over 31,835,794 native physical rows and 8,848,807 retained representatives. Expect a small effect in aggregate despite the global omission channel. Predict RR@25 .469 ± .005 vs .471986 and top-128 hit .906 ± .003 vs .90724, with at least 70% agreement of first picks. This is FIT-only training input and protocol diagnosis. No outer-fold, test, reserve or submission outcomes.

Reuse the 38537 profile and 38539 complete sweep with identical routed FP32 encode, normalized fingerprint projection and descriptor reader. Prior sweep 38.308s including 7.135s of reads. Total 45s elapsed, 41.81 CPU-s, 1.96 GiB peak RSS and 1.2 GiB sampled anonymous. Allocation 7.178 GiB, reserved 8.225. Minimum ~31s arithmetic and scheduling at the previous rate plus ~4s setup and physical verification, one pass over 36.68 GB, .8 GB weights, 2.9 GB encoded queries and 1.44 GB prices. Forecast 42–53 GPU-s, .013 CPU-h, 2.25 GiB RSS, 1.45 GiB anonymous, 8.3 GiB reserved. GPU via mlq priority 2 and gpuscope with 2 CPUs, 2 GiB host and 10 GiB device, 66s allowance for filesystem and shared-device variation. CPU fixtures, selection and independent grade through cpujob, 2 CPUs 4 GiB 24s each. Forecast 2–6 CPU-s per job and .9–2.9 GiB peak RSS / .5–1.0 GiB anonymous. Floor 1.6s imports and .45 GiB, plus a hash pass and selection on 1.44 GB prices. No rescoring for top-k.

### 2026-12-12 · Post-issue comparison contract

Preserve the full signed FP32 price tape for follow-up diagnostics. Select once, verify each physical position's exact price and rank at the boundary, and reject repeated metric identities in any issued menu. Read the sealed menus before FIT outcomes. Compare against the former issuer with paired family-cluster standard errors for the overall RR difference and the two disjoint support strata, using simultaneous 95% normal intervals with a Bonferroni correction over three contrasts. Predict a larger change for the 15,885 directly contacted answers (−.007 to −.001) than the remainder (±.003). The narrower groups differ in formula sizes and exposure opportunities. Differences describe the full change, which also redraws other training candidates, and cannot identify effects of individual negatives.

### 2026-12-12 · Additional pre-read mechanism checks

39567 passed six fixtures in 2.41 pytest seconds and .43 GB peak anonymous. For truths retained by both models with at least one rival, compare changes in raw truth margin over the highest priced wrong candidate. Predict a larger margin decrease for directly sampled answers. Also compare the paired RR change inside exact producer/formula groups that include indexed answers with and without contact, weighting groups by contacted count times uncontacted count divided by total. This removes saturated formulas and avoids attributing a difference in formula widths to direct contact. Report these descriptive comparisons separately. Neither model is tuned. No additional price pass or GPU computation.

## 2026-12-12 · Complete signed issue and direct comparison

39575 passed the expanded seven [fixtures](../../tests/test_discovery_fit_structure_issue.py), including the formula contrast and missing margin cases, in 2.55 pytest seconds with .47 GB sampled anonymous. 39580 authenticated the two [39573 producers](2026-12-12_discovery_fit-structure.md) `663d21efae0d06751a1f62ccc42fa5ad76a365e9cb4dd5277105d10b4039e4f6` and the independently verified [39539 sampler](2026-12-12_discovery_fit-structure-audit.md). It [issued](../../scripts/discovery/fit_structure_issue.py) every one of 360,990,403 prices using only the producer that excluded the scored family from direct supervision. Both sampled native parity checks matched exactly. Each of the 31,835,794 representatives was read once in 4,029 tiles. There were 52,155,788 learned projections and 729,934,729 rectangle scores, the same layout as 38539. Sweep 38.105s including 7.764s direct descriptor reads. Process 42.10 CPU-s, peak RSS 1.946 GiB and 1.313 GiB sampled anonymous, GPU allocated 7.178 GiB and reserved 8.225 GiB.

39594 reauthenticated the tape and selected the exact first 128 or all available representatives per owner. Every selected score matched its physical slot and every boundary included precisely the higher prices and preceding exact ties. Of 8,848,807 positions, 17,564 shared a skeleton with a rival across 6,106 owners. All 15,483 distinct ambiguous structures had known keys. Zero repeated keys within a menu. Selection used 4.30 CPU-s, peak RSS 2.296 GiB and .525 GiB sampled anonymous.

| Signed output | SHA-256 | Payload bytes |
|---|---|---:|
| [39580 tape](../../data/tmp/discovery_fit_structure_issue_20261212/oof/scores.json) | `70837842fd43f1f971c5d19e349b3cb7db059ebbbb57f26c17ae5bc94830a9ef` | 1,443,961,612 |
| [39594 FIT menu](../../data/tmp/discovery_fit_structure_issue_20261212/fit/receipt.json) | `b8d6b5888eaa09d39fe70f647ace0cbce0e27aedb3df1edd71cab624e93a9a8e` | 72,888,004 |

Use [the release pins](../../scripts/discovery/fit_structure_issue_release.py), `fit_structure_issue.tape()` for query-major prices and proof, or `fit_structure_issue.load_fit()` for the immutable menu without reopening the large tape. Preserve both in this experiment for downstream calibration and attribution. The [judge](../../scripts/discovery/fit_structure_issue_grade.py) authenticates the new menu separately before `attach(menu)` accesses witnesses. Judge commitment `629cfcf1a51db0ea80356c3059bb1e6609c170d42dd4def83a200b09a08f74b5`. The judge used 4.90 CPU-s, 1.196 GiB peak RSS, .664 GiB sampled anonymous in 39600.

| FIT subset | Owners | Families | 38539 RR@25 | 39594 RR@25 | Paired Δ | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|---:|
| All | 70,902 | 42,677 | .471986 | .471485 | −.000501 | [−.002579,+.001578] |
| Answer sampled by new producer | 15,885 | 11,982 | .527114 | .524216 | −.002897 | [−.007264,+.001469] |
| Other | 55,017 | 35,383 | .456069 | .456260 | +.000191 | [−.002145,+.002527] |

New hit at 128 is 64,361/70,902 (.907746) vs 64,325 (.907238). This leaves 1,790 inventory absences and 4,751 pruned answers. Tie-aware first .346746 vs .347134 and paid .805915 vs .806367. First identities agreed on .612155, below the .70 prediction. A near-zero average change hides many individual changes. The overall intervals and both stratified intervals include zero.

The 3,998 producer/formula groups with both exposure states held 33,685 indexed owners, including 8,002 sampled answers. The within-group exposure contrast in RR change was −.005434. Among truths retained by both with a rival, the mean truth margin changed −.03746 for 15,003 sampled answers and +.00176 for 48,313 others. These descriptive directions agree with some suppression of directly contacted candidates. The treatments also redraw other competitors. The margins condition on surviving both cuts, and the two fitted models differ throughout. Neither this read nor the prior deletion diagnostic identifies how much score a learner could obtain by exploiting exclusions. Use the corrected issuance as the independent training input for the next calibration. No leaderboard inference.
