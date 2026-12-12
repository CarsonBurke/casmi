---
date: 2026-12-11
line: v35
arm: relation-transfer
status: completed
result: "845 development owners, strict recycled .575297 vs local .579774, Δ−.004476 [−.008228,−.001165], 1,360-contrast interval [−.012043,+.003090]. One rank-one rescue and five losses. All slots Δ−.002434 [−.009202,+.004710]."
topics: eval-protocol, neural-ranker, forward-model, shortlist
code: scripts/v35/relation_transfer.py
scratch: data/tmp/v35_relation_transfer_20261211/
---

## 2026-12-11: relation-transfer (v35)

### 2026-12-11 · Registration before score issuance

The records search found [V35 neural choices](2026-12-11_v35_choices.md), the [hard competitor fit](2026-12-11_v35_hard-nominees.md) and the [independent slate judge](2026-12-11_v34_slate-judge.md). The earlier strict V35 full reader gained .015045 over raw but only .003946 over unary, with the latter paired interval spanning zero. The hard competitor fit gained .003994 over uniform within the same strict action policy. No indexed earlier relation-transfer result. Does structured feedback between competitors at each measured ion improve ordering relative to matching candidates locally? For [relation](2026-12-11_v35_relation.md), predict an absolute strict difference below .01 and worse standalone performance than Direct. The earlier results limit what this same development panel can say about other chemistry.

Primary recycled minus local using strict eligibility with all formulas exchangeable. Secondary paired minus local, recycled minus paired and recycled minus previous V35 full. Include each of local, paired and recycled versus Direct, measured-domain raw Forward and the earlier conditional reader. Apply the same thirteen contrasts in the technical, strict, skeleton and unseen-formula scopes, both unrestricted and exchanging slots only within formula. This adds 104 exact contrasts. Recompute simultaneous intervals jointly with all 1,256 in the signed [preceding grade](../../data/tmp/v34_slate_judge_20261211/hard.json) 735d5a45. Verify the old exact estimates, paired errors and pointwise intervals before publishing any extension.

Use the [fixed Direct roster](2026-12-11_v34_slate-inputs.md) and [corrected instrument evidence](2026-12-11_v34_slate-physics.md). Require external, immutable fit and prediction receipts before any grade. Require the 01677907 uniform fit grid, corrected physics, the same 34,615-key assignment, all 2,053 acquisitions and signed direction. Apply the established judge to the same 845 owners, preserving all 53 missing answers as zeros, original Direct slots outside the allowed exchanges, incumbent order for exact score ties and canonical expected tie credit at 25. The .85 member and .15 masked mixture, draws of 581 whole families and 8,192 bootstrap replicates are unchanged. Report pointwise cells, gross gains, harms and unique first-place changes. Report 247 fully eligible owners separately because restricting movement alone leaves other rivals visible to the scorer. No selection, protected reads or submission.

Fixtures via cpujob one CPU, 2G, 24s. Imports and tiny exact reductions ~.8 CPU-s/.25 GiB minimum, predict 1–6 CPU-s (.0017 CPU-h), .6 GiB RSS. Grade via cpujob two CPUs, 3G, 53s. Previous 37341 took 24.45 CPU-s and .915 GiB peak RSS. Recompute only the prior exact family contrasts and shared assignment geometry. Slice comparisons and new loss attribution apply to the requested extension. Floor ~3–6 CPU-s and .65 GiB for signed archive reads, one placement per prior and new arm, shared family reductions and centered maximum. Estimate 7–23 CPU-s (.0064 CPU-h), .8–1.4 GiB RSS, zero GPU.

### 2026-12-11 · Synthetic contract tests

37629 and 37634 both passed four fixtures, .49 and .53 test seconds. The one-second scopes finished below the sampling resolution for peak memory. The [tests](../../tests/test_v35_relation_transfer.py) enumerate the menu, fail before any census read when either lock is missing, reject changed fit and issue metadata, and compare extension statistics against a single joint grade on 80 synthetic questions. The fixture includes an entirely missed family, different incumbent priors, a fixed truth and interleaved formulas. Require zero observed score drift across the signed original and reversed candidate orders from the [issuer](../../scripts/v35/relation_issue.py) and matching network source hashes in the fit and issue. No scores or answer files used in these checks.

### 2026-12-11 · Frozen comparison

Accept 37632 [fit](../../data/tmp/v35_relation_20261211/fit/receipt.json) e182def8 and 37635 [Direct issue](../../data/tmp/v35_relation_20261211/slate/receipt.json) 7bae7f90. Repeat the fixtures under their original allocation before computing the registered grade.

### 2026-12-11 · Transfer result

37637 passed all four fixtures after pinning both receipts. 37638 [report.json](../../data/tmp/v35_relation_transfer_20261211/report.json) 2838b19a6731ebcb7eb579d397ea0383a4753a71480b732201efb9435d09ffd0, 2,650,383 bytes. The [judge](../../scripts/v35/relation_transfer.py) verified exact agreement within 1e−12 for all 1,256 earlier exact estimates, paired errors and pointwise intervals. The joint centered maximum critical value is 4.20245 across 1,360 contrasts. One grade took 5.06 CPU-s, .744 GiB peak RSS and .572 GiB sampled anonymous, zero GPU. Reusing the earlier subgroup results avoided another full cell calculation.

| Fixed action policy | Local | Paired | Recycled | Recycled minus local | Pointwise 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict, all formulas | .579774 | .578442 | .575297 | −.004476 | [−.008228,−.001165] |
| Strict, same formula | .579402 | .578328 | .573389 | −.006013 | [−.010994,−.001934] |
| Skeleton, all formulas | .483659 | .483272 | .482320 | −.001340 | [−.007851,+.005325] |
| Forward unseen formula | .659017 | .657521 | .657132 | −.001885 | [−.004664,+.000647] |
| Technical, all slots | .408889 | .408504 | .406455 | −.002434 | [−.009202,+.004710] |
| Technical, same formula | .408634 | .408605 | .404752 | −.003882 | [−.011231,+.003530] |

All rows include 845 owners with Direct .787209 on the same roster. They allow action on different sets of slots. Only the technical rows permit swapping all 34,615. Strict permits 15,027 slots for 379 owners. The primary simultaneous interval is [−.012043,+.003090]. Paired minus local −.001331 [−.005314,+.002876], recycled minus paired −.003145 [−.007640,+.000549]. Recycled minus the preceding V35 full −.005056 [−.015813,+.004729], raw +.009988 [−.001106,+.021821], conditional −.010936 [−.022136,−.000756] and Direct −.211912 [−.266661,−.160826]. Neither individual change isolates a clear improvement.

Recycled vs local strict gained .002557 on 45 owners and lost .007033 on 62. One unique rank-one rescue and five losses. Within formula, 43 gains and 58 losses with one rank-one rescue and six losses. The unrestricted strict excess error is concentrated on same-formula rivals, within-channel cost .138299 → .141157 and across channels .191834 → .193364. These allocations are conditional on the available competitors.

| Strict subgroup | Owners | Mean ΔRR | Pointwise 95% interval | Improved / worse | Rank-one rescued / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every candidate eligible | 247 | −.004816 | [−.014372,+.003786] | 37 / 43 | 1 / 1 |
| Some candidates eligible | 132 | −.022943 | [−.041532,−.006897] | 8 / 19 | 0 / 4 |
| All members | 607 | −.003889 | [−.007901,−.000402] | 36 / 51 | 1 / 2 |
| All masked | 238 | −.007803 | [−.018584,+.000531] | 9 / 11 | 0 / 3 |
| Eligible timsTOF owners | 156 | −.015765 | [−.033561,−.000081] | 16 / 27 | 1 / 3 |
| Masked NP | 97 | −.007978 | [−.026469,+.004083] | 8 / 9 | 0 / 1 |
| Masked Enveda-180 | 141 | −.007683 | [−.022491,+.002315] | 1 / 2 | 0 / 2 |

Subgroups use unweighted means. Under all-slot exchange the same contrast gave 104 gains and 130 losses, 12 unique rank-one rescues and 13 losses. Members −.000132 [−.007722,+.007930], masked −.015476 [−.029711,−.002094]. The stronger observed strict deficit on partially eligible lists does not establish a cause. Restricting actions preserves the influence of excluded rivals on the issued scores. The full-slate comparison is compatible with a smaller deficit or a slight gain. No evidence here to replace Direct or to select a model using these outcomes.
