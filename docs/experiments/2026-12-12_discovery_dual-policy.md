---
date: 2026-12-12
line: discovery
arm: dual-policy
status: completed
result: "40816 exposed historical 845. Literal v13 .78051, scalar .57383. Rank mixture +.01282 on members but −.02660 overall simultaneous [−.04062,−.01090]. Better-per-owner ceiling +.04015."
topics: eval-protocol, dev-panels, inverse, writer
code: scripts/discovery/dual_policy.py
scratch: data/tmp/discovery_dual_policy_20261212/
---

## 2026-12-12 · Can one complete policy repair another's mistakes?

Search for incumbent-transfer, v13 scalar and rank fusion found [same-key interleaving](2026-12-11_discovery_incumbent-transfer.md), [decision exposure](2026-12-11_discovery_historical-exposure.md) and [40569](2026-12-12_discovery_regate-innovation.md). Test [channel choice](../ideas/incumbent-transfer.md) on their intersection. The historical v13 raw-window archive has seen all 845 outcomes in fitting and has privileged mass inputs. The new balanced+D scalar also has upstream exposure. This is a descriptive opportunity census only. No comparison against protected cohorts, policy selection or public forecast.

Bind raw-window issued 25 and 40569 literal ranked metric keys by opaque query ID before opening answers. Keep v13's slots for answers absent from scalar and rerank only the shared slots by scalar, preserving all other positions. Also test replacing the relative order of shared keys only when scalar's first key occurs in v13, and a symmetric rank mixture with weight 1/r from each list (ties prefer v13 order). Compare both controls, owner-wise better RR ceiling, count rescues by whether the v13 top 25 already included the answer and vice versa. Report .85 member/.15 masked and NP C2 separately, paired bootstrap on 581 families. Predict scalar below v13 overall, but ≥.025 owner-wise additional credit, concentrated on members, with shared rearrangement losing ≥.015 on members. No training.

2 CPUs 5 GiB through cpujob, 0 GPU. Signed score reconstruction .006 CPU-h / 3 GiB RSS vs .0035 / 1.44 for 40564 plus 21k cached identity projections. Post-seal grade .002 CPU-h / 1.2 GiB RSS vs .0004 / .35 for data imports, small key joins and 8192 family draws. Fixtures .0004 CPU-h / .2 GiB vs .0001 / .05 for imports.

### 2026-12-12 · Preserve the writer's positions

[40806 tape](../../data/tmp/discovery_dual_policy_20261212/issued.json) 39661f6a018ef0badb09872083396657c84fc0aa605e2eed849df7bdfe67705d, [40816 report](../../data/tmp/discovery_dual_policy_20261212/report.json) 378484909bc75e74933eed4a3b7a07fdc9bb9b451b0245158f7767aa183b0324. Controls reproduce .78051 and .57383 to five decimals. 40806 used 41.34 scope CPU-s (17.35 process), 3.04 GiB RSS, 1.33 anonymous. The extra 24 CPU-s are consistent with certificate worker cost. Keep issued keys for all further comparisons. Grade .57 scope CPU-s, .44 GiB RSS. Two fixtures passed.

| Historical | v13 | Scalar | Shared | Endorsed | Mixture | Better per owner |
|---|---:|---:|---:|---:|---:|---:|
| .85/.15 | .78051 | .57383 | .72406 | .73430 | .75391 | .82065 |
| Members | .79792 | .67510 | .73151 | .74356 | .81074 | .84515 |
| C2 NP | .76426 | .61550 | .69521 | .70588 | .76930 | .81379 |
| Masked | .68181 | .00000 | .68181 | .68181 | .43183 | .68181 |

Scalar improves 65 members including 13 exclusive hits. Of these, 47 improvements and 11 exclusive hits are C2 NP. v13 improves 171 members including 51 exclusive hits. Paired better-per-owner bound +.04015 simultaneous [.02634,.05389]. Mixture gains .01282 on members (pointwise [.00105,.02606]) and loses .24998 on masked. On these menus the same mixture breaks even around 4.9% masked. The comparison motivates retaining the writer sequence while testing new evidence within the database positions. No inference about actual hidden mixture or transferable effect.

### 2026-12-12 · Tie correction protocol

Review found eight literal mixture orders affected by float sums of tied rational scores. Reissue all mixture variants from 40806's unchanged input lists with integer scores scaled by twice the LCM of ranks 1–25 and repeat the full 40841 grade. Expect <.002 change. Same issue and grade budgets as 40824/27. Retain the original reports as computed.

### 2026-12-12 · Exact ties verified

[40878 exact lists](../../data/tmp/discovery_dual_policy_20261212/exact_channels.json) 0c5c86071a859f763b929c3d76ff9092835897949cb057bf9cff08c3a635a2d0. [40880 corrected report](../../data/tmp/discovery_dual_policy_20261212/exact_report.json) f5a9eea06991d61de3a2dd8a839d7aff91cc2de423ad1936b8bb2613353c5c98. All report fields equal 40841 after JSON decoding, including intervals. Regression covers 1/3 + 1/15 vs 1/5 + 1/5. Scope .34/.67 CPU-s, .48/.50 GiB peak RSS.
