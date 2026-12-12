---
date: 2026-12-12
line: discovery
arm: dual-channel
status: completed
result: "40827 exposed history 845. Equal catalogue consensus keeping generated slots .78051→.77554 (−.00496 simultaneous [−.01836,.01105]). Masked unchanged. Half weight +.00152 [−.00109,.00503]."
topics: eval-protocol, dev-panels, inverse, writer
code: scripts/discovery/dual_channel.py
scratch: data/tmp/discovery_dual_policy_20261212/
---

## 2026-12-12 · Preserve source choice in the presence of a new inventory

[40816](2026-12-12_discovery_dual-policy.md) and the [historical transfer](2026-12-11_discovery_incumbent-transfer.md) motivate keeping all generated slots and their order fixed. Use the same exposed 845 and 581 families, prior two literal top-25 outputs and only channel identifiers from the archive. No fitting. A generated key is one whose first canonical occurrence is written or outside the member channel. Keep every such position immutable. Strip those keys from both lists. Fill remaining positions by reciprocal-rank consensus on the two compressed lists, weight of scalar .5, 1 (primary), 2. Test the same with no new keys to separate support. Ties use original order. If the archive ends early, retain its original length. Expect +.007 weighted RR from equal weights and <.001 movement masked. Losing catalogue accuracy would challenge the channel explanation. [Idea](../ideas/incumbent-transfer.md). Descriptive only because of [known exposure](2026-12-11_discovery_historical-exposure.md).

One streamed projection of 76 MB, no repeated catalogue work. Issue 2 CPUs 2G, .001 CPU-h/.6 GiB RSS vs .0003/.2 for Python and grouping, grade same 8192 family draws .001 CPU-h/.6 GiB vs .0003/.35 from 40816. Zero GPU. Two small fixtures .0004 CPU-h/.2 GiB vs .0001/.05.

### 2026-12-12 · The member gain did not survive conditional ranking

[40824 locked orders](../../data/tmp/discovery_dual_policy_20261212/channels.json) f8bc3218332230a717d8f47e98be76982a564f68650906d7aedfd0d1168c93fb. [40827 grade](../../data/tmp/discovery_dual_policy_20261212/channel_report.json) 15e9e0b72296666437504f13a2e10d55e63b0137aba6c463369fc46d8b770be1. Two fixtures pass. Scope CPU-s .52/.33 and peak process RSS .48/.52 GiB, process CPU-s 1.15/.78 including imports.

| Scalar weight | Closed | Open | Open C2 NP |
|---|---:|---:|---:|
| 0 | .78051 | .78051 | .76426 |
| .5 | .78196 | .78203 | .76610 |
| 1 | .77691 | .77554 | .75485 |
| 2 | .73546 | .69075 | .64676 |

Masked .68181 throughout. Equal open member .79209 vs v13 .79792 and unconditional mix .81074. Compressing ranks changes relative weight as well as source allocation, so the difference cannot be assigned entirely to interleaving. No support for deploying this mixture. The half-weight effect remains unresolved.

### 2026-12-12 · Complete strata before interpreting the result

Extend the same archived contrasts, no refit, on all available replay cells clipped to the 845, including heavy550_notwin, np250, np_lowlit, np_highlit, pub and e180. Expect the heavy interval to be wide. Merge 40806 and 40824 by exact owner and control equality. Same grade cost as above, save separately.

### 2026-12-12 · 40841 combined contrasts

[All paired intervals](../../data/tmp/discovery_dual_policy_20261212/combined.json) 30bf099339d00df4eabf8a309d65d4ed101177cde9551ff86878264ca9144c49, .72 scope CPU-s, .48 GiB RSS. Equal open vs v13 −.00496 simultaneous [−.01850,.01138] across the expanded set. Pointwise family intervals by available intersection below.

| Cell | Owners | Δ RR@25 | 95% |
|---|---:|---:|---:|
| np250 | 99 | −.06313 | [−.10045,−.02959] |
| np_lowlit | 79 | −.02369 | [−.05392,.00311] |
| np_highlit | 349 | −.00865 | [−.02581,.01325] |
| heavy550_notwin | 79 | .00658 | [−.02684,.03989] |
| pub | 234 | .00402 | [−.01737,.02455] |
| e180 | 300 | .00587 | [−.00135,.01368] |
| c3 | 238 | 0 | [0,0] |

### 2026-12-12 · Tie correction protocol

Review found eight literal mixture orders affected by float sums of tied rational scores. Reissue all mixture variants from 40806's unchanged input lists with integer scores scaled by twice the LCM of ranks 1–25 and repeat the full 40841 grade. Expect <.002 change. Same issue and grade budgets as 40824/27. Retain the original reports as computed.

### 2026-12-12 · Exact ties verified

[40878 exact lists](../../data/tmp/discovery_dual_policy_20261212/exact_channels.json) 0c5c86071a859f763b929c3d76ff9092835897949cb057bf9cff08c3a635a2d0. [40880 corrected report](../../data/tmp/discovery_dual_policy_20261212/exact_report.json) f5a9eea06991d61de3a2dd8a839d7aff91cc2de423ad1936b8bb2613353c5c98. All report fields equal 40841 after JSON decoding, including intervals. Regression covers 1/3 + 1/15 vs 1/5 + 1/5. Scope .34/.67 CPU-s, .48/.50 GiB peak RSS.
