---
date: 2026-12-12
line: discovery
arm: internal-loss-grade
status: completed
result: "39761/62 complete vs repeat RR25 +.004718 [+.002339,+.007097] on 18,038 supplied, +.002684 [−.009328,+.014697] on 845 historical. Equal K1, K2 chain and K2 ring occupancy yields pair AUC +.00147/−.00227."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/event_grade.py, scripts/discovery/internal_loss_grade.py
scratch: data/tmp/discovery_event_grade_20261212/internal_loss/
---

## 2026-12-12 · Can measured ion transitions resolve equal product coverage?

Search for internal-loss and path-alias found [39724 training](2026-12-12_discovery_internal-loss.md), [39205–08](2026-12-12_discovery_path-alias.md), [transition input table](2026-12-12_discovery_path-ladder-table.md) and [the mechanism](../ideas/internal-loss-likelihood.md). Freeze both 39745 issues and run the [event judge](../../scripts/discovery/event_grade.py) on 18,038 supplied and 845 exposed historical. Primary complete−repeat +.006 to .748 supplied, .784 joint and .552 historical joint. Condition only +.003, detection +.002. Expect direction reversal harmful by .016. Keep all twelve comparisons, original offerings, offsets and outside odds. No protected or raw-source reads.

Reuse the signed single-cut witness groups and second-cut split from 39123–24. Primary physical diagnostic holds identical K1 support and identical separate K2 chain and ring peak sets. Also measure equal union, full K1 aliases and typed differences. Quantify margin, pair accuracy and rescues vs old repeat, conditioning only, detection only, reversed, internally restricted and erased observations. Expect more improvement with lower absolute occupancy and distinctive internal losses. Measure how often both alternatives share the same transition records and how much the new scoring term covaries with the earlier evidence. No scores fed back to training.

Primary CPU jobs 2 CPUs 4 GiB 53s per role via cpujob, 13–22 CPU-s estimated vs 39667/68 13–15s, 3.1 GiB mapped RSS and 1.3 anonymous vs 2.5 and 1.08 historical. Supplement and fixtures 2 CPUs 5 GiB 55s per role and 3 GiB 36s fixture. Estimate 17–27 CPU-s and 3.6 GiB RSS including 1.2 GiB anonymous vs prior alias projections 9–10s .8–1.0 anonymous plus verification of issued scores and transition archive. Fixture 5–8s .6 GiB anonymous vs import 3s .45. Read only the sparse compared positions and original arrays. No new persistent data.

### 2026-12-12 · 39761 and 39762 signed decisions

[Receiver grade](../../data/tmp/discovery_event_grade_20261212/internal_loss/receiver/grade.json) 119d5a60ee7d9ad04b0859681d5480aedd8217088c112efff43d3503f02220d4. [Historical grade](../../data/tmp/discovery_event_grade_20261212/internal_loss/historical/grade.json) a886a4bcdb8d7324acb671fa9fd38fd73cc84ecee596628eaaac41c0ee3d0ea5. Both after 39745 issuance of all treatments. Transfer and catalogue joint use the same correction and original outside odds. Historical RR uses the fixed .85 member / .15 masked mix, subgroups and NLL the ordinary owner mean. [Raw acquisition search](2026-12-12_discovery_observed-internal-loss.md) has different candidates and reach.

| Reader | Supplied RR | Joint | Historical RR | Joint | NLL supplied | NLL historical |
|---|---:|---:|---:|---:|---:|---:|
| Repeat | .741944 | .778920 | .267572 | .537477 | 1.1142 | 4.4337 |
| Condition | .743392 | .780095 | .275100 | .538852 | 1.1049 | 4.4113 |
| Detection | .744914 | .781561 | .274742 | .540280 | 1.0963 | 4.3383 |
| Complete | .746663 | .783184 | .270257 | .533706 | 1.0947 | 4.3871 |
| Catalogue-trained | .744842 | .781891 | .272319 | .537673 | 1.1022 | 4.3854 |
| Complete, erased | .733225 | | .259065 | | 1.1588 | 4.5355 |
| Complete, reversed | .727661 | | .263745 | | 1.1826 | 4.3792 |
| Complete, restricted to internal channels | .741726 | | .271137 | | 1.1127 | 4.3825 |

Primary supplied Δ+.004718 [+.002339,+.007097], historical +.002684 [−.009328,+.014697]. Joint Δ+.004264 [+.002135,+.006394] and −.003771 [−.019952,+.012411]. Simultaneous 95% paired-family intervals over the original twelve contrasts per metric and role. Complete improved on condition +.003270 [+.001306,+.005234] supplied. Its advantage over detection +.001748 [−.000209,+.003706] was less clear. Reversing the observed sides cost .019002 [.015693,.022311]. Removing all transitions at fixed weights cost .013438 [.010797,.016079], and removing the three unsuppressed moments for each H state cost .004936 [.003059,.006814]. This last effect approximates the whole gain vs repeat. The restricted reader retains weighted proximity, polarity, energy and branch statistics, with smooth attenuation near the parent. This intervention cannot isolate an exact count of transitions from precursor peaks. It also changes the input distribution at fixed weights.

Firsts rescued/lost 398/281 supplied, 23/13 historical, and 341/230, 18/22 with joint offsets. Complete−repeat on historical partial K1 scan support n=129 +.01871 and joint +.02593, on full support n=663 +.00186 and −.00799. Masked C3 +.01321 and +.00565, heavy550_notwin −.00222 and +.00761. Supplied NLL improved .01951 [.01138,.02763], historical .04658 [−.04049,.13365].

### 2026-12-12 · 39797–99 transition redundancy

[Diagnostic](../../scripts/discovery/internal_loss_grade.py) 43b59a25 validates the [39123/24 support partition](2026-12-12_discovery_path-alias.md), original repeat and signed transition coordinates. Numerical variation vs 39313–14 reached .01246 supplied and .00345 historical. One supplied joint top-25 list changed two adjacent ranks, with no top-25 membership, first-choice or answer-rank changes on either panel.

Each comparison requires identical K1 peak sets. Union matches the complete set after adding both types of K2 product. Typed requires equality of each of the K1, K2 chain and K2 ring bitsets separately, including peaks that can be explained multiple ways. Full K1 aliases add equality of the original K1 descriptors. Within-owner pair AUC weights each rival equally then averages owners. Gains/losses use the wrong drawing occupying first on the losing side of a changed decision. Subsets overlap.

| Support | Pairs | Owners | Repeat → complete AUC | Firsts rescued / lost |
|---|---:|---:|---:|---:|
| Supplied K1 | 70,096 | 10,649 | .81130 → .81427 | 174 / 143 |
| Different union | 48,615 | 7,744 | .87768 → .88089 | 92 / 75 |
| Equal union | 21,481 | 6,830 | .71705 → .71979 | 82 / 68 |
| Typed | 14,524 | 5,584 | .68619 → .68766 | 53 / 47 |
| Typed + full K1 alias | 9,480 | 4,615 | .65892 → .66038 | 37 / 29 |
| Typed + different internal records | 2,594 | 1,066 | .77811 → .77868 | 8 / 13 |
| Historical K1 | 10,437 | 751 | .67280 → .67628 | 9 / 7 |
| Different union | 6,333 | 651 | .70348 → .71693 | 5 / 2 |
| Equal union | 4,104 | 654 | .63721 → .63150 | 4 / 5 |
| Typed | 3,131 | 606 | .62331 → .62104 | 4 / 5 |
| Typed + full K1 alias | 1,345 | 438 | .63445 → .63542 | 3 / 0 |
| Typed + different internal records | 1,081 | 275 | .58670 → .57179 | 1 / 5 |

Typed complete−repeat Δ+.00147 [−.00291,+.00584] and −.00227 [−.01692,+.01239], simultaneous over seven contrasts per cell. Mean answer−rival margin 1.380→1.398 and .750→.745. Joint AUC Δ+.00054/+.00305. On this support condition, detection, reversed, restricted and erased scored .68516, .68436, .68342, .68484, .68451 supplied and .62820, .61793, .62205, .62905, .62241 historical. No clear advantage over any of those variants here. Typed pairs account for six net firsts of 117 overall supplied. The complete−erased margin increment alone favors the correct drawing with AUC .53536/.48708. Its owner-weighted Pearson correlation with repeat minus transfer margins is .292/.237 on typed pairs, vs .462/.138 on all K1 ties.

Nonblank transition records matched as unordered multisets of paired endpoint byte vectors, retaining repetitions, disregarding atom numbering and ordering. 11,916/14,524 supplied and 2,050/3,131 historical typed pairs have the same multiset. Removing the first three of each H quartet changes these counts to 11,930 and 2,050. The same records can attach to different local chemistry. Unequal records still need not be chemically diagnostic. With different internal records the complete−erased increment alone favored the answer .61334/.54064, but the complete score changed AUC vs repeat only +.00057 [−.01226,+.01339] and −.01492 [−.05086,+.02103].

For evidence of repeated observations, invert the [byte companding](../../scripts/discovery/trajectory_ladder_marks.py) at half-byte bounds. A lower bound on summed weighted intensity exceeding the upper bound on the strongest pair proves at least two contributions on an oriented side. Admissible H windows are disjoint. This certifies multiple retained pair observations, which may share peaks or have coincidental spacing. On 80,745 supplied and 11,188 historical selected slots, 721,964/143,580 directed cut occurrences had nonzero weighted observations and 636,858/125,129 met the repeated criterion. Of these 296,244/67,215 were on cuts with neither side observed directly at K1. Both alternatives contained some repeated witness on 14,039/14,524 and 2,759/3,131 typed pairs, with a witness on only one alternative in just 27 and 13 pairs. Even requiring a cut with no direct K1 match left 12,639/2,511 shared and 115/31 unilateral. With repeated support on the answer and at most median absolute coverage (.6875/.5918 of retained peaks), Δ+.00170/−.00851 and 29/30, 1/2 firsts. Repeated support by itself has little power to discriminate these alternatives. Preserving the identity and compatibility of the ion endpoints would allow a different test.

Primary measurements 16.01/13.52 CPU-s, 2.99/2.45 GiB RSS, 1.25/1.11 anonymous. [Four fixtures](../../tests/test_discovery_internal_loss_grade.py) passed in 4.84s, .52 GiB anonymous. Supplement 16.03/11.28 CPU-s, 3.08/2.38 GiB RSS and .90/.98 anonymous. File-backed page cache reached 4.75 GiB on the supplied job from signed bridge, two-cut and transition reads. No additional persistent arrays.
