---
date: 2026-12-12
line: discovery
arm: scan-marks-grade
status: completed
result: "39998/99 supplied complete−cross +.003581 [+.001485,+.005677], joint +.002831 [+.000819,+.004843]. Quality-only recovers most receiver gain. Historical 845 joint .54819→.55987 Δ+.01168 [−.00593,+.02930]."
topics: inverse, architecture, eval-protocol, dev-panels, spectrum-density
code: scripts/discovery/event_grade.py, scripts/discovery/scan_marks_grade.py
scratch: data/tmp/discovery_event_grade_20261212/scan_marks/
---

## 2026-12-12 · Can neighboring scans distinguish assignments?

Search for scan-marks and cross-formula-grade located [39963 training](2026-12-12_discovery_scan-marks.md), [39873/74 controls](2026-12-12_discovery_cross-formula-grade.md) and [acquisition statistics](2026-12-12_discovery_path-scan-context.md). Both 39983 decisions sealed before evaluation. Compare complete−cross, quality-only and assignment-only, joint_activity with and without measured context, reversal within each scan and erasure. Use all [issuer comparisons](../../scripts/discovery/scan_marks_issue.py) and the same [independent supplied judge](../../scripts/discovery/event_grade.py) on receiver 18,038 and historical 845. Preserve all original offsets, positions and null odds. No raw re-nomination, adjustment of scores, held data or leaderboard estimate.

Original prediction .783 receiver joint, +.009 on multiscan. Expect aligned−cross +.002 on supplied RR, driven by strong omitted support beyond quality alone. Predict reversal hurts at least .005 more than erasure if assignment alignment matters, less if the gains are broad owner calibration. Test erasure and reversal on owners where the omitted signal can be distinguished from the number of scans and on same-coverage pairs. Distinguish any baseline reissue drift from answer moves.

Each primary via cpujob 2 CPUs 4 GiB cap 54s, 14–22 CPU-s, 3.2 GiB RSS 1.4 anonymous vs 39873/74 15.77/13.52s 3.01/2.44 RSS and 1.21/.98 anonymous. Additional exposure diagnostics 2 CPUs 4 GiB 41s per role estimate 10–16 CPU-s 2.6 GiB RSS 1.2 anonymous vs 39903/04 10–11s and signed features, fixture 3 GiB 24s ~5s .6 anonymous vs 39928. No new persistent tables or GPU work.

### 2026-12-12 · 39998/99 issued controls

Receiver 18,038 single-composition menus. Historical 845 uses archived offers including 759 heterogeneous menus and 792 answers retained. Reciprocal rank through position 25. Primary historical .85 members / .15 masked C3 and unweighted diagnostic subgroups. Complete and quality-/assignment-only models use either transfer offsets or the same chemical increment on catalogue-aware joint offsets. Reverse and erased are interventions on the frozen complete fit with transfer offsets.

| Fit | Receiver | Joint | Historical | Joint | Receiver NLL | Historical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross | .741055 | .778709 | .276930 | .548190 | 1.11787 | 4.10536 |
| Quality | .744377 | .782008 | .277037 | .555703 | 1.09880 | 3.90059 |
| Assignments | .743214 | .780848 | .277852 | .557146 | 1.10545 | 4.02435 |
| Complete | .744636 | .781539 | .275852 | .559872 | 1.09660 | 3.91962 |
| Marginal | .740845 | .777185 | .270068 | .544223 | 1.11443 | 4.23609 |
| Joint activity | .743651 | .780856 | .275519 | .548355 | 1.09530 | 4.07611 |
| Erased | .733007 | | .266131 | | 1.23249 | 5.01891 |
| Reverse | .738174 | | .272158 | | 1.12454 | 3.89934 |

Paired family 95% intervals simultaneous across fourteen contrasts per population. Complete−cross +.003581 [+.001485,+.005677] and −.001078 [−.012278,+.010122]. Joint +.002831 [+.000819,+.004843] and +.011682 [−.005931,+.029295]. Complete−quality only +.000259 [−.001342,+.001859] and −.001186 [−.009474,+.007103]. Measured context at integrated activity +.002807 [+.000639,+.004974] and +.005451 [−.007013,+.017915]. Erasure costs .011629/.009720 and reversal .006462/.003694. The ordering of degradation reverses my prediction. Reversal even improves historical log loss a little.

Complete−cross rescues/losses of firsts 306/223 and 9/12, 120/96 and 3/4 with identical K1 peak coverage. Joint 268/208 and 29/18, including 111/91 and 9/5 at equal coverage. Joint NLL .959160→.940492 and 3.180175→3.042020. Historical joint Δ+.04304 on 79 heavy non-twins, +.01507 on 559 C2, −.01124 on 48 C1 and +.00430 on masked C3. Receiver multiscan Δ+.00347 on 17,532 vs +.00742 on 506 singles, transfer offsets. In historical −.00365 vs +.00436. This weakens a simple explanation based on more measured events.

### 2026-12-12 · Follow-up on calibration and repeated observations

Use the signed 48-field scan statistics, comparing any omitted peaks vs none and high omitted direct recurrence on at least half of the retained anchors. Match high vs lower recurrence by the same number of scans and only where peaks were omitted. Check whether the direction of the chemical preference actually changed between rescued firsts and the true answer, its scale without offsets and within-chemistry pair accuracy. Shared follow-up with [40014/16](2026-12-12_discovery_residual-background-grade.md) on these same supports, separate score changes only. Predict <.5 correlation of their centered chemical changes and less than half of rescued firsts common, consistent with different mechanisms. Predict erasure changes effective evidence scale more than reversal. Combined job 2 CPUs 4 GiB 45s per role, ~14–22 CPU-s 3.1 GiB RSS, 1.3 anonymous against the earlier budget plus loading the other issue, avoiding another full pass over authenticated controls.

### 2026-12-12 · 40065/66 diagnostics

[Signed scan feature and matched preference audit](../../scripts/discovery/scan_marks_grade.py). Omitted direct support means positive calibrated kernel weight at that anchor from another scan outside the 96 retained measurements. Receiver 959,529/1,693,564 anchors, historical 17,348/68,673. Condition on queries with omissions. Partition by at least half the anchors having such a witness. Compare within equal scan counts, weighting each count in proportion to the smaller group there. Receiver 27 counts, total overlap 4,190. High vs lower support complete−cross +.00246 vs +.00426, joint +.00211 vs +.00601. Historical five counts and 157 overlap, −.00098 vs +.00001, joint −.00889 vs +.00422. No clear concentration on rich recurrence. These observational strata also differ in chemical difficulty and measurement conditions.

Subtract fixed transfer offsets and center the chemical increment within each owner. The fraction of squared change explained by a nonnegative rescaling of the comparison vector is computed by projection within each owner. No labels enter that projection and no rescaled predictions are graded. Against cross the fraction is .651/.795, against reverse .452/.759 and against erased .790/.957. RMS across all candidates goes from 4.98/6.42 for cross to 5.77/6.41 complete, 5.01/5.43 reversed and 7.39/10.10 erased. A common scale can change ordering against fixed offsets as well as confidence.

Pure chemical correct-vs-rival pair accuracy averaged within each reached owner then across owners goes .98060→.98110 / .76595→.76905. Erased .97863/.76338. Among the 306/223 rescues/losses of firsts against cross, 70/45 reversed which drawing the chemical increment alone preferred. The remainder kept the same chemical direction and changed its strength against transfer. Historical 2/4 reversals among 9/12. Complete vs reverse improves equal K1 coverage pair AUC by .003205 [+.001046,+.005363] on receiver, and exact K1 alias AUC by .004139 [+.000552,+.007726]. Historical corresponding +.000007 and +.002744 remain unresolved. Aligned measurements contribute local ordering information even though the erased response is dominated by scale.

Relative to [40014/16](2026-12-12_discovery_residual-background-grade.md), the centered changes from cross have cosine .299/.185. Correlation of per-owner RR changes .317/.473. Shared first rescues 105 and 3, shared losses 59 and 8, or 105 and 14 rescues and 47 and 4 losses at joint offsets. This leaves distinct changes for a joint design to test. No combining of fitted model outputs.

39998/99 grade receipts `19c150c8c91ac369684aeeb75efb2394748b52dce25e23ca9b0670870aaae530` and `1ed7998873b1066178106937ee0e683dc21b82e43045d26530a442158ed866a8`. 1,989,495 bytes. Reissue vs 39873/74, cross and repeat controls, maximum nondeterministic shift .01021/.00544. One changed receiver top-25 set on cross, zero first or answer rank changes on all four controls. Grades 16.58/14.85 CPU-s 3.04/2.41 GiB RSS 1.22/1.00 anonymous. 40061 [four fixtures](../../tests/test_discovery_scan_marks_grade.py) passed, 4.09s .49 GiB anonymous. 40065/66 shared audit 18.09/18.31 CPU-s 1.58/2.45 RSS 1.08/1.07 anonymous.
