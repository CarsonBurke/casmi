---
date: 2026-12-12
line: discovery
arm: scan-mean-grade
status: completed
result: "40119/20 aligned−scan mean +.004279 [+.002470,+.006089] on 18,038 and +.003859 [−.003121,+.010838] on 845. Receiver alignment contributions +.00226 reliability and +.00202 assignment. Historical joint dominated by scan-average reliability."
topics: inverse, architecture, eval-protocol, dev-panels, spectrum-density
code: scripts/discovery/event_grade.py, scripts/discovery/scan_mean_grade.py
scratch: data/tmp/discovery_event_grade_20261212/scan_mean/
---

## 2026-12-12 · Can the model still discriminate if context is identical across the scan?

Search for scan-mean and scan-marks-grade located [39963 fit](2026-12-12_discovery_scan-marks.md), [40065/66 chemical geometry](2026-12-12_discovery_scan-marks-grade.md) and the independent [raw intervention](2026-12-12_discovery_observed-scan-mean.md). Against the previous cross score .651/.795 of the squared change in centered chemistry was in the direction of an owner-specific rescaling. Yet within-scan reversal damaged pair ranking. Test whether averaging the learned 39963 representation within scans preserves the gain while limiting distribution shift relative to reversal and erasure.

Both issues signed before any grade. Reuse [event grade](../../scripts/discovery/event_grade.py) on the same receiver 18,038 and historical 845. Primary complete minus scan mean. Forecast +.0030 receiver [+ .001, +.005 expected], +.001 historical transfer. Predict scan mean beats owner mean by .0005 receiver, and joint quality alignment contributes at least two-thirds of the measured gain. The chemical scale and pair AUC should be closer to complete under scan mean than under erasure. No held data, decision tuning or raw re-nomination.

For a two-factor diagnostic let 00 be both responses set to their scan means, 10 quality aligned, 01 assignment aligned, 11 complete. Report mean marginal contributions equally averaging the two orders of introducing aligned information, their interaction and simultaneous intervals. Evaluate these on reciprocal rank and NLL, owner weighted on supplied, historical .85/.15 primary rank as before. Inspect omitted-support strata at matched scan counts. Verify scan vs owner mean on single-scan menus and issue drift against 39983. Any discrepancy may be numerical, so measure ordering and target changes too.

Each grade via cpujob 2 CPUs 4 GiB cap 65s. Estimate 18–28 CPU-s, 3.5 GiB RSS and 1.7 anonymous vs 39998/99 16.58/14.85 and 3.04/2.41 RSS, 1.22/1.00 anonymous plus ten arm slots and more contrasts. Shared diagnostic per role 2 CPUs 4 GiB 48s, 14–22 CPU-s 2.7 GiB RSS 1.2 anonymous vs 40065/66 ~18s 1.58/2.45 RSS. Single fixture 2 CPUs 3 GiB 25s estimated 5–7 CPU-s .6 GiB anonymous vs 40061. No new persistent arrays or GPU work.

### 2026-12-12 · 40111 fixed interventions, 40119/20 grades

The [interventions](../../scripts/discovery/scan_mean_issue.py) change only the two learned activations of one fit. Every condition keeps the same observed peaks, chemistry, active options and outside odds. RR through 25. Primary historical .85 member / .15 masked C3, diagnostic cohorts and log loss unweighted. Joint denotes the alternative catalogue-aware base offsets. The 39963 complete fit is fixed throughout.

| Reliability / assignment | Receiver | Joint | Historical | Joint | Receiver NLL | Historical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both aligned | .744636 | .781539 | .275852 | .559872 | 1.09660 | 3.91962 |
| Both reversed | .738174 | .776536 | .272158 | .557169 | 1.12454 | 3.89934 |
| Both owner mean | .738099 | .776039 | .270495 | .560460 | 1.12344 | 3.83999 |
| Both scan mean | .740357 | .777897 | .271993 | .562176 | 1.11352 | 3.88956 |
| Aligned / scan mean | .742584 | .780083 | .277100 | .559717 | 1.10643 | 3.92656 |
| Scan mean / aligned | .742350 | .779311 | .271170 | .564070 | 1.10246 | 3.88260 |
| Aligned / erased | .742030 | .779228 | .270412 | .555979 | 1.12278 | 3.94351 |
| Erased / aligned | .741063 | .778216 | .271351 | .527580 | 1.15436 | 4.97253 |
| Scan mean / erased | .738413 | .776429 | .263382 | .555216 | 1.13356 | 3.92263 |
| Erased / scan mean | .738161 | .775899 | .269848 | .526794 | 1.17110 | 4.99146 |
| Both erased | .733007 | .770476 | .266131 | .521994 | 1.23249 | 5.01891 |

Paired family 95% simultaneous intervals across 34 registered contrasts. Aligned−scan mean +.004279 [+.002470,+.006089] and +.003859 [−.003121,+.010838]. Joint +.003643 [+.001886,+.005399] and −.002304 [−.014092,+.009485]. Scan mean−owner mean +.002258 [+.000798,+.003717] and +.001498 [−.005762,+.008758]. Owner mean−erased +.005092 [+.001998,+.008185] and +.004364 [−.014017,+.022745]. At equal K1 coverage, aligned−scan mean pair AUC +.002405 [+.000426,+.004383] supplied, and +.004479 [+.001366,+.007592] at exact K1 aliases. Historical +.000355/+.003867 remain unresolved.

### 2026-12-12 · 40148/49 branch effects

[Attribution](../../scripts/discovery/scan_mean_grade.py) averages the marginal effect of each branch over the two orders of replacing the other. For interaction use 11−10−01+00. Repeat the construction on erased→scan mean and erased→aligned endpoints, nine simultaneous family intervals per metric and base offset. These are interventions on learned signals, distinct from comparing independently trained architectures.

| Scan mean to aligned | Reliability RR | Assignment RR | Interaction RR | Reliability NLL | Assignment NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Receiver | +.002257 | +.002022 | +.000059 | −.00647 | −.01045 |
| Receiver joint | +.002208 | +.001435 | +.000042 | −.00599 | −.00911 |
| Historical | +.004894 | −.001035 | −.000425 | +.03701 | −.00695 |
| Historical joint | −.003328 | +.001024 | −.001739 | +.02347 | −.00517 |

Receiver reliability alignment band [+.001027,+.003486], assignment [+.001124,+.002921]. Joint [+.001034,+.003381] and [+.000619,+.002251]. Reliability alignment accounts for about 61% of receiver joint gain, under the predicted two-thirds. Historical joint erased→scan mean reliability contribution +.03430 [+.01658,+.05203], NLL −.88235 [−1.12741,−.63729]. Scan mean→aligned reliability worsens NLL +.02347 [+.00160,+.04534]. This supports testing separate calibration for global acquisition conditions and deviations at each ion.

On owners with omissions matched by number of scans as in 40065/66, transfer alignment gain high vs lower omitted direct recurrence +.00341 vs +.00585 supplied and +.00732 vs +.00350 historical. Joint +.00375 vs +.00641 and −.00213 vs +.00419. The centered chemical increment RMS goes 7.39→5.02→5.77 receiver and 10.10→5.52→6.41 historical from erased to scan mean to aligned. Pure chemical pair AUC goes .97863→.98039→.98110 and .76338→.76685→.76905. The complete−scan mean change is 55%/81% explained by positive owner-specific rescaling in squared energy terms, a geometry diagnostic only.

Control replays of complete, erased, reverse, cross, repeat and the three available joint counterparts against 39983 have zero changed firsts, answer ranks or top-25 sets. One complete and two reverse top-25 orders differ on receiver and one reverse order on historical. Maximum absolute drift .01355/.00544. Mean scan vs mean owner bitwise equal on 506/225 single-scan menus with either base.

Receipts `61dfa6cce89d6fd2308d2368a5c36a15a7156d92d5856cab6199cda1b346b4ae` and `6f6b588511b37784a2bd800d28996f6531dcc81b3c85e4ab7a425da8e5f58687`, 3,678,749 bytes total. Grades 16.50/13.77 CPU-s, 3.29/2.48 GiB RSS and 1.50/1.07 anonymous. 40147 [three tests](../../tests/test_discovery_scan_mean_grade.py) passed, 4.43s .54 anonymous. 40148/49 11.92/11.41 CPU-s, 1.69/2.46 RSS and 1.23/1.09 anonymous.
