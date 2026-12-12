---
date: 2026-12-11
line: board
arm: forecast-challenge
status: completed
result: "26/40 within-family public gains fall below the recovery model’s lower bound under ±.003 jitter, 24 even with free common damage. Alternative public forecasts .500 Direct and .506 redesign, subjective P≥.650 of 2.64% for the redesign."
topics: board-probes, eval-protocol, dev-panels, prior-shift
code: scripts/discovery/forecast_challenge.py, tests/test_discovery_forecast_challenge.py
---

## 2026-12-11 · Can the forecast survive arbitrary changes in candidate coverage?

### Before the calculation

The [scorecard](../reports/forecast-scorecard-2026-12-11.md) implies +.06018
public on +.02474 development. Records search found [22 scored releases](2026-12-11_board_blind-replay.md),
[40 within-lineage comparisons](2026-12-11_board_paired-deltas.md), a
[scope mismatch](2026-11-28_kaggle_active-v7-board-autopsy.md) and
[historical evidence against class reweighting](2026-12-11_board_target-premise.md).
No earlier test of the scorecard's ratio of gross recoveries was found.
Release outcomes were already visible. This retrospective check tests a
transport assumption, without asserting the interventions match a future model.

Use the same 22 historical public points and exact 845-owner development
means as the family replay. For every within-family pair, designate the
higher development score the challenger without looking at public order.
Check all 40, report separately where both conditions match, and show the
two latest families and their pooled cross-family comparisons. The pairs
are dependent. Report a sensitivity to the public rounding window (.0005)
and to ±.003 on each endpoint plus ±.00005 on each development value.

Grant each pair its **own effect size**, independently arbitrary retained
support on both panels, and the same .007 fraction of prior credit lost.
Only tie the ranking recovery rate to the admission-credit rate with the
[forecast ratio](2026-12-11_discovery_optimum.md). With development score x,
public score y, challenger development z and damage h, gross recovered per
available development point is g = (z − (1 − h)x)/(1 − x). It must lie
between the two rates. If ranking recovery is k times admission credit,
the gross public fraction must therefore be in [g/k, k g], regardless of
either shortlist's support. Intersect with unit recovery. Also relax h to
any common nonnegative damage fraction up to one, preserving the lower
inequality. Count forced misses even when public and offline order agree.
Compare the implied 2.43 multiplier, .25 delta and no change by absolute
and squared errors. Count whether the historical uplift clears the slope
needed to take .5078 past v13 under the registered development projection.

Expect at least a third of the 40 to fall outside even the loose interval,
including some directionally correct gains. If .25 has lower error than the
scorecard multiplier on both within-family and latest eight comparisons,
keep .25 as my own mechanism-agnostic transfer judgment. For Direct take
the median quarter-delta forecast inside each of the two latest families
and average those two medians. Keep both tunings and every failed release.
Show the measured prior-cleared C2 stress from the published
[Direct aggregate](2026-12-11_v34_slate-judge.md) separately, including its
relative transfer from the two v31 variants. Different priors and frozen
shortlists make this a sensitivity only. Quote subjective tail probabilities
using a Student t with four degrees of freedom and scale .05286, the earlier
held-family RMS error. Its SD is larger than that error to allow for model
uncertainty. No fit to historical residuals, no precision claim.

Read only three published aggregate JSON files. No individual outcomes,
reserve, test, models or new grades. For each of one CPU fixture and one
calculation, allow a second pass on correction, 2 CPUs, 2G cap, 28s wall,
zero GPU. Minimum .2 CPU-s and .08 GiB for small-array imports and file
checks. Forecast .6–3 CPU-s (.00084 CPU-h) and .25 GiB RSS. Print results
for recording here without retaining new data.

## 2026-12-11 · Historical falsification and alternative forecasts

**I would retain the development target and discount the projected public
gain.** The 40 within-family comparisons averaged +.02545 development,
close to the redesign's proposed +.02474, and +.00275 public. The scorecard
requires +.06018 public. Varying support alone leaves its redesign between
.54229 and .58710 at the stated rates and Direct anchor, always above v13.
The fragile premise is how much of the extra public loss can be recovered.

For k = 2.17803, the public prediction interval before rounding runs from
(1 − h)y + (1 − y)g/k to (1 − h)y + (1 − y)min(1, kg). Minimize the lower
bound over h at either zero or (1 − z)/x when freeing common damage.
The bounds allow each comparison a different effect size. Rounding is
allowed independently on all four score endpoints.

| Comparisons | N | Public gain > 0 | Below bound at ±.0005 | Below at ±.003 | Of these with positive gain | Below with free h at ±.003 |
|---|---:|---:|---:|---:|---:|---:|
| Within a family | 40 | 23 | 30 | 26 | 10 | 24 |
| Same family and evaluation condition | 35 | 20 | 25 | 22 | 8 | 20 |
| All pairs among latest eight | 28 | 19 | 24 | 21 | 12 | 15 |

No gains exceeded the upper bound. Even the improvement from v7-fix to
v13 shipped, +.052025 development and +.011 public, falls below the
minimum +.04192 at ±.003 or +.04078 with free damage. Of the 40 increases
in development score, 11 carried more than .85677 public points per point
of development, the slope needed to pass .529 from .5078 at this projected
gain. Seven of the 28 latest comparisons cleared it.

| Public change prediction | Within family MAE / RMS | Matched MAE / RMS | Latest eight MAE / RMS |
|---|---:|---:|---:|
| No gain | .02750 / .03592 | .02917 / .03769 | .05096 / .06335 |
| .25 × development gain | .02637 / .03475 | .02745 / .03573 | .04546 / .05655 |
| 2.43207 × development gain | .06178 / .08273 | .05467 / .07313 | .11472 / .13542 |

The fixed 2.43207 slope is a sensitivity at the scorecard's particular
starting point. The earlier test of bounds allows much more freedom.
The sets overlap, share releases and include changes in model, training
exposure and serving. No significance level or independent forecast
accuracy follows. A redesign that solves the public distribution shift
could do better than those comparisons.

### Direct sensitivity

The [37032 comparison](2026-12-11_v34_slate-judge.md) gives .80738 C2
for Direct and .55467 after clearing search priors. Apply the earlier
paired C2 scale .50522 to the cleared difference, keeping each baseline's
public point. Use .79 support to project the same gross rates.

| Public anchor | Direct | Redesign, same fractional recoveries | Redesign, .25 × development gain |
|---|---:|---:|---:|
| Scorecard | .50780 | .56798 | .51399 |
| v13 cleared C2 .66749 | .47200 | .53846 | .47819 |
| Mean of v31 cleared C2 .62831 and .65232 | .44773 | .51844 | .45392 |

The prior removals differ and frozen proposals still encode selection.
These are downside scenarios only. In particular, treating the v31 mean as
a reliable floor could change the release decision.

### My forecasts for the first qualifying results

The .25 slope passed the stated error rule and only narrowly improved over
zero. The two family medians for Direct were .52328 and .47634. Averaging
them and retaining the scorecard's development projection gives the following
subjective probabilities under the stipulated t distribution.

| Public result | Point | P above .529 | P at least .650 |
|---|---:|---:|---:|
| Direct | .49981 | 30.51% | 2.34% |
| First complete redesign | .50600 | 34.29% | 2.64% |

I would require evidence that the gain persists on training-excluded,
served inputs with matched prior interventions before favoring a release.
The .812 development projection alone would not establish that.

### Reproduction

Run `.venv/bin/python -m scripts.discovery.forecast_challenge` through
cpujob with the budget above. Three SHA-checked aggregate inputs were the
historical table 08df42f6, loss atlas 7e93f646 and combined slate judge
d94f68c6. No persistent output. CPU job 37829 had six passing fixtures and
one synthetic regression outside the development-increase precondition
(.393 CPU-s, .090 GiB RSS). Raising the minimum synthetic recovery rate
from .05 to .16 kept all generated cases within scope. Job 37832 passed
all seven (.335 CPU-s, .089 GiB RSS). Job 37833 failed in the shell
wrapper before running Python. Job 37835 ran the calculation once
(.335 CPU-s, .094 GiB RSS by casmi.usage). Neither correction changed the
historical calculation.
