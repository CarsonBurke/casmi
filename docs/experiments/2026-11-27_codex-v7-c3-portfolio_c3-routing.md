---
date: 2026-11-27
line: codex-v7-c3-portfolio
arm: c3-routing
status: completed
result: True v7 routing captures 408 vs 357 strict parent absences at 50%, but 679 admitted queries lack matched draws. Available-tape MRR is .69185/.65971 strict/disjoint vs active V2 .70935/.68319, and missing-action bounds span V2.
topics: c3-absent-truth, eval-protocol, shortcut-leakage, metric-key
code: scripts/v7_c3_portfolio/route.py
scratch: data/tmp/codex_v7_c3_portfolio_20261127/route
---

## 2026-11-27 · Fixed-budget routing and available-tape replay

The historical `legacy_absence` comparator in the
[four-engine routing read](2026-11-26_codex-4eng-regime_c3-absence-routing.md)
uses the frozen Stage 3 V2 no-RAG probability in
[the gate builder](../../scripts/editsearch/c3_w1_gate_replay.py).
Its v7 label does not match the archived inputs. The active R5
bundle uses that V2 router and the writer-plus-Omni risk-2 issue
policy. Its [W1 active comparator](2026-11-26_codex-c3-active-v6_qualification.md)
uses the archived physical Omni K16 prefix, retains its held
writer slot plan, and qualifies the suffix by family-fold
calibration. Reproduce .709353 strict and .683187 disjoint at
50% before interpreting substitution.

Compare the actual signed E2E v7 W1 absence probability
(library context retained) with the active V2 gate. Pick 550,
825, and 1,375 out of 2,750 queries by descending finite
probability and ascending qid. Freeze exact 20%/80-draw prefix
and 512-draw suffix recipes and the 16-key verifier cap.
Keep the 2,736 strict and 1,713 disjoint denominators.
Preserve the measured acquisition guard and exclude the
15 audited selection-exposed suffix queries. Archive support
requires the exact query in the same historical draw tier.
Cross-tier arrivals and unseen queries get intact +2q in the
available-tape replay. Compute distinct overlap, captured
full-parent absences, calibrated issue reach and per-budget
RR. An additional top-512 blind-writer reach projection
remains separate from the budget-matched K16 experiment.

For shared prefix rows, hold the archived family-OOF writer
counts and slots fixed and retain the physical Omni K16 key
ranking. That report is an archived W1 comparator for the
live aggregate prefix. For supported shared suffix rows,
apply the same active Omni risk-2 family-fold models using
the new router's actual probability in both candidate and
query covariates. Compare a rank-only sensitivity passing the
old V2 probability to both covariates. A supported request is
independent of its prediction or its outcome. Bound an
unseen guard-admitted action by no insertion or the worst
legal three-key slot-one insertion on parent-present queries.
On parent-absent queries the ceiling is one correct slot-one
issue. Bounds are conditional on the declared acquisition
and lineage guards. Preserve the fixed exact-key guard for
every known issue and export full per-query issue actions.

Predict v7 routing enriches parent absences at 20%, while
available matched draw coverage drops enough to make the W1
MRR comparison ambiguous before fresh decoding. Predict the
probability-feature sensitivity changes at least one shared
suffix decision. No new GPU or fit. Analytic floor one
1.37M-row parent score and exact tie-geometry pass, one
351,632-row signed v7 projection, small guarded candidate
features over the five family models and fixed-budget
reductions. Budget 45–100 CPU-s, 1.4–2.3 GiB peak anon,
4.5 GiB inclusive cap, three slots, 220 wall-s, 0 GPU-s.

Before the replay, verify stable finite ordering and exact-tier
fallback, blocked positives and vetoes on small fixtures in
`tests/test_v7_c3_route.py`. This adds under 10 CPU-s without
changing the replay cap.

## 2026-11-27 · Held routing and available-tape results

The signed v7 receipt covers the same 351,632 physical candidate
identities and 2,750 acquisitions and binds the with-library
checkpoint. Replay reproduced the archived V2 per-query 20%
prefix RRs to 1e-14 and the archived family-held Omni suffix
action table exactly. The 50% active reference repeated at
.709353 strict and .683187 disjoint. The +2q starting score and
metric-key tie geometry were held fixed.

| Route budget | All-query V2/v7 overlap | Strict shared tier | V2/v7 strict selected parent absences | V2/v7 with frozen blind top-512 reach | v7 admitted no same-tier tape (parent absent) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20% (550) | 261 | 261 | 214 / 266 | 172 / 200 | 234 (89) |
| 30% (825) | 424 | 294 | 267 / 312 | 217 / 239 | 371 (118) |
| 50% (1,375) | 841 | 552 | 357 / 408 | 274 / 307 | 679 (169) |

The 30% and 50% strict comparisons contain 130 and 288 cross-tier
requests respectively. The blind top-512 counts show coverage of
an independently archived writer draw pool. The held K16 result
uses only tier-matched generation and verification trajectories.
At 50% 544 strict v7 requests had an available matched plan and
359 issued, compared with 1,356 available and 834 issued for V2.

| Budget | V2 strict / disjoint | v7 route and calibrated probability strict / disjoint | v7 route and V2 calibration strict / disjoint | v7 strict bounds | v7 disjoint bounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20% | .692214 / .661369 | .684738 / .652081 | .684738 / .652081 | [.65472, .71727] | [.61343, .70053] |
| 30% | .700147 / .672080 | .687555 / .655125 | .687494 / .654736 | [.63576, .73068] | [.59039, .71759] |
| 50% | .709353 / .683187 | .691853 / .659712 | .692562 / .660184 | [.58618, .75362] | [.52536, .74553] |

The 50% available-tape difference is −.01750 strict
(family-paired 95% interval [−.02254, −.01291]) and −.02347
disjoint. Every matched plan kept top-25 incumbents in the top
25, including all C1 and C2 cases. Changing the suffix's
calibration covariate to v7 probability changes the issued keys
or slots for 27 queries at 30% and 84 at 50%. The 20% prefix has
no such covariate substitution because its archived held slot
plans are frozen. V7 sends more room to parent-absent truths in
the observed roster at all three budgets. Each missing-action
interval includes the V2 comparator, so this replay does not
resolve which router ranks better given a complete matched tape.

CPU job 27446 completed the replay and two directed fixtures in
12 wall-s, with 1.17 GiB peak sampled cgroup anonymous memory
and 1.45 GiB inclusive cgroup peak. The replay region used 3.18
CPU-s. The signed `route/report.json` binds five output tables
under the scratch path above. `actions.parquet` contains the
complete strict roster for each policy and budget, with exact
issued keys and slots. `suffix-probabilities.parquet` and
`suffix-costs.parquet` retain held calibration and insertion
geometry, and `scores.parquet` and `router.parquet` retain the
per-query outcomes and exact route order.
