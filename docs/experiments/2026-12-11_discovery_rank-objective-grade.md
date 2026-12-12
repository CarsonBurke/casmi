---
date: 2026-12-11
line: discovery
arm: rank-objective-grade
status: completed
result: "37994, 839 held libraries. Full .786137 vs conditional .786987, Δ−.000850 simultaneous 95% [−.008747,+.007047]. Reach .939894, .141591 loss within formula, of which .093091 on C2. Utility vs retained +.000952 and +.002414."
topics: writer, neural-ranker, forward-model, eval-protocol, metric-key
code: scripts/discovery/rank_objective_grade.py
scratch: data/tmp/discovery_rank_objective_grade_20261211
---

## 2026-12-11 · Independent grade of ranking objectives on fixed v8 evidence

### Before grading

Records search found [37958](2026-12-11_discovery_common-choice-grade.md) at .786987 for conditional versus .785819 for Direct + N and .781177 for Direct on 839 held-library development owners. Conditional promoted two of 31 exclusive answers. [37849](2026-12-11_discovery_rival-ceiling.md) used labels to measure potential from conditional selection, [37838](2026-12-11_discovery_rival-field.md) showed a gap between ordinary folds and held libraries. No earlier rank-objective record appeared. The question is how much of the remaining ranking gap can be closed by a different fitting target and measured competitor features. The lead owns the ranker design, objective specification and idea. This judge independently checks the controls and the accounting.

**Fixed grade.** Only the refit 839 roster from 37958 after excluding all six owners in three V5-contact families. All 52 misses stay in. Preserve all issued positions, retained unsupported answers and fallbacks. Recover the signed observations and numerical inputs with the frozen 37958 reader. Pass only v8 to the ranker. Freeze design before ledger attachment. Rebuild Direct and Direct + N from their matching archived fits. Refit the identical conditional baseline. Require all three order digests and every shared cell, and compare conditional parameters to 37958. Remove the entire receiving family across library boundaries on every fold. Profiles, coefficients and labels from receiving owners do not enter training. All observations are exposed development. No fresh offer generation, protected set, submission or policy selection.

**Primary comparison.** Whole-library full minus conditional on expected RR@25 in the .85 members and .15 masked mix. Ordinary panel folds are secondary. For each split compare retained, rr, context, ions, full, full_rr, without_origin and neutral_e against conditional. Also compare rr−retained, full_rr−full, full−context, full−ions, full−without_origin and full−neutral_e. No cross-split pairs or added control contrasts. Use the 37958 bootstrap, 8,192 paired draws over 578 merged families conditioning on the fitted outputs, simultaneous 95% over the 28 exact comparisons and pointwise for cells with at least 20 families. Keep utility scores for ranking only, with no probability comparison.

**Accounting.** Decompose unit credit in each cell and exact into unattainable answers, retained outside first 25, rank loss within paid slots and measured credit. Account for ties crossing the cutoff. Measure gross gains and costs separately, with net compared against the paired grade. Also report expected and literal firsts, paid counts, writer-exclusive and shared NP results and contribution to the exact changes by the four disjoint 37958 groups. The truth-available ceiling is a diagnostic and never enters fitting. The prior 569/604 and 218/235 retained counts imply an exact ceiling of .939894, .152907 above conditional. A loss between this ceiling and a ranker can include intrinsically ambiguous competitors and unmeasured acquisition effects.

**Predictions.** I expect full .789 exact, .636 masked and 3/31 exclusive firsts on held libraries. Subjective 60% that full beats conditional, 45% that full_rr beats full. A utility surrogate can sharpen a very close contest but give little useful slope to the long tail. Expect keeping all competitors while removing the outside event alone to change exact by less than .003. These are judgments before reading any new model outcome.

**Compute.** Synthetic tests via CPUjob 1 CPU, 2G, 29s, .8–5 CPU-s / .45 GiB RSS against .6 CPU-s / .20 GiB import and NumPy fixture floor. One integration fixture after model freeze under the same budget. Estimate one grade at 7–29 CPU-s (.0081 CPU-h), 1.2 GiB RSS, .9 GiB anonymous, floor about 4 CPU-s and .75 GiB for the immutable reconstruction, 13 fold fits and bootstrap from 37958. CPUjob 2 CPUs 3G 59s with one BLAS thread. Revisit this before launch against actual ion reader and utility costs. No GPU. Require explicit GO on the exact model and ion digests before the single grade. Keep only its aggregate receipt.

### 2026-12-11 · Scope expansion before any model run or custody test

The [lead design](2026-12-11_discovery_rank-objective.md) adds full_retained to hold observation support constant for the larger model, unranked and unpriced to separate the inherited order from source effects. Add these three against conditional and include full_rr−full_retained, full−unranked, full−unpriced. This fixes 20 contrasts per axis, 40 simultaneous exact contrasts total. Predictions before seeing outcomes are |full_retained−full| <.003 and unranked worse than unpriced in the .85/.15 objective. The same 37958 physical preimage includes v10_48 only for hash verification. Only the v8 member enters the ranker. Bind the [37962 native neutral intervention](2026-12-11_discovery_common-e-channel.md) and [37918 ion arrays](2026-12-11_discovery_rival-ions.md) separately. Measured ion summaries include native E in their opponent weights. Holding them fixed while feeding neutral E elsewhere isolates the latter paths only. The numerical design remains frozen before any outcome ledger.

Integration fixture now includes a Numba kernel. CPUjob one CPU 3G 46s, predicted 3–12 CPU-s / 1.15 GiB RSS against roughly 2 CPU-s / .65 GiB imports, compilation and one 620-owner fit. Test via the real training function using only a deterministic synthetic menu with synthetic neutral and ion coordinates. No physical data reads. Real read to be recosted after the fixture.

### 2026-12-11 · Custody and integration before GO

[Judge](../../scripts/discovery/rank_objective_grade.py) aae1fe78. 37980 passed [five synthetic tests](../../tests/test_discovery_rank_objective_grade.py), .849 CPU-s and .301 GiB process RSS. They cover exclusive exposure of v8 to the model, the 20-pair registry and two axes, family removal in fitting, a tie spanning ranks 25 and 26, unavailable answers, gross versus net arithmetic with a nonrepresentative group mix, utility diagnostics, and changes to the prior controls.

37984 passed the [production-width integration fixture](../../tests/test_discovery_rank_objective_grade_integration.py) at model 3e0e3497, 4.25 CPU-s and 1.018 GiB peak process RSS. Synthetic ion columns and a synthetic neutral score replaced both readers. Numerical prices and diagnostics for conditional were bitwise equal to the 37958 control. One 720-owner design took 1.00s and 620-owner 12-arm fit .701s. No development tape was opened.

Revised estimate 13–31 CPU-s (.0086 CPU-h) and 1.8 GiB RSS, 1.15 GiB anonymous. Estimated floor about 9 CPU-s and 1.1 GiB given 13 sets of utility fits, immutable reconstruction, measured ion contrasts and paired grade. CPUjob 3G / 2 CPUs / 59s, single-thread BLAS. Zero GPU. No secondary roster or adaptive comparisons.

### 2026-12-11 · Technical refusal before ledger or fitting

37990 constructed numerical designs, then stopped at verify_previous before the answer ledger or any fold fit. I had compared the nested 37958 judge and metrics digests directly to strings. Both entries use casmi.receipt.file_digest objects containing byte size and SHA-256. Their hashes match the registered strings. Keep the original SHA guards on process startup and exit. Compare the archived dictionaries to complete freshly computed dictionaries. No change to outcomes, model, inputs, roles, scoring or contrasts. No grades were emitted. Wrapper reported five seconds, .87 GiB sampled anonymous, .88 GiB resident. This failed scope cannot record casmi.usage in a grade receipt.

Check the corrected binding with a synthetic digest and malformed byte count in the same fixture CPU budget. One corrected grade after lead confirmation at the prior 3G / 2 CPUs / 59s declaration. Reader 05ca35da, model 3e0e3497 unchanged.

### 2026-12-11 · 37994 single grade

37993 passed all six fixtures, including the complete source binding and rejection of a malformed byte count. .864 CPU-s / .301 GiB peak process RSS at the reporting check. The corrected [judge](../../scripts/discovery/rank_objective_grade.py) 9d898d76 reproduced the immutable input digest, all fold populations, every conditional coefficient, both axes' order hashes for conditional, Direct and Direct + N, and every shared grade to 1e−12. The support remained 787 of 839, with 52 zero-credit misses. No development fit or measure was repeated.

**Primary.** On the eight library splits, full Δ−.000850 against conditional, 95% [−.005825,+.003892], simultaneous [−.008747,+.007047]. On five ordinary folds, Δ−.002596 [−.007168,+.001653], simultaneous [−.009695,+.004503]. The 40 simultaneous intervals span both axes. The paired draws condition on the fitted outputs. Other intervals below are pointwise. The full model registered 36 RR gains and 39 losses on held libraries. Gross gain .005503, cost .006353. Member firsts moved +5/−5, masked firsts +0/−2. Shared NP contributed −.000787 exact. Literal and expected ranks agreed throughout the library read. In the ordinary read Direct + N and unpriced each had one discrepancy.

| Policy | Libraries | Members | Masked | Masked NP | Shared NP | Exclusive RR | Exclusive first / paid | Member first | Ordinary exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | .781177 | .812230 | .605206 | .506508 | .574730 | .128873 | 0 / 20 | 455 | .787857 |
| Direct + N | .785819 | .816486 | .612039 | .512878 | .574730 | .146571 | 0 / 21 | 459 | .791518 |
| Conditional | .786987 | .814689 | .630009 | .528851 | .591801 | .239284 | 2 / 27 | 458 | .795592 |
| Retained | .783934 | .812836 | .620156 | .508178 | .566196 | .237382 | 2 / 26 | 456 | .794164 |
| RR | .784885 | .814011 | .619840 | .472116 | .521011 | .342745 | 4 / 31 | 456 | .788099 |
| Context | .788049 | .815909 | .630176 | .526697 | .588520 | .235745 | 2 / 28 | 459 | .797640 |
| Ions | .784089 | .810876 | .632294 | .524531 | .588008 | .269349 | 4 / 27 | 454 | .790808 |
| Full | .786137 | .814571 | .625015 | .513882 | .573924 | .240274 | 2 / 27 | 458 | .792996 |
| Full retained | .781561 | .809547 | .622975 | .508888 | .568311 | .244524 | 2 / 27 | 453 | .794088 |
| Full RR | .783976 | .812318 | .623368 | .486446 | .538999 | .320086 | 3 / 31 | 454 | .789842 |
| Without origin | .596278 | .572360 | .731815 | .627411 | .727856 | .630108 | 14 / 31 | 273 | .606413 |
| Unranked | .638932 | .622530 | .731879 | .673574 | .791983 | .351111 | 7 / 29 | 304 | .652443 |
| Unpriced | .783761 | .810636 | .631469 | .523917 | .586749 | .257973 | 3 / 27 | 455 | .790363 |
| Neutral E | .786312 | .814362 | .627365 | .515781 | .576927 | .246149 | 2 / 27 | 458 | .795138 |

**Location of the loss.** The following quantities are measured directly under full and the fixed held-library proposal sets. Ceiling is the fraction of retained answers. Missing, below rank 25, loss inside the top 25 and RR sum to one, up to rounding. Slices overlap. The exact row applies the .85 and .15 weights. Ordering loss need not be physically recoverable.

| Slice | Ceiling | Missing | Below 25 | Inside 25 loss | RR |
|---|---:|---:|---:|---:|---:|
| Exact | .939894 | .060106 | .011635 | .142121 | .786137 |
| Members 604 | .942053 | .057947 | .009934 | .117548 | .814571 |
| C1 48 | .979167 | .020833 | .000000 | .051389 | .927778 |
| C2 556 | .938849 | .061151 | .010791 | .123260 | .804797 |
| Masked 235 | .927660 | .072340 | .021277 | .281368 | .625015 |
| Masked NP 94 | .904255 | .095745 | .010638 | .379735 | .513882 |
| Shared NP 69 | 1 | 0 | .014493 | .411583 | .573924 |
| Exclusive 31 | 1 | 0 | .129032 | .630694 | .240274 |

The gap to the fixed-list ceiling is .153757. C2 alone contributes .104889 of ordering loss and .047848 of absent answers in exact units. The registered same-composition rank diagnostic uses the answer's formula to discard other compositions while preserving the fitted scores. It raises full only to .798303. The remaining .141591, 92.1% of the ordering gap, is present even in same-composition contests. .093091 of that is C2. For the 161 unknown formula slots the diagnostic treats each as a singleton. This can overstate the gain from formula information. Equal as-drawn compositions do not guarantee an identical ion interpretation, indistinguishable spectra or true structural isomerism. These are aggregate diagnostics, with no answer-dependent information in any fit.

**Where the interventions move credit.**

- Utility vs conditional likelihood on represented answers gave Δ+.000952 [−.006256,+.007418] on base evidence and +.002414 [−.004392,+.008545] on full evidence. Both ordinary comparisons were negative, −.006065 and −.004246. On held libraries the utility arms improved 24 and 22 of 31 exclusive answers with zero losses, Δ+.105363 and +.075562. Both moved all 31 inside 25. Shared NP went the other way, Δ−.045185 (2 gains, 21 losses) and −.029313 (4 gains, 20 losses). The two shifts almost cancel in exact units, +.002085 vs −.001990 on base and +.001495 vs −.001291 on full. In ordinary folds the exclusive effects reversed while shared NP still fell. A universal utility preference is unsupported. These scores were used for rankings only.
- Removing the outside event alone changed base exact by −.003053. Full minus context, adding measured ion features, gave −.001912 [−.006014,+.002761] on held libraries and −.004644 on ordinary folds. Full minus ions was +.002049, full minus neutral E −.000175. These estimates do not identify a large benefit to this compression or to the new interactions.
- Restoring the rank and gap columns, writer ranks and dependent context terms gave full minus unranked +.147205 simultaneous [.106132,.188279], +.140553 on ordinary folds. The library comparison gained .192041 member RR with +162/−8 firsts, and lost .106865 masked RR with +4/−41 firsts, including −.218059 shared NP. Same-composition C2 RR went from .649753 to .819875. In contrast, restoring just the two intercepts gave +.002376 [−.001640,+.006326]. The unpriced model can infer origin from other columns. Unranked removes several terms jointly. This identifies reliance on inherited order and related features in these fits. It cannot attribute every gain to a particular column or justify dropping the search pipeline.

The primary fell below the .789 forecast. The most direct next question is what independent information could replace the inherited order in same-formula C2 contests while recovering masked errors. This grade uses exposed development outcomes. The ordinary and held-library estimates share owners and upstream training. No holdout, board or promotion claim.

**Cost.** 37994 used 9.90 process CPU-s (.00275 CPU-h), 1.304 GiB peak RSS. The scoped grade used 8.71 CPU-s, .930 GiB anonymous. Zero GPU. [Aggregate receipt](../../data/tmp/discovery_rank_objective_grade_20261211/receipt.json) SHA-256 `3f87f92a4f910c348e08416008a3c356849d40b04c5747d4a1fe9e60f6ae84f8`, 2,039,972 bytes. It binds 37958 and the signed model, physical, ion, neutral and scoring sources. No new per-owner grades or candidates were saved.
