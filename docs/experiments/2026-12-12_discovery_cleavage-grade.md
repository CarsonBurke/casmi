---
date: 2026-12-12
line: discovery
arm: cleavage-grade
status: completed
result: "38852–53. Physical paired RR .703740 on 18,038 supplied formulas, Δ+.11263 [+.10551,+.11975]. Exposed 845 mixed .237614, Δ+.04982 [+.03081,+.06883]. With public offsets .745698 and .510833. Equal-coverage rivals account for only 115/2,490 and 2/33 top-1 rescues."
topics: inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/cleavage_grade.py, tests/test_discovery_cleavage_grade.py
scratch: data/tmp/discovery_cleavage_grade_20261212/
---

## 2026-12-12 · Is the improvement specific to evidence that simple peak coverage loses?

Search for cleavage, equal-support and transfer-grade found [38647](2026-12-12_discovery_ion-bridge.md), 34,365/47,436 FIT candidates sharing their binary peak signature with another query alternative, [38683–84](2026-12-12_discovery_transfer-grade.md), and [response forecast](2026-12-11_v33_response-forecast.md), five net directions lost on 94 one-end moves with identical peak support. Neither the FIT census nor the selected moves establish whether the model can exploit ion-to-cut binding on actual rival orders. Judge the [cleavage reader](2026-12-12_discovery_cleavage-reader.md) on the same signed 18,038 supplied-composition and 845 exposed menus against the [exact preceding scores](2026-12-12_discovery_cleavage-base.md). No answer insertion, model selection or reserve. Charge every owner, including absence or pruning.

Primary contrast is paired minus transfer on mean receiver RR@25. Preserve expected tie credit and physical representative IDs. Report single, paired, paired_joint, rewired, rewired_joint, transfer, joint and Structure, all 28 comparisons with max-standardized simultaneous intervals over 4,096 paired family draws per endpoint. Historical uses 8,192 draws, lexical key tie order and 85% member / 15% masked mixture, retaining its original limitations. Require full tape shape and support checks, fixed control reproduction and identity of corresponding physical corrections. Verify rank and calibration separately because only conditional placement is trained. Slice counts and supporting intervals are descriptive.

The original forecasts on receiver are .606 single, .610 paired vs .591109 and .654 paired_joint vs .641480. Historical paired .205 vs .18779, paired_joint .468 vs .45932, masked cost from catalogue attributes above .04. Rewiring should cost >.006 and paired should beat single on equal-support rival menus by >.002. I expect 50–75% of reached receiver answers to have an exact coverage alias and fewer than 20% to have an exclusively explained peak. I predict at least .01 gain of paired over transfer on distinct signatures, at most .01 on answers sharing a nonempty signature, and larger benefit of paired over single on owners whose answer has a bridge with distinct peaks assigned to opposite sides. Count all exact 96-bit signatures, preserving repeated measured coordinates as distinct, counting a peak once within a candidate regardless of how many ways it can be explained. Compare answers specifically against rivals sharing the same binary signature, and separately against rivals with other signatures. Report net paid score shifts and reordering of previously correct leaders. A gain on a menu containing a support alias alone does not establish a gain against that alias.

CPU only. Fixture run in cpujob with two CPUs 3 GiB 32s, forecast 4–8 CPU-s (.0023 CPU-h), 1.2 GiB peak RSS vs ~2s and .5 GiB for imports. Before new ranks test the exact support census on both roles using only signed observations. Use 2 CPUs, 3 GiB, 33s, estimate 6–12 CPU-s (.0034 CPU-h), 1.65 GiB peak RSS vs .65 GiB for imports, one 236 MB hit tape and 28 MB of bit sets, and 2s for imports and signed reads. Then grade through cpujob 2 CPUs 4 GiB 53s per role, estimate 13–27 CPU-s (.0075 CPU-h), 2.6 GiB peak RSS against ~5s and .95 GiB for the authenticated scores, one physical pass and paired reductions. The preceding two tests took 17.46/13.76 CPU-s. No new persistent feature stores.

### 2026-12-12 · Physical comparison policy

Count opposite-side events only when distinct measured tuple IDs support opposite directions on the same cut. Repeat requiring both tuples in one scan. Repeated channels assigned to a single measured peak cannot establish corroboration. [38732](2026-12-12_discovery_ion-bridge-live.md) found 2,001 channels at the half-residual limit. Flag any affected historical menu and compare. The reference projection inputs are 6114e91f and e940f880. First pre-grade profile uses no labels. Sorting three 32-bit words per candidate separately per query avoids a dense pair matrix.

### 2026-12-12 · 38774 coverage profile

The 96-bit role-local signature over 29,515,391 receiver events took .874s including first Numba specialization. 1,649,316 of 2,249,921 positions have at least one identical signature on the same menu. 692,125 have opposite sides supported on distinct tuples, 594,003 within a single scan. Historical 26,090/34,615 aliases, 15,564 bilateral, 14,338 bilateral in the same scan and 153 positions with rail events. Peak-set hashes 0a5e8fb1 and b10d9fc0. Total cost 5.61 CPU-s, 1.48 GiB peak RSS and .76 GiB sampled anonymous.

The reader excludes its own assignment in message passing. Alternative assignments of a single peak on the same cut may still communicate. Measure the fraction of affected candidates, separating assignments to opposite sides of the cut. Predict under 1% of receiver candidates. Repeat the observation-only profile while checking the original 96-bit hashes at the previous budget. No scoring or outcomes in this check.

### 2026-12-12 · 38776 control census and 38809 fixtures

13,915 of 2,249,921 supplied positions (.62%) have an assignment of one measured tuple to both sides of its own bridge. On historical menus 549 of 34,615 have multiple assignments on one cut, including 487 to both sides. Both 96-bit coverage hashes were unchanged. 5.36 CPU-s, 1.48 GiB peak RSS and .73 GiB anonymous. 38809 passed 17 fixtures (4.21 pytest seconds and .56 GiB anonymous). Include the subset of menus on which no such channel can feed back on the same observation. Require unchanged log outside odds and equal added corrections at the two original scores up to FP32 rounding. Compare rewired positions to normal at all positions with zero matches or ≤1 cut, where the operation has no effect. The sibling [full representation check](2026-12-12_discovery_cleavage-alias.md) investigates invariance after side and mark inputs.

### 2026-12-12 · 38852 and 38853

38826 fit 815a2128, 38849 tapes 754b5f67 and 2e722265. Signed grades under `data/tmp/discovery_cleavage_grade_20261212/{receiver,historical}/grade.json` have SHA256 ca6ec72c2a79a7ea92e2a54918feb0e2b5da7c9d39d543d8133950da69d013ad and c671b4c81b5eb86b0ab798b26091c809701c1ac03292116da0d0df5d0db2e9d6. Both reproduced every original endpoint. Maximum outside log odds drift 9.2e−6, largest disagreement between the same correction added to two offsets 1.34e−5 and at fixed positions after rewiring 3.82e−6. The `checks.fixed` field holds the maximum deviation, overwriting a count in the report. `fixed_rows` holds the number of wholly unchanged menus. No effect on the guard or grades. 15.48 and 14.78 CPU-s, 1.73 and 2.48 GiB peak process RSS, scope sampled anonymous 1.01 and 1.03 GiB. Historical RSS includes the source archives.

| Issued order | Supplied RR | First | Historical mixed RR | Members | Masked |
|---|---:|---:|---:|---:|---:|
| Structure | .576972 | .45620 | .182112 | .16766 | .26400 |
| Transfer | .591109 | .46901 | .187790 | .17336 | .26959 |
| Single | .699651 | .58623 | .234412 | .22443 | .29097 |
| Paired | .703740 | .59039 | .237614 | .22718 | .29672 |
| Rewired | .585446 | .45601 | .213899 | .20347 | .27301 |
| Joint | .641480 | .52223 | .459319 | .50682 | .19016 |
| Paired on joint | .745698 | .64397 | .510833 | .56014 | .23142 |
| Rewired on joint | .637041 | .51192 | .455694 | .49996 | .20486 |

Paired over transfer +.11263 simultaneous 95% [+.10551,+.11975] on supplied and +.04982 [+.03081,+.06883] historical. Over single +.00409 [+.00218,+.00600] and +.00320 [−.00623,+.01264]. Over rewired +.11829 [+.11046,+.12613] and +.02372 [+.00465,+.04278]. Adding the identical correction to joint gives +.10422 [+.09728,+.11116] and +.05151 [+.01614,+.08689]. Relative to joint, C2 +.05922, NP250 −.02344 and C3 +.04126. The public offset still costs .06530 on C3. All main forecasts underpredicted physical gains. Evidence for correct binding is stronger than for the feedback step. Calibration did not travel equally well. Transfer to paired NLL went 1.972→1.314 on supplied, 4.134→4.362 historical. Joint to paired on joint went 1.715→1.128 and 3.461→3.477.

10,649/16,850 retained answers have equal coverage, 657 have any private peak. On 10,602 with nonempty shared coverage the paired gain is .0936, far above my .01 forecast. With unique coverage it is .1679. Paired over single on shared coverage +.00285 [+.00033,+.00537], bilateral +.00349 and unilateral +.00736. The larger effect on bilateral did not materialize. On 16,651 menus with no repeated observations at one cut .5915→.7047. Even the 8,796 reader-never cohort improves .5620→.6934. Historical 751/792 share coverage, 41 unique and 8 private. Gains +.0428 and +.1709 on shared and unique. Restricted to 773 clean menus .2032→.2501, 27 rail menus .1287→.1320. Cells use equal owner weights.

For 70,096 same-coverage rivals, owner-weighted AUC .78138→.79360 compared to .96075→.98966 for 2,012,459 other rivals. Of 2,490 top-1 rescues, only 115 displaced a coverage alias. Of 300 newly lost, 64 lost to one. Historical 10,437 shared pairs .63816→.64396, 21,213 others .71370→.78974, only two coverage aliases among 33 rescues and two among eight losses. Joint AUC on shared historical pairs declines .80995→.80599. On 3,115 shared masked rivals paired .67282 vs paired on joint .56505. Big gains on menus that contain equal signatures can come almost entirely from removing other rivals. The next comparison must isolate what remains indistinguishable even with endpoint chemistry and loss residuals. These are exposed fixed-menu measurements and provide no leaderboard estimate.
