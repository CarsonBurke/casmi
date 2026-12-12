---
date: 2026-12-12
line: discovery
arm: inverse-edit-grade
status: completed
result: "41031,41033 genuine FIT 519 of 1,790. Calibrated inverse transport improves parent NLL .25473 [.16298,.34647], first 32 count 326→351. Within exact displacement RR +.03555 [.01453,.05658]. Paired graph RR +.00776 [−.01138,.02690]."
topics: inverse, generation, training-recipe, c3-absent-truth
code: scripts/discovery/inverse_edit_grade.py, tests/test_discovery_inverse_edit_grade.py
scratch: data/tmp/discovery_inverse_edit_20261212/grade/
---

## 2026-12-12 · Can inverse edit transport recover the right parent?

Records searches for 40052, 40475, 40604 and 40683 found [unrestricted contact](2026-12-12_discovery_novel-fit-unlisted.md), [512 skeletons](2026-12-12_discovery_novel-full-sources.md), [held-family operations](2026-12-12_discovery_novel-operator.md) and [normalized assignment](2026-12-12_discovery_novel-site-odds.md). Search for 40709 found no relevant indexed result at registration. The [composition study](2026-12-12_discovery_composition-conditioning.md) conditions donor choices on a fixed target formula. Decompose exact parent probability into the probability of that target formula and the conditional probability of a donor in it.

The [transport experiment](2026-12-12_discovery_inverse-edit-transport.md) issues independent raw scores for identity, precursor, product, loss, transport and phase on the same physical 40452 offers. Compare every raw response with identity at the same calibrated formula evidence. Reconstruct the original measured and adjusted controls independently using maximum shift, ascending physical address ties, unique skeletons, first 512 and the original 512th threshold on displacements. Verify against signed ranks, eligibility and the full ten-level 40475 curves. All subsequent comparisons freeze the adjusted eligible rows. Keep every allowed shift of each parent, rank parents by highest updated shift and use ascending SID to break a parent tie, ascending shift ordinal for a within-parent tie. Report first successful parent and best-single-shift retrieval separately. The fixed menu cannot increase support at 512.

Fit statistical log-odds corrections on 40475 exact parent-and-shift contacts only. The common scale control adjusts the temperature of identity plus calibrated prior. Add a single pooled coefficient for the difference between transported and identity logits. A global intercept cancels under per-owner normalization. Minimize negative log probability of the set of exact donor-shift events under the full eligible menu for each covered training owner. Apply equal weight to natural and omission cases in aggregate. Regularize the correction to zero with precision 4 after training-only, per-owner centered RMS scaling. Split as 40604, eight held halves, training only on the opposite half of the same upstream fold, respecting family identity in every partition. No held labels enter the calibration. Preserve all blind and calibrated logits and assignment before scoring.

Primary population 519 reachable genuine FIT absences, reporting the 1,790 denominator with every miss at zero for ranks. Give separate matched natural and indexed omission counts among 1,539 each. Primary comparison calibrated transport against temperature alone, exact donor-event NLL and number reached by 32. Report all 1,2,4,8,16,32,64,128,256,512 ranks and reciprocal rank. Hold the [40683](2026-12-12_discovery_novel-site-odds.md) uniform-positive operator and paired site odds fixed, adjusting every operation on a parent row by the same incremental log odds. Marginalize all original alternatives and require original control reproduction. Report first, RR@25 and NLL over exact graph identities conditional on reach, with unconditional RR as well. Bootstrap held families across 4,096 paired draws, simultaneous bands by metric including every preregistered arm vs control, with depths treated jointly. Prefer a wider nomination trial only if the primary parent NLL interval is entirely favorable and both depth-32 count and generated RR improve. No actual wider coverage, leaderboard or deployment claim.

Forecast a modest advantage within the same target formula. Expect raw transport to harm NLL by .04–.18 nats from calibration shift, with phase worse. Predict calibrated transport improves parent NLL by .04 nats over the paired temperature control, adds 8 recovered natural cases at depth 32, and increases generated RR by .004 against .22054 on 519. The graph read need not follow retrieval if the best physical shift changes without new placement information. Expect more gain in omissions with redundant parent assignments.

### Cost

CPU only via cpujob. Fixtures 1 CPU 3 GiB 28s limit, 3–7 CPU-s (.002 CPU-h), 1.1 GiB RSS and .6 GiB anonymous vs 1.8s and .45 GiB for imports. Full 1 CPU 4 GiB 62s limit, forecast 20–35 CPU-s (.0098 CPU-h), 2.6 GiB RSS and 1.55 GiB anonymous. Floor ~12 CPU-s and .95 GiB for signed input authentication, parent choice on the sparse legal roster, two calibrated coefficient solves per held half and one pass over 15.9M positions plus 15.3M unique child graphs. Read all archived controls in place. No molecule recomputation, model fitting or GPU use.

### 2026-12-12 · Graph and formula controls

A repeat record search now finds [40709](2026-12-12_discovery_composition-conditioning.md). Full active donor volume put 53 of 520 genuine graphs first with paired placement. Even with correct target composition supplied, only 56 could win in that competition. That study used the union of the two menus, one extra genuine contact relative to this study's primary 519. Require a unique proposed formula among all successful displacements of each covered observation. Report paired conditional RR and conditional NLL on that complete formula subset, plus formula NLL. Repeat the all-proposal NLL check by summing the two components. Add raw transport vs phase as a negative control, and calibrated transport vs original identity alongside its temperature comparison.

For graph attribution preserve [40683](2026-12-12_discovery_novel-site-odds.md) measured/native and uniform-positive/paired controls, compare the latter with the raw transport difference and with the difference of calibrated transport and temperature logits added to every matching operation. Repeat the calibrated comparison with uniform placement to test the [trainer forecast](2026-12-12_discovery_inverse-edit-transport.md). Predict +.003 uniform-site graph RR. Score only the complete fixed 40543 graph menu. Store the new held parent logits and graph scores with their order identities before reading rank outcomes. The additional uniform-position output adds ~123 MB and ~1 CPU-s inside the registered grant. The independent shift control uses the raw transport minus identity evidence and leaves all other operator evidence unchanged.

### 2026-12-12 · Gradient and split fixtures

40745 passed all four initial controls for exact event gradient, held-family noninterference, displacement thresholds and source ordering in 4.45 pytest seconds at .56 GB sampled anonymous. Repeat fixtures after graph integration with the same grant. Before the treatment is available, verify both signed parent orders on every 40452 FIT nomination with no labels opened. One CPU 3 GiB 25s cap via cpujob, 4–8 CPU-s (.0023 CPU-h), 1.85 GiB RSS and .95 GiB anonymous vs 2.2s imports and .7 GiB imports plus loaded axes and compact lookups. The physical skeleton index is read in place.

### 2026-12-12 · Recovered controls

40765 passed all eight control tests in 3.67s. 40769 validated 3,329 owners, 1,723,156 original and 1,713,482 adjusted eligible offers (1,703,963 distinct adjusted parent skeletons) in scope 4.697 CPU-s at .789 GiB sampled anonymous before the treatment arrived.

### 2026-12-12 · Diagnostic of isomer selection

Before the projection profile is released, add a separate test to locate any effect within an exact parent composition. Records searches for same displacement and within-shift found no distinct prior analysis. Within the registered eligible menu, group each owner's offerings by its target and shift. A group fixes both the parent and product compositions exactly. On every group with one or more verified contacts compare total log probability assigned to exact donor skeletons and first successful RR, conditioning on this single displacement, with equal mass to each positive group per owner. Count singleton groups and groups containing rival isomers. The alternative oracle providing the set of feasible displacements leaves competition between correct shifts and is separately identifiable. Report the additive decomposition of full NLL into target, displacement set given target, and donor given this set. No new fits or changes to parent and graph primary outcomes.

Predict at least half the calibrated NLL reduction inside the correct target will come from weighting productive vs unproductive shifts. Within positive groups predict −.01 nats and +.004 RR across 519. A paired simultaneous 95% family interval entirely below zero on the former for genuine contacts would support developing learned transport for distinguishing isomeric donors under nonzero edits. Zero net edit of an isomer still needs site-resolved rather than mass-only transport. Compare calibrated vs temperature, raw transport vs identity, and raw transport vs phase. One cpujob CPU 3 GiB 30s cap after signed primary report, expected 6–13 CPU-s (.0037 CPU-h), 1.95 GiB RSS/.95 anonymous vs 4.7s axis check and .789 anonymous in 40769 plus 0.16 GiB for compact active addresses and logits.

### 2026-12-12 · Locked read

41027 passed all 17 tests in 5.85s at .58 GiB sampled anonymous. 41031 [lock](../../data/tmp/discovery_inverse_edit_20261212/grade/lock.json) and [grade](../../data/tmp/discovery_inverse_edit_20261212/grade/grade.json) reproduced both original curves at all ten depths and all 40683 native and paired prices exactly. Process 12.67 CPU-s, 3.167 GiB RSS / 1.386 sampled anonymous, file-mapped earlier prices. The eight held splits learned original coefficients .856–.976 and transport corrections .322–.498, all positive. Intervals below are the registered simultaneous family bands.

| Adjusted intervention on 519 genuine contacts | parent RR | within target RR | first 32 | parent NLL |
|---|---:|---:|---:|---:|
| Identity | .238928 | .245410 | 326 | 4.397513 |
| Precursor | .231361 | .237557 | 328 | 4.409282 |
| Fixed product | .153332 | .160996 | 253 | 5.660187 |
| Fixed loss | .153061 | .159614 | 250 | 6.338059 |
| Transport | .229594 | .233781 | 331 | 4.544712 |
| Phase | .198103 | .203194 | 293 | 5.039726 |
| Temperature | .238928 | .245410 | 326 | 4.391114 |
| Calibrated | .255145 | .260619 | 351 | 4.136387 |

Calibrated versus temperature Δ NLL −.25473 [−.34647,−.16298] and RR +.01622 [−.00709,+.03952]. The gain at 32 has an all-owner simultaneous recall band [−.00005,+.02798]. Parent firsts 70→71. Across 1,790 genuine absences HR@512 stays fixed by design and parent RR .069276→.073978. On 441 matched genuine contacts versus 620 indexed omissions, NLL improves .25102 vs .26453 and RR .01512 vs .02758. Raw transport versus phase −.49501 nats [−.76417,−.22585] but loses to identity. Merely replacing observations is a poor correction.

Graph paired RR .220542→.228304 Δ+.00776 [−.01138,+.02690], NLL −.18807 [−.25730,−.11883], first .131021→.125241 and paid fraction .568401→.605010. Uniform placement .141178→.148619. Raw paired RR .178081. Including misses at zero calibrated paired RR .063945→.066195. Matched genuine +.01238 [−.00755,+.03230] and indexed omission +.02170 [+.00507,+.03833]. The preregistered wider nomination criterion is satisfied. This comparison leaves substantial uncertainty on actual graph RR, and no new answer has become available on this frozen menu.

### 2026-12-12 · Within-displacement test and next control

41033 [isomers](../../data/tmp/discovery_inverse_edit_20261212/grade/isomers.json) from scripts/discovery/inverse_edit_isomers.py. 6.064 CPU-s, 1.818 GiB RSS/.848 sampled anonymous. Of 751 positive groups, 8 singleton and 743 with rival isomers across 516 owners. NLL delta decomposes −.02166 target, −.05359 productive displacements, −.17947 within the productive set. Conditional on each exact target and shift separately, average per owner, calibrated minus temperature NLL −.17107 [−.22390,−.11824], RR +.03555 [+.01453,+.05658]. Matched genuine −.18329 and +.03885 versus synthetic −.17256 and +.03261. This exceeds the forecast and contradicts the expectation of mostly shift-selection gain.

Phase control search found [40498](2026-12-12_discovery_observed-recurrence-overlap.md) and the raw phase comparison here. Shrinking any perturbation may improve over using it raw. Compare calibrated transport with equally calibrated precursor, fixed product, fixed loss and reversed phase, using the same folds and solver and requiring temperature and calibrated logits from 41031 exactly reproduced. Additional diagnostic after the primary read, no selection for retrospective change of the primary. Predict −.10 overall and −.08 exact-displacement nats versus calibrated phase. CPUjob 1 CPU 3 GiB 44s cap, .004–.007 CPU-h 2.2 GiB RSS/1.25 anonymous vs 41033 6 CPU-s/.85 GiB plus four extra sets of fits on 1.7M positions. Keep aggregate metrics and coefficients with hashes.

### 2026-12-12 · Matched control outcome

41046 [matched fits](../../data/tmp/discovery_inverse_edit_20261212/grade/phase.json) via scripts/discovery/inverse_edit_phase.py verified both frozen logits. 7.21 CPU-s, 1.81 GiB RSS/.885 sampled anonymous. Calibrated transport versus equally calibrated phase improves overall parent NLL .17613 [.09026,.26200] and within exact displacement .13304 [.08382,.18227]. Within exact displacement RR gain +.02555 [+.00554,+.04556] against phase and +.02358 [+.00388,+.04328] against the strongest overall NLL control (fixed loss). Calibrated fixed loss gets higher pooled parent RR .2616 vs .2551, with pooled NLL difference −.05790 [−.12889,+.01309] for transport. There is evidence that the physical direction is helpful and that a mixed assignment discriminates donors; pooled results do not clearly prefer this assignment over all simple alternatives.
