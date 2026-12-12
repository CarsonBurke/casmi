---
date: 2026-12-12
line: discovery
arm: inverse-edit-grade
status: running
result: unknown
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
