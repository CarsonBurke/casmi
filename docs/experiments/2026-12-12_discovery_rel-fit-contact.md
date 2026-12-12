---
date: 2026-12-12
line: discovery
arm: rel-fit-contact
status: completed
result: "39934 held FIT, 363 genuine reachable H. Balanced donor RR .48313 vs .44078 joint, Δ+.04235 [.01143,.07327], transfer .46886. Missing and conditional reach log odds anticorrelate −.617 on listed controls. No calibrated event win."
topics: generation, writer, c3-absent-truth, inverse, training-recipe
code: scripts/discovery/rel_completion_fit_contact*.py, src/casmi/inverse/completion_contact_model.py
scratch: data/tmp/discovery_rel_fit_h_20261212
---

## 2026-12-12: rel-fit-contact (discovery)

### 2026-12-12: Supervise the pre-edit decision

Records search for contact incidence and donor selection found older retrieval controls [V35](2026-12-11_v35_retrieved-reader.md) and no equivalent supervised FIT donor selector. [39832](2026-12-12_discovery_rel-fit-h.md) provides exact label projections from the physically isolated 70,902 FIT owners. [39594](2026-12-12_discovery_fit-structure-issue.md), [39719](2026-12-12_discovery_products-crossfit.md), [39613](2026-12-12_discovery_fit-prior-honest.md) and [39785](2026-12-12_discovery_fit-routes.md) issued acquisition and catalogue scores before opening labels. All new learning is confined to FIT. No raw historical, development, prospective, test, reserve or submission role is used.

Separate the pre-edit decision into three probabilities. Learn a conditional likelihood ratio of hidden versus indexed from the summary of the surviving observed menus. Given hidden, learn the chance of one or more reachable donors. Given a reachable donor, learn a conditional distribution over all 128 competing donor slots with positive mass shared uniformly over exact supporters. Score all held rows including the no-contact majority. A correct donor is a necessary step toward a correct generated molecule. Measure its reciprocal rank and first opportunity independently from the source odds. No generated-product score and no leaderboard claim.

Compare three supervised laws. Simulate omissions of indexed answers. Use genuinely absent answers. Give the two groups equal weight and scale to their effective size. Always retain the original indexed exposure for controls. Both twins stay on the same family and side. Split each FIT fold into two deterministic halves by family, fit on one half of the same scoring fold, evaluate the other and swap. This keeps all ancestors, including four-fold product coefficients, independent of the evaluation labels even on the downstream training rows. Pool held predictions once, measuring real natural outcomes separately from the intervention. No trained parameter export. No adaptive omission rates. Evaluate at the measured FIT proportion 1,790/70,902 and fixed .15. Include AUC and the no-feature rate control for source odds, joint and evidence-only controls for donor selection, and grouped paired uncertainties.

Raw nomination permits deletion before gate with one extra slot. Products-only chemistry channels use observed spectra and formula, excluding all visible-width priors in observed_search_model.arm_view. Carrier probabilities in observed_search.evidence use measured precursor/adduct and formula only. A withdrawal changes the common normalizer of scores under log visible cancellation. Recompute all features after deleting the known answer and refilling. Use only query-relative adjusted energies. Exclude released mass totals, null prices, raw identity, physical addresses, real row positions and branch identifiers from the model. Preserve pre-deletion control menus independently.

Predict a .03 conditional top-parent increase over joint and .015 over the transfer price on the 363 naturally reached cases, and source-event AUC .67 measured on positive natural versus visible controls. Predict that a mixed-source selector improves conditional parent cross entropy by .07 nats vs transfer, while a synthetic-only hidden prior overstates available natural support by at least .07. All arms registered before execution.

Cost. Pack feature inputs in a single authenticated CPUjob 2 CPUs 4G 51s, expected .004 CPU-h and 2 GiB RSS .9 GiB anonymous vs .0015 CPU-h .6 GiB for menu validation, one compact 300 MB copy and label joins. Fixtures 1 CPU 3G 30s .002 CPU-h .75 GiB vs .001 CPU-h .4 GiB imports. GPU profile one fold half through exact batched regularized conditional-logit fits, all three laws. Approved priority 2 gpuscope 2 GiB host 3 GiB device, 1 CPU 26s. Expected 2–5 device s inside 13–19s, .005 CPU-h, 1.45 GiB RSS .95 GiB anonymous vs .2–.6 device s plus 2–5s library startup and .7 GiB RSS for authenticated slices. No CPU training.

### 2026-12-12: Isolated fixture and GPU profile

39883 prepared the [FIT-only inputs](../../data/tmp/discovery_rel_fit_h_20261212/supervision/receipt.json) cf1443805221d0f95f991e72bb697180361a67ceb615931b0f15ff34c1f01e66 in 3.99 CPU-s, 1.67 GiB RSS and .71 GiB anonymous. Stored 302,548,259 bytes over four isolated roles including one alternate slot. 39897 passed two custody, equal-mass and translation fixtures. For the [39905 profile](../../data/tmp/discovery_rel_fit_h_20261212/contact-law/profile/receipt.json) 66ede35bf63674a2bc74c742fa5ab29a80bfbbf178cd98bd1eb55857f0662d1a the first fold used side 1 for training and side 0 for held prices, 8,677 fit owners including 3,119 reached. Cold training 2.033s, including 1.025s features and imports, .890s source solves and .118s donor fit, .020s issue. Six, seven and nine Newton steps. Largest final decrement 7.2e−8. Process 6.00 CPU-s, RSS 2.15 GiB and anonymous 1.40 GiB. Allocation .418 GiB and reserve .699. Concurrent system sample mean 123 W, peak 5.3 GiB total. Page cache under load reached the high watermark (275 reclaims).

Remaining seven held halves reuse this profile. Forecast 4–7 GPU-s including 2s cold start, .003 CPU-h, RSS 2.15 GiB, anonymous 1.5 GiB, peak .8 GiB reserved vs .95s of necessary Newton and prediction kernels, ~.5s signed input reads and ~2s CUDA initialization. Request priority 2, CPU 1, host 2.5 GiB, device 2 GiB and 19s cap. Grade CPUjob 1 CPU 3G 46s .003 CPU-h .95 GiB RSS vs .001 CPU-h .55 GiB to verify arrays, reconstruct held comparisons and compute family uncertainty. Also two descriptive grade fixtures under equivalent cap. Use simultaneous family influence intervals for RR@25 and positive-parent cross entropy across 3 laws × 2 donor controls × 2 support populations, plus held real Brier and log loss vs rate-only controls at 2 prevalence levels × 3 laws. Bonferroni adjustment over these 36 paired contrasts. The influence calculation conditions on fitted models. No refits after observing held labels.

### 2026-12-12: Independent held results, 39927 and 39934

[Remaining seven](../../data/tmp/discovery_rel_fit_h_20261212/contact-law/remaining/receipt.json) c4275abf3042da5cee0bf14eb17cb31b3cc74276d330c173032652792cacd45a in 3.94s after imports, 6.67 CPU-s, peak RSS 2.22 GiB anonymous 1.56 GiB, allocated .422 GiB device, reserved 1.199 GiB. The concurrent host power sample reported 13 W and zero GPU memory and missed the active window, so cannot estimate training power. Largest normalized final decrement <9.8e−8, ≤10 Newton iterations. No parameters exported. 39932 passed both tie and weighting fixtures. [39934 report](../../data/tmp/discovery_rel_fit_h_20261212/contact-law/grade.json) de1ddfb7572e2b18a725f73d9fbe1870dd0d9fbad10296dd72cfd047dbacf584, 5.71 CPU-s, RSS 1.19 GiB, .69 GiB anonymous. Full tree 490,862,223 bytes before the descriptive read below.

| Parent selection | Natural first | Natural RR | Natural cross entropy | Natural event NLL | Synthetic RR | Synthetic cross entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | .30579 | .44078 | 3.33112 | 2.92936 | .44594 | 3.77235 |
| Transfer | .31956 | .46886 | 3.04749 | 2.66580 | .44808 | 3.61728 |
| Synthetic | .31405 | .46324 | 3.03294 | 2.71440 | .45827 | 3.42195 |
| Natural | .34986 | .48574 | 3.06906 | 2.71934 | .43980 | 3.54038 |
| Balanced | .34435 | .48313 | 3.02325 | 2.69114 | .45133 | 3.44519 |

All donor selection metrics condition on the presence of a certified incoming edge, 363/1,790 natural and 25,301/69,112 omitted. Balanced selected a true parent first for 125 natural cases, .06983 of all 1,790. RR credit is for donor position. Writing and pricing an exact answer is still required after this step. First gain +.03857 vs joint and +.02479 vs transfer exceeded predictions. The expected cross-entropy improvement over transfer fell short at .02424 rather than .07. Paired natural RR change vs joint +.04235 simultaneous [.01143,.07327] and transfer +.01427 [−.01253,.04108]. Corresponding cross-entropy differences −.30787 [−.42998,−.18576] and −.02424 [−.11342,.06494]. On omitted, balanced vs transfer RR +.00325 [−.00039,.00689] and cross entropy −.17209 [−.18618,−.15800]. Uniform over all correct donor targets and probability on any eligible donor give different orderings. Event NLL favors transfer on genuine natural misses.

| Training law | Hidden AUC | Reach within natural AUC | Predicted reach among natural | Joint event AUC | Joint predicted rate | Joint predicted at .15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | .63834 | .67989 | .33034 | .56028 | .009238 | .05432 |
| Natural | .64454 | .63579 | .21144 | .60397 | .005287 | .03053 |
| Balanced | .65311 | .66585 | .27352 | .59024 | .007208 | .04260 |
| Observed | | | .20279 | | .005120 | .03042 |

The held event is a reachable naturally unindexed answer. Joint event AUC compares reachable natural vs visible indexed. Scores and proper losses retain genuine no-contact misses. Predicted real availability by synthetic training exceeded observed by .128, above forecast .07. At FIT prevalence balanced source log loss .032247 vs .032452 under its training-only rate, difference −.000205 [−.000573,.000164] simultaneous. At .15 .13708 vs .13829, difference −.001206 [−.003320,.000909]. Natural-only gave closest mean rate with worse log loss (.033389 vs .032150). Do not promote a source margin from this evidence.

Post-read diagnostic without fitting. Forecast the log odds of missing and log conditional reach are negatively correlated on indexed controls and the missing log-odds separation decreases on reached vs all natural. Partition event NLL and cross entropy by number of legal parents. Expected advantage for transfer in singletons, balanced in multiple-support cross entropy. CPUjob 1 CPU 3G 34s .002 CPU-h .95 GiB RSS vs .001 CPU-h .55 GiB signed arrays and family summaries only. Retain aggregate cells. No selection, new scores or role extension.

### 2026-12-12: 39964 explanation by conditioning

[Aggregate read](../../data/tmp/discovery_rel_fit_h_20261212/contact-law/diagnostic.json) 6a49d2371b2eeef5fb431a5fd2638d40afc92d378e2207255c0e524cc8aeeadb used 3.92 CPU-s, 1.19 GiB RSS .68 GiB anonymous. Balanced log odds of missing vs log conditional reach correlate −.617 on visible, −.615 on natural with contacts and −.588 on natural without. Compared with indexed controls, the absence logit alone gets .675 AUC on the 1,427 unreachable natural cases and .566 on 363 reachable. Conditional log reach alone scores .347 and .509. Absence evidence is strongest when retrieval has no support. A small average error in novelty prevalence cannot bound the error on the available subset.

Against transfer, balanced found 13 extra firsts and lost 8 across the 267 singleton contacts. Multiple-support owners (96) gained 9 and lost 5. Singleton cross entropy and event loss both changed −.00567, near equality where transfer was expected to lead. With multiple supporters the cross entropy decreased .07590 and the event loss increased .11156. Distributing weight across all legal parents can improve the uniform-target loss while assigning less total probability to an actionable route. This is a concrete failure of alignment between training and search utility on that subset.
