---
date: 2026-12-12
line: discovery
arm: rel-reader-grade
status: completed
result: "38570 TRAIN 18,038, supplied formula. Joint .46965 vs Structure .57697, Δ−.10732 [−.11555,−.09909]. Site and scan disruptions cost .01367 and .01976. 38580 oracle removal of all FIT-positive competitors leaves −.10331."
topics: inverse, metric-key, eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/rel_reader_grade.py
scratch: data/tmp/discovery_rel_reader_grade_20261212/
---

## 2026-12-12 · Can a second look recover useful ordering without sacrificing calibration?

Search for read-depth, adaptive-grade, rotation-exposure and posterior-award found [38485](2026-12-12_discovery_read-depth.md), [38364](2026-12-12_discovery_adaptive-grade.md), [38245](2026-12-11_discovery_rotation-exposure.md) and [38488](2026-12-12_discovery_objective-audit.md). With supplied composition on 18,038 development queries, the Structure control scores .576972 and a perfect reader of its first 128 could reach .934139. This test cannot recover catalogue or retrieval misses. Grade all issued compositions including those misses. No reserve access, promotion or public conversion.

Use the [predeclared fit](2026-12-12_discovery_rel-reader.md) and [label-blind menu](2026-12-12_discovery_rel-issue.md). Forecast RR through rank 25 of .595 joint, .592 CE and .584 prior. At fixed joint weights forecast .587 with disrupted sites and .591 with disrupted scans. Predict lower posterior negative log loss for joint than prior and a positive joint minus Structure RR change on indexed queries whose answers were never in the new reader's fitting menus. Preserve the original control's top 25 physical identifiers and expected RR, first and paid credits on every owner. Pairwise compare all six score rows including the control. Reserve calibration and full-menu likelihood for the five rows with a fitted miss event. An outside event competes in the posterior and receives zero rank credit. All relative score ties use the same competition metric tolerance.

Use 4,096 paired family draws, simultaneous 95% max-standardized-error bands across all pairwise contrasts for each endpoint within each population. The all-owner RR contrast family is primary. Other endpoints and slices are diagnostic. Include family effective counts and maximum share. Split the denominator by scan count, catalogue size, seen formula, native support, truncation, original negative exposure, new FIT menu exposure and control position. Report null probability and calibration including separate catalogue absences, truncation, and returned targets. Contacts denote physical representatives offered as competitors for other spectra. The supplied-composition population has an earlier truth-based precursor filter. No contrast measures public transfer.

CPU only. Under cpujob with two CPUs, forecast fixtures 2–5 CPU-s (.0014 CPU-h), 1 GiB RSS versus .3 GiB and .8s imports. Grade under 5 GiB, 53s, predicted 8–18 CPU-s (.005 CPU-h), 1.6 GiB peak RSS, floor .6 GiB and 2 CPU-s for imports and one pass over authenticated menus, 11.25M finite readings, 9.81M reconstructed negative ordinals and paired family draws. No dense molecule matrix read or new per-owner cache. The label attachment requires a signed score and menu first.

### 2026-12-12 · Before the new score release

38538 passed all 20 [fixtures](../../tests/test_discovery_rel_reader_grade.py), 2.16s pytest, .44 GB sampled anonymous and .45 GB resident. Check again on the already issued [38495 menu](2026-12-12_discovery_rel-issue.md) and [38420 credits](2026-12-12_discovery_join-grade.md). Verify the full slice of 5,003 original negative contacts using [the compact FIT witness](2026-12-12_discovery_rel-bank.md). Profile the all-owner 4,096-draw calculation using the archived ranks only, discarding all benchmark outputs. No new model score, fitting or grade. Budget 5 GiB, two CPUs, 53s, forecast 4–9 CPU-s and 1.3 GiB RSS vs ~2s and .5 GiB for imports, ordinal reconstruction and clustered reductions, zero GPU.

### 2026-12-12 · Archive and cost profile

38543 reproduced the supplied-formula control on every owner including exact first 25 identifiers, RR .57697218, first .45620357 and paid .86800089. The primary paired interval calculation cost .281s. Reindexing the already signed FIT witnesses instead of rematching the physical catalogue reproduced the exclusion hash, 309 fixed and 5,003 rotating contacts in 1.066s. Total 2.906 CPU-s (.00081 CPU-h), 1.034 GiB process peak and .554 GiB sampled anonymous. Reduce the full grade lease to 3 GiB and 31s, two CPUs, forecast 6–11 CPU-s, 1.4 GiB process RSS and zero GPU. Repeat fixture budget as before with two additional negative controls. Before comparing score differences require the scan reassignment at fixed weights to preserve exact molecular and null logits on every single-scan owner. This is an identity with identical inference batching.

### 2026-12-12 · FIT support audit

38550 passed all 23 fixtures in 2.71s with .46 GB anonymous and .47 GB resident. These include concentrated 3:1 families, unchanged singletons and rejection of a changed molecular support mask before opening answer ledgers.

The [new FIT menu](2026-12-12_discovery_rel-issue.md) is now signed. Before any new score, count exact contacts of the already graded 38420 answers among the 8,848,807 physical positions and check every stratum using the same archived grades. Expect 3,000–6,500 such answers. Require no contact among 2,931 novel inventories. Count indexed owners missed by the retained 128 separately. Budget 3 GiB and 31s, two CPUs, forecast 5–10 CPU-s and 1.4 GiB process RSS against ~2 CPU-s and .6 GiB minimum to read and verify the menus and replay negative ordinals. No new-model metrics or GPU.

### 2026-12-12 · Contact count before reader scores

38555 on FIT menu `4f791b4d0736f41aef76c3568963e30b9599ddeebdb3bf48a8e6790b5941a1d9` found 8,796 of 17,592 indexed answers among reader FIT competitors, above the predicted range. Of the 17,592, contact occurred in both rotations and menus for 3,130, in rotations alone for 1,873, in menus alone for 5,666, and neither for 6,923. No contact on the 2,931 unseen formulas. Label SHA `49c2ceba07c742a1b123072f81f87662371c3e5a638d493b156891b972ba9ee4`. There are 10,668 families with effective count 1,107.9 based on owner counts and largest share .02412. Profile over the archived comparator, all 27 initial strata and 4,096 draws took 5.84 CPU-s with 1.10 GiB process and .61 GiB sampled anonymous peak. The new score remains unopened.

Add descriptive slices for repeated versus singleton contact and common support where the same formula and deterministic control rank band (first, 2–25 or 26–128) contain both contacted and never-contacted answers. Do not infer contact effects from unbalanced frequency or from holding a coarse rank band fixed. Also calculate the extremes after dropping any single family from the RR change. The all-owner family bootstrap remains primary. Repeat the fixture budget.

### 2026-12-12 · Complete reader decision

38565 passed 25/25 evaluator tests (2.09s, .52 GB anonymous). [38570 grade](../../data/tmp/discovery_rel_reader_grade_20261212/grade.json) SHA-256 `852822f8f8800bc8cef87c92268add38cc55119c2e11d02f298921c09e052cbc`. [38567 tape](../../data/tmp/discovery_rel_reader_20261212/issue/scores.json) `c0359520b0624e9980de2b81546d7c1480c44453118f3abe2e34c9452edaa096`, [fit](../../data/tmp/discovery_rel_reader_20261212/fit/fit.json) `14db37500e09a07444b3409dd954221fc9fe315325ce867cafcfefe44c725e0f`, [menu](../../data/tmp/discovery_rel_issue_20261212/receiver/menu.json) `5d586a96fde657cbea08a0fb613434995d2c82ae497c3e7f7f623236e127e19d`. Both controls passed. All 506 singleton owners retained identical molecular and null logits after scan reassignment. Every control top 25 and expected credit matched 38420. Grade used 6.36 CPU-s, 1.23 GiB peak RSS, .76 GiB sampled anonymous, no GPU. The JSON records all 31 cells and paired contrasts.

| Score row | RR@25 | First | Paid | NLL | Miss probability | Miss Brier |
|---|---:|---:|---:|---:|---:|---:|
| Structure | .576972 | .45620 | .86800 | — | — | — |
| Joint | .469648 | .34458 | .81916 | 4.251 | .09665 | .07263 |
| CE | .435108 | .31267 | .78667 | 7.689 | .11787 | .10019 |
| Constant spectrum prior | .476132 | .34649 | .81644 | 3.412 | .08157 | .06121 |
| Joint with sites reassigned | .455976 | .33125 | .81134 | 4.308 | .09833 | .07153 |
| Joint with scans reassigned | .449885 | .32420 | .80746 | 4.409 | .10821 | .07758 |

The joint reader lost .10732 [−.11555,−.09909] RR relative to Structure. Leave-one-family-out changes range from −.10827 to −.10681. Giving families equal weight gives −.10624. The forecast .595 was high by .12535. All 18,038 owners contribute, including 446 absent catalogue keys and 742 more outside the first 128. The miss event occurred .06586 of the time. On 226 owners with predicted miss probability at least .9, mean prediction was .961 and frequency .513. The empirical constant-probability Brier score is .06152 as an in-sample reference. Mean null mass was .1319 on absent keys and .3969 on pruned keys. Conditional key NLL of 4.229 given retrieval accounts for 3.950 of 4.251 total joint NLL.

The award improved RR relative to CE by .03454 [.02657,.04251] and reduced NLL by 3.438 [−3.581,−3.296]. Joint lost .00648 [−.01473,+.00176] RR to prior and had higher NLL by .839 [.753,.925]. Joint beat misaligned sites by .01367 [.00782,.01953] and misaligned scans by .01976 [.01498,.02454]. These frozen interventions establish sensitivity, including possible distribution shift. Neither establishes a gain for the architecture over its input projection.

| Native rank or exposure | Owners | Structure | Joint | Joint change and simultaneous 95% interval |
|---|---:|---:|---:|---|
| First | 8,229 | .99997 | .73137 | −.26860 [−.28051,−.25668] |
| 2–25 | 7,428 | .29331 | .32084 | +.02753 [.01761,.03745] |
| 26–128 | 1,193 | .00000 | .05857 | +.05857 [.04379,.07335] |
| Unseen inventory | 2,931 | .53867 | .44092 | −.09776 [−.11942,−.07609] |
| In FIT reader menus | 8,796 | .64083 | .51911 | −.12171 [−.13279,−.11064] |
| Indexed but outside FIT menus | 8,796 | .54237 | .44400 | −.09837 [−.11024,−.08651] |
| Neither FIT menus nor rotation | 6,923 | .52979 | .43396 | −.09583 [−.10872,−.08294] |

Native bands use deterministic positions before expected tie credit. Weighted contributions were −.12253, +.01134 and +.00387. Joint improved 2,901 outcomes worth +.05253 and worsened 6,944 worth −.15985. Endpoint selection on native rank favors alternatives among native errors and penalizes them on firsts. Exact negative exposure alone cannot account for the loss. Common-support prior losses were −.11649 for contacted and −.11552 for never-contacted targets. Reader contact and native difficulty remain confounded.

### 2026-12-12 · Reverse contact test before counting leaders

A different shortcut could promote the other queries' FIT positives into the lead. Search for measured rival and training positive found [38467](2026-12-12_discovery_objective-audit.md), where deleting all FIT positives as rivals bought only .009692 under Structure. FIT pass 12 first .66275 with a constant spectrum and .88968 under CE, against .90724 reachable, raise concern that learned graph preferences encode positive role membership. On the sealed score matrix count what fraction of wrong leaders and displaced native firsts have been reached FIT positives. Compute how much an oracle removal of only those competitors can remedy, preserving all target and missing credits. Forecast .035–.075 gain under prior, .02–.06 under joint, less than the full shortfall. Include prior competitors the FIT search never reached as a separate sensitivity. This is a measurement using known supervision, never a serving policy or selection rule.

CPU fixtures under previous budget. One CPU audit via cpujob two CPUs, 3 GiB, 31s, forecast 4–10 CPU-s (.0028 CPU-h), 1.4 GiB RSS vs ~2s and .6 GiB for imports and one signed payload read. Zero GPU or new stored data.

### 2026-12-12 · False winners from supervised competitors

38578 passed 26/26 tests including the oracle fixture. [38580](../../scripts/discovery/rel_reader_contact.py) verified grade and tape again. Across 2,249,921 retained physical slots, 25,303 were indexed FIT positives, of which 23,882 also appeared as positive labels in reader training. At least one such trained positive appeared on 10,506 menus. For leader counts, use exact descending logits with issued position first on ties. Count wrong leaders only on 16,850 queries with a reachable truth. The RR effects retain tie-aware grading and all 18,038 owners. Simultaneous family bands cover all 23 comparisons.

| Reader | Wrong firsts won by trained positives | Lost native firsts won by trained positives | Oracle RR gain removing trained positives | Gain removing all indexed FIT positives |
|---|---:|---:|---:|---:|
| Structure | 629/8,621 | — | .00907 | .00969 |
| Joint | 1,114/10,634 | 320/3,148 | .01335 | .01371 |
| CE | 1,206/11,210 | 370/3,666 | .01252 | .01277 |
| Prior | 1,786/10,600 | 510/2,912 | .02067 | .02119 |
| Joint with sites reassigned | 871/10,875 | 226/3,311 | .01001 | .01040 |
| Joint with scans reassigned | 1,071/11,002 | 317/3,435 | .01252 | .01290 |

Removing every indexed FIT positive on both sides leaves joint minus Structure −.10331 [−.11190,−.09472] and prior minus Structure −.08934 [−.09758,−.08110]. The consistent advantage for FIT graphs among wrong leaders deserves investigation. The forecast overstated the scope for direct graph memorization. Removing these rivals explains only .00401 of the joint deficit. As a cross-check Structure's .00969 reproduces 38467. The read cost 3.99 CPU-s, 1.07 GiB RSS, .63 GiB sampled anonymous. No persistent arrays added.

Keep Structure for this comparison. The prior can learn a strong gradient from repeated graph neighborhoods even without new spectral input. Its training first rate grew from .35251 to .66275 while held first fell below the frozen projection. The corresponding full CE training NLL .098 against 7.689 on held menus suggests overconfidence, memorization, or a changed distribution when the inference search uses more supervised data. The aggregate contact controls rule out an explanation driven solely by direct key collisions. To distinguish transferable spectral evidence from graph frequency, measure the same graphs under matched changes of query assignment that hold search prices fixed. Test a learner whose correction is forced to cancel graph-only offsets under that control. The observed loss on native firsts makes preservation of already convincing answers the main requirement. No public score inference follows.

Reproduction uses `scripts/host/cpujob --mem 3G --threads 2 --time-limit 31s --name reader-grade -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.rel_reader_grade --issue c0359520b0624e9980de2b81546d7c1480c44453118f3abe2e34c9452edaa096 --fit 14db37500e09a07444b3409dd954221fc9fe315325ce867cafcfefe44c725e0f` on a fresh grade path. The [contact study](../../scripts/discovery/rel_reader_contact.py) reads the existing grade under the same CPU envelope and accepts no replacement pins.
