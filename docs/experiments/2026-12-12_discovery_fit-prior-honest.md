---
date: 2026-12-12
line: discovery
arm: fit-prior-honest
status: completed
result: "39613 issued corrected donor priors for all 70,902 training owners. Mixed projection exact on 33,685,504 responses (39621). Two donors had no reached LIPID MAPS answer and learned below −10 log odds."
topics: inverse, architecture, training-recipe, formula-adduct, eval-protocol
code: scripts/discovery/fit_prior_honest*.py, tests/test_discovery_fit_prior_honest.py
scratch: data/tmp/discovery_fit_prior_honest_20261212/
---

## 2026-12-12 · Refit the four routes on a search model with direct training exclusions only

Records search for fit-prior found [39429](2026-12-12_discovery_fit-prior.md), [39469](2026-12-12_discovery_fit-prior-exposure.md), [the independent replacement sampler check](2026-12-12_discovery_fit-structure-audit.md) and [the new issuer](2026-12-12_discovery_fit-structure-issue.md). The earlier calibration was clean in its own positive exposures, but its inherited Structure training removed all scoring answers from the negative drawing pool. A new calibration must be computed on the new signed menus, with new targets. Reusing the earlier features or loss slots would leak that training dependence.

Match the family geometry and loss in 39429. Fold 1 scores from direct donor 2, 2 from 1, 3 from 4 and 4 from 3. For each pair, inherit the Structure parent excluding fold 0 and the entire pair from supervised fitting. Its negatives may include the unlabelled drawings of receiving families. Inside a donor, calculate every coefficient-training example's graph and ion evidence from a second family-disjoint partition, including its own active vocabulary and normalization. Fit graph only and graph plus public independently. At export, recombine sufficient statistics of both donor halves for the same receiving fold. Do not pool roots. Input is the new menu's physical positions and prices, a catalogue-only projection of rooted drawings and licensed public counts, and the pre-existing signed FIT ions. Keep one authenticated target file per direct role, checked against its owners, acquisitions and family bytes. No access to outer scores, development or test labels. Training product only.

Hypotheses. Small aggregate shifts in confidence despite 15,885 receiving positives entering the revised negative stream. Predict 6,500–6,950 outside examples among 70,902 FIT owners, 5.9–6.3M distinct physical drawings, native slopes .87–.99, synonym 1.55–1.82, and the rare LIPID MAPS indicator unstable across the four fits. If the old selection rule was deciding which families won, expect much larger slope shifts or perturbation of the direct donor support. The [separate paired comparison](2026-12-12_discovery_fit-structure-issue.md) identifies actual changes of the ancestor. No new serving prediction from these training diagnostics.

CPU fixtures and pinning through cpujob, 2 CPUs 3 GiB 32s per operation, .002 CPU-h, .7 GiB anonymous vs .45 GiB imports and 1.5s source verification. CPU projections from [38549](2026-12-12_discovery_rel-sites.md) and the authenticated public bundle in physical order. 4 CPUs 5 GiB 86s, ~24 CPU-s (.0067 CPU-h), ~1.9 GiB RSS and ~1.1 anonymous, vs 18.23 CPU-s 1.32 GiB RSS .70 anonymous for a similar graph projection without public evidence or target checks. 2.42 GB staging, only seven packed public bytes per drawing. No per-drawing parsing.

Proposed 2 CPUs mlq priority 2 gpuscope 4 GiB host, 9 device, 47s allowance. 24–37s and .008 CPU-h, 3.9 GiB RSS and 2.7 anonymous vs 39429 peak 3.87/2.79 GiB. Device 6.8–7.3 vs 6.6 allocated on previous menu. Use one worker with a shared immutable graph table, four single-role physical producers. Overlap CPU verification in pairs while preserving each independent training witness and never sharing label arrays. Actual prior GPU kernel work 8.04 + .73 + 1.13 + .68s with 25.69 CPU-s job aggregate, the rest of 36.32s was publication and physical witness overhead. Fresh parity 2 CPUs 3GiB each host and device 21s, forecast 4–7s and .002 CPU-h 2.3 GiB mapped RSS 1.5 anonymous vs 39470 2.75s call, 2.24 RSS, 1.44 anonymous and 1.02 device. Check independent dispatch, exact scalar responses and all coefficient bytes under sparse mixed ownership on TRAIN only. Require lead approval before GPU.

### 2026-12-12 · Preflight

[39546](2026-12-12_discovery_fit-structure-audit.md) verified all 54,003,408 sampled negatives under the direct-only exclusions, including 104,348 comparisons with 15,885 receiving answers. [39573](2026-12-12_discovery_fit-structure.md) direct parents 663d21ef use this 472c449a support. 39571 six projection and routing fixtures passed .44 GiB anonymous. Independent review found no old-menu or old-target read. Add an explicit per-call target digest to the worker's existing owner and asset verification. Keep the signed projection available for further training controls. Approved four-way calibration and parity under the proposed envelopes.

### 2026-12-12 · Frozen direct role plan

39605 [projection](../../data/tmp/discovery_fit_prior_honest_20261212/inputs/receipt.json) c9dd7d161b7f6cc8146f7f0db10e6eaddf55219b1a596b1125ecb6ddfa9c6388 from b8d6b588 and [39600](2026-12-12_discovery_fit-structure-issue.md) label identity 629cfcf1. 6,067,311 distinct structures plus padding, 8,848,807 real positions. The new corpus has 6,541 absent examples. 21.33 CPU-s, 1.30 GiB RSS, .74 anonymous, 2,408,697,483 retained bytes. 39612 pinned nested plan 14c01281a257ab150d79b375c984c1c82f3f9b91eaca7be5b02e58440b3dbfdf in 1.60 CPU-s .84 GiB RSS .38 anonymous. Four roots authorized under the above caps.

### 2026-12-12 · Direct-only search roots ready for the real FIT competition

39613 [weights and model contracts](../../data/tmp/discovery_fit_prior_honest_20261212/fit.json) be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a. All four readers used the single new Structure parent for their pair, with 39546 sampler support, and the 39594 prices. Prior support was kept isolated for matched control trials. The [new API](../../scripts/discovery/fit_prior_honest.py) verifies the menu, upstream producer, assignments, every direct role, independent ancestors and the four parameter files. It rejects previous-release bank types.

|Scoring fold|Donor|Outside|Ion cells|Transfer slope|Joint slope|Synonym|LIPID MAPS|Offers|Exposed owners|Reached answers|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|2|1,613|1,526|.91948|.91266|1.6501|−10.697|23|7|0|
|2|1|1,565|1,455|.91940|.91205|1.6666|2.336|124|24|11|
|3|4|1,608|1,451|.90929|.90441|1.6789|−.253|19|12|4|
|4|3|1,755|1,449|.90900|.89947|1.7374|−10.846|54|18|0|

Native and synonym slopes are stable under the corrected support. Rare membership coefficients with no reached answers are large. In the conditional solver the penalty on raw log odds equals the mean squared feature difference versus the native leader. Sparse values can have a very small penalty. The counts in this table do not measure conditional probability mass or exposure to the active decision, which require a separate read. No intervention in the application of this release.

39613 19.16s, 22.59 CPU-s, 2.55 GiB anonymous and 6.60 allocated / 6.76 reserved on device. Two verification threads mapped up to 6.60 GiB in the controller, compared to the 3.90 GiB single-worker prediction. Both map the same measurement files independently so some shared pages are counted twice in process RSS. Group resident peak including page cache was 3.80 GiB, and worker peak RSS was 3.44 GiB. This overlap reduced elapsed time relative to 39429's 36.32s on similar work. 39621 fresh-process checks on 1,028 mixed-order sparse owners (257 per fold), bitwise exact scores for all 16,842,752 cells per model and exact coefficients for every donor. 1.67s load, 2.93s total, 4.15 CPU-s, 2.34 GiB RSS 1.37 anonymous 1.02 device. Retain 2,991,633,438 bytes including the verified drawing and evidence projection for training controls. This is a training input. No validation or serving pin was issued.
