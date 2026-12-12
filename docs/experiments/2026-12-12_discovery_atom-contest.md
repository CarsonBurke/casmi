---
date: 2026-12-12
line: discovery
arm: atom-contest
status: completed
result: 41535 top15 conditional internal .65464→.84987, .25 update W1 −.00115 [−.00578,+.00279], H1 −.00852 and NP500 −.01186 [−.01970,−.00522].
topics: architecture, inverse, neural-ranker, training-recipe
code: scripts/discovery/atom_contest.py
scratch: data/tmp/discovery_atom_contest_20261212/
---

## 2026-12-12: atom-contest (discovery)

Search top 15 v13 and prior offset found [41475](2026-12-12_discovery_challenger-stress.md), [41148](2026-12-12_discovery_physical-list-calibration.md) and [41524](2026-12-12_discovery_atom-literal-two.md). The challenger alone is weak even on the incumbent prefix. Price an incremental likelihood conditional on a competitive set and the prior. Evaluate improvement over the supplied prior and against the whole deployment policy separately.

Take the leading 15 from the frozen 39785 donor-only OOF ranking, padded masks only. No truth insertion. The entire list is the intervention unit. Train only on target present for the within-prefix conditional objective, using the unchanged family split. Compare to [41502](2026-12-12_discovery_atom-council.md) scored on the v13 prefix and to v13 itself. Apply same policy on 40569 competition (known reference contains additional physical scores), and on native v13 W1, H1, NP500 top 15. Preserve all other positions. Both evaluation priors can represent components of the mark evidence that are absent from the training prior. No historical supervision. OOF acquisition controls do not remove structure exposure outside labels. No claims of unseen performance.

First preflight authenticates FIT, summarizes empirical mass of paid prefixes and calibration on training only, no model fit. Predict 48,000 of 61,952 targets and a <1.2 temperature on those 15. Two CPUs 4G 39s .005 CPU-h 2.5 GiB RSS vs ~5s verification .95 GiB anonymous, zero GPU. Same preflight records centre and spacing of priors without labels on the deployment menus. Architecture and projections before fitting.

### 2026-12-12 · 41529 and design

54,319/61,952 training rows within 15. Donor top-one .50270 conditional, corresponding mean probabilities .43140/.53295/.60882 at slopes .75/1/1.25 and NLL 1.60568/1.58109/1.63386. Median gaps to second/fifth/fifteenth .898/2.548/4.357. Among 816 complete W1 menus 1.570/3.381/5.678, 845 historical DB 1.536/4.851/8.817, 1,412 prospective 2.963/8.089/14.16. Sharper deployed priors and evidence dependence are expected. 2.57 scoped CPU-s 1.39 GiB RSS .75 anon.

Use the original logit as a fixed offset on the three score heads, including the provisional posterior used when comparing ion assignments. No rank, position or origin. Controls remove prior from the internal attention only while keeping the terminal logit, or exchange the posterior weighting for uniform. Score with full update and .25 update to account for possible overlap. Primary .25 vs incumbent on each exposed list, including no-op credit for answers outside top 15. Evaluate the model's own corrected posterior also on donor-only validation among present labels. Compare council with and without correction once issued. Require consistent improvement across W1, H1 and NP500 and no clear historical or prospective DB reversal. Predict .86 internal vs .65 prior, +.002 W1, +.006 H1, .000 NP500, −.001 historical DB, +.006 prospective DB. Predict full effect worse than .25 on v13, driven by spoiling incumbents.

64-owner updates, shuffle length cohorts and complete the final batch with 17 more from training. Same 24 epochs as 41470 with best held NLL. 96-step profile plus largest lengths, validation same size control as 41496. Estimate 15 GPU-s .005 CPU-h 2.9 GiB RSS vs 6s setup, 2 GiB anon, 4G 2 CPUs 14 GiB device 49s. CPU support fixtures 3G 2 CPUs 30s .003 CPU-h .9 GiB RSS vs .5 for imports. Prior control independently recorded from original addresses.

### 2026-12-12 · 41533/34

3,531 validation owners retained among 4,008, donor .654635 NLL 1.584803. Two CPU fixtures pass, .47 GB anon. 41533 16.13s, 16.53 CPU-s, 2.76 GiB RSS 2.01 anon, 9.10 device reserved. 14.34/17.76ms concurrent at widths 24/32, 535/294 batches of 849. Project 20,376 updates ~350 GPU-s concurrent and .10 CPU-h, ~2.8 GiB RSS vs 2.01 anon, 6s upload and ~50s dense. 4G host, 12 GiB device, 2 CPUs 429s. Fixed predeclared 24 passes, same shared checkpoints. All 15 present for training and validation. Prior + chemistry + global + learned competition. The control evaluates the same score with posterior attention conditioned only by chemistry and the terminal prior still present.

### 2026-12-12 · 41535 issuance lock

Use scripts.discovery.atom_contest_issue, atom_contest_grade on all five panels. 3,782 owner menus at 15 offers x8 quadrature views (empty/padding masked). Upper 453,840 candidate view exposures, one shared molecule pass, two calls to the full spectral reader per view (with and without prior in provisional probability), all intervention columns. Prior subtracted in FP32 before averaging, then restored at archive precision. Exact native lexical order on v13. Retain original credit including any existing baseline tie if slot unchanged, otherwise stable order among the top 15. Report all-owner point and family intervals, conditional NLL and head transitions. No public claim.

Predict 14 GPU-s .006 CPU-h 2.7 GiB RSS, vs ~5s setup 1.6 GiB anonymous plus .45M interactions, 4G host 8 GiB device 2 CPUs 42s with co-run. Grade 5G host 2 CPUs 49s, .007 CPU-h 2.8 GiB RSS 1.4 anon vs ~8–14s restoring signed controls. Two grade fixtures 3G 2 CPUs 29s .002 CPU-h ~1 GiB RSS vs .5 imports.

### 2026-12-12 · 41535, 41548 and 41550

NLL selection epoch 13 of 24, 3531 retained validation .849867, NLL .708325. Fit 56a48aea4ef9655c4a9015b25c7953cfb7f6d63d1fbaf95e4c28ff24ace7ce3e. Issue c6daebc19edb073359fef127b60ed71fdb512a1cf5ddb95de5411151621f44fe. Grade 18d2f718cfa77ccba78b854fe3e6d56513882ad5259d07f7c4a82f626608e31a. 41534/42 four CPU fixtures passed.

| Panel | present | .25 all delta [95%] | lost / rescued heads | full delta |
|---|---:|---:|---:|---:|
| history |513|−.00348 [−.00937,+.00284]|13 / 5|−.01391|
| prospective |1223|+.00377 [−.00074,+.00822]|15 / 19|−.00561|
| W1 |762|−.00115 [−.00578,+.00279]|6 / 6|−.04967|
| H1 |122|−.00852 [−.01914,+.00010]|2 / 0|−.06132|
| NP500 |474|−.01186 [−.01970,−.00522]|10 / 0|−.07533|

W1 full 81 spoiled and 16 restored. Removing the conditional prior from the rival pool only leaves W1, H1 and history point effects unchanged. Calibration given an OOF donor is insufficient under the alternate candidate and prior policies. The stronger retrieval scores may duplicate spectral evidence, or the likelihood could have learned a preference for the specific FIT mixture. No submission. 377.63s training 374.67 CPU-s 2.77 GiB RSS 1.98 anon 9.10 reserved. Issue 8.63 CPU-s 2.79 RSS 1.97 anon 2.20 reserved, grade 9.79 CPU-s 2.47 RSS .90 anon.
