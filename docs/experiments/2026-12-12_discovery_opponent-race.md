---
date: 2026-12-12
line: discovery
arm: opponent-race
status: completed
result: "42032 balanced vs rank DB128 internal RR .79554→.80406 ±.00370 paired SE, nominee NLL worsens .01367. 42034 weaker .25 incremental update on five exposed panels, all paired intervals include zero."
topics: training-recipe, neural-ranker, inverse
code: scripts/discovery/opponent_race.py
scratch: data/tmp/discovery_opponent_20261212/
---

## 2026-12-12: opponent-race (discovery)

### 2026-12-12 · Matched competition design

Search balanced rival found none. [41306](2026-12-12_discovery_atom-race.md) establishes exact conditional sampling correction for exponential races. [42000](2026-12-12_discovery_opponent-transfer.md) shows matching on atom, bridge and exclusive spectral current reduces discrimination of FIT contests from v13 on previously exposed cases, without any outcome labels. Test if a new, FIT-only nomination system replicating this kind of ambiguity improves *judgment*. Use only the predeclared balanced pair functional. Never use any fitted domain classifiers or measurements from exposed data to train, score or nominate FIT opponents.

Freeze a four-alternative queue around the leading 39785 candidate on each owner before any FIT positives are read. Exclude other formulas. Score each rival as mean of atom-environment Dice and 1 mDa quantized bridge-side Dice, minus the sum of currents accounted for on only one side and .04 ln(ordinal rank), breaks ties by 39785 order. Every rate starts at rank^−.85 across all formulas. Add 1.5 to the leading offer when the queue is nonempty, then +.95, +.75, +.55, +.35 to the selected rivals. Keep positive exposure for every original alternative. Control uses original rates. Empty queue is unchanged. Recompute both races each pass. No answers, exposure features, panel-trained parameters, or classifier outputs in the clock table. Reuse 41994 FIT-only projected positions, fill only the rest via its exact path.

Run identical shared nested full/major observation readers, strict sampling over all scans, blank external prior, eight choices (positive plus seven) with exact conditional log offsets at all three choice heads, K2 and decoder supervision. 61,952 FIT retained internal training, fixed 24 passes and select minimum full view-0 NLL on untouched 4,008 DB128 validation. Use all 128 options without race offsets there. [Nested](2026-12-12_discovery_atom-nested.md) has 23-way observed prices and a different family of negatives. [Horizon](2026-12-12_discovery_atom-horizon.md) includes additional deployment-only owners, so it cannot establish the causal effect of nomination.

Predict +.004 on internal full-slate RR, and +.002 W1/.003 H1/.002 NP500 conditional increments added at .25 relative to unmodified rates, less on raw products. Also report exposed blind increments and direct posterior updates. Use frozen dynamic axis and 15-way grading with all missing owners retained. No promotion, protected data or submission. Validation cannot distinguish absence from unpaid because it is restricted to retained. No held or exposed role used in a FIT minibatch.

CPU full queue projection 5G 2 CPU 82s .012 CPU-h 3.7 GiB RSS/~1 GiB anon. Minimum hash ~2.5 GiB, prior matched sample ~4.5 CPU-s in scope with overhead, additional 62,167 owners at ~.25 ms each. Output 4 bytes per query plus binding. CPU fixtures 3G 2 CPUs 38s .003 CPU-h 1 GiB RSS/.7 GiB anon vs ~.6 GiB imports. Profile via lead after review, 5G 2 CPUs 19 GiB device 106s, 37 GPU-s .012 CPU-h 3.2 GiB RSS/~2.1 GiB anon vs ~7s staging, 96 steps × ~15ms median and cold captures on every width. Prior 41907 and nested jointly bound graph and observation footprints. Full budget after profile.

### 2026-12-12 · 42007/08

Queue fef52ddebb0b985b90d4c42c195114a12dd0a80c421251cd5d991b3a945a7ecc. Reused all 8,735 FIT projections. 58/73/72/52/70,647 owners with 0/1/2/3/4 nominees. 37.85% beyond 15. 42007 27.29 CPU-s 3.13 GiB RSS/.67 anon, 4.49 with page cache from disk-backed geometry. 42008 three tests pass, .58 GiB anon. Borrowed only training step and draw schedule from Horizon/Supply. Base constructor loads independent FIT, no supplemental graphs, labels, or measurements.

### 2026-12-12 · 42010 GPU profile and full costs

97 steps 3.93s, validation 80 rows .178s, elapsed 9.21s, process 14 CPU-s 3.04 GiB RSS/2.29 anon. Device 8.42 GiB reserved. L24/32 dominate 304/168 steps 13.67/15.27 ms. L48 and L96 only single cold observations each, estimate ~24/50 ms respectively from 42006. 24×(7.04s step floor + ≤8.9s observed validation extrapolated from width extremes), plus 9s staging. Estimate 330 GPU-s/.095 CPU-h per arm unshared, up to 2.1× wall under contention per earlier reader fits. Limit 837s. 5G 2 CPU 11 GiB device each to permit concurrency, ~3.2 GiB RSS expected. Host page-cache reclaim in staging, anon comfortably below. Five-panel issuance per arm 6G 2 CPU 9 GiB device 63s ~24 GPU-s .007 CPU-h 3 GiB RSS from 41969 ~18 CPU-s plus imports, same architecture and tapes. Grade 5G 2 CPU 47s .005 CPU-h 2.6 GiB RSS vs 41972 ~12 CPU-s/.95 GiB anon and now includes signed N-free O4 subgroup.

Correction of interpretation before fit. The exchange offset exactly accounts for the sampling odds under fixed candidate logits. Competition also conditions on the resulting slate, so the offset alone cannot guarantee unbiased full-menu predictions. Training and validation receive no external prior. Conditional issuance adds the incumbent to competition, blind issuance omits it. Matched codes and starting states can still yield different execution orders, graph bucket sizes and alignment negatives.

### 2026-12-12 · Paired read specification

After initial training observation (.53427 balanced vs .55093 rank first pass) and before any exposure, specify a paired comparison of the two signed issues. Reuse the established grade and family bootstrap over all owners, add direct balanced − rank contrasts at .25 for each of the seven responses. As a targeted physical mechanism diagnostic, among same-formula top-two races with the correct key in that pair, stratify into near-identical (mean atom/bridge Dice ≥.90, exclusive current ≤.01) and remainder. Predict greater conditional advantage of balanced on near-identical pairs than on other pairs after using unpriced, full minus strong increments. Measure pairwise log loss under the original score and both full-minus-strong increments, as well as signs of bare response margins. Where W1, H1 or NP500 are concerned require exact leader and second position alignment with 41540. Descriptive conditional on rank support and exposed pair selection. Perform both grades and these paired intervals together to avoid double-loading labels. 5G 2 CPUs 70s .009 CPU-h ~2.8 GiB RSS, 1.3 GiB anon vs shared loading ≥12 CPU-s plus ~4 CPU-s extra bootstrap for 5 panels. CPU fixtures 3G 2 CPUs 38s .003 CPU-h .9 GiB RSS vs .6 GiB imports.

### 2026-12-12 · Internal held diagnostic

42019 paired grading fixture passed, .58 GiB anon. At pass 8 observed balanced .73867 rank .72938. With training fixed, ask whether increased attention to the nominated rivals resolves those comparisons under the **same full field** of 128. On selected checkpoints replay all internal 4,008 validation owners using exact full-view zero and zero external prior. Check agreement with corresponding signed training checkpoint validation. Compute true-vs-rival binary log loss and tie-aware accuracy separately on nontruth nominees and an equal count of nontruth same-formula earliest remaining nonleader positions for each owner with both kinds. Keep both cohorts identical. Predict larger improvements for nominees in log loss and pair accuracy, controlling for lead correctness. Also report head-to-head loss versus unmodified leader and full-slate paired family uncertainty. The held split selected the checkpoints, so treat as mechanistic. Compare full and strong shared heads to isolate the role of restoring weak ions. 5G 2 CPU 11 GiB device 61s ~21 GPU-s .007 CPU-h ~3.2 GiB RSS/2.3 anon vs shared staging 5s + two passes at 3.7–4.4s contended. CPU fixtures 3G 2CPU 38s .003 CPU-h 1 GiB RSS vs .6 imports.

### 2026-12-12 · Runtime calibration

42027 internal assay fixture passed .60 GiB anon. Independent static review found no matching or masking discrepancy. Pair margins condition on full-menu competition, so restoring observations also changes context. The same-formula pair control matches counts and takes earliest other alternatives. The separate leader comparison includes all formulas. 41969/42012 used 3.42/3.38 device reserved and 1.93/1.87 anon while issuing this model. Reduce issuance reservation to 5 GiB device 4G host per arm. 42010 capture and backward at 8.42 GiB upper-bounds the forward-only internal replay except for the second readout and retained scores (<100 MiB), reduce assay to 10 GiB device 5G host. No change to the evaluation rules.

### 2026-12-12 · 42015/16 and 42032 internal evidence

Balanced 42015 c2d44b35a583742d04ab1ec4c979c4f9cafe2d88c41cefb4780da05e13e785a3 selected 22, rank 42016 88c4b181762fcdebbd0229eb242704052fae1613984e153d563bebe85900dcb8 selected 21. Shared card, 479.85/482.09s elapsed, 470.06/472.14 process CPU-s, 3.09/2.97 GiB RSS, 2.30/2.24 anon, both 8.55 GiB reserved. Common L24/32 medians ~30/32 ms shared vs 13.67/15.27 profile, validation ~4s instead of ~9s estimated from extremes. Steady step throughput matches the combined-work forecast within ~10%. Both completed 24 passes with 484 updates/pass. Selected advantage partly depends on checkpoint choice. At pass 24 balanced .80100 vs rank .79748 (+.00352).

[Held comparison](../../scripts/discovery/opponent_assay.py) 42032 internal.json 00ffb52edc6926908fdd49d899b14023e2ab57dfad93f0a1ed4ccc452204fb1e. 16.86 process CPU-s, 3.53 GiB RSS/1.74 anon, 5.04 reserved. Maximum replay drift 2.99e−8. Internal retained validation after selecting minimum full NLL. Effects balanced minus rank, family-cluster SE treats selected models as fixed.

| Score on 4,008 | rank | balanced | effect ±SE |
|---|---:|---:|---:|
| Full RR | .79554 | .80406 | +.00852 ±.00370 |
| Full first | .68388 | .69885 | +.01497 ±.00609 |
| Full NLL | .96012 | .95520 | −.00492 ±.01767 |
| Strong RR | .76768 | .77442 | +.00673 |
| Restored RR gain | .02786 | .02965 | +.00179 ±.00377 |

The mechanism prediction failed. With scores fixed in 128-way competition, compare to equal counts of nontruth nominees versus earliest available same-formula nonnominees on 3,911 owners excluding the leader as an opponent. Rank already beats nominees .93412 of the time vs .97074 for others. Balanced changes these by +.00021 ±.00217 and +.00047 ±.00149. Nominee binary NLL worsens .14429→.15796 (+.01367 ±.00581), relative change versus other opponents +.00914 ±.00562. Among 1,754 correct leaders nominee accuracy moves +.00390 ±.00319 and NLL −.00109 ±.00522, among 2,157 incorrect −.00278 ±.00312 and +.02567 ±.00978. Versus all 2,243 incorrect leaders (including cross-formula) accuracy changes +.00022 ±.00622. The higher full RR does not establish a specific improvement at resolving these closer alternatives. It may involve the other tail competitors or a redistribution of errors across owners, since RR depends on the joint rank and gives substantial weight to the last inversion.

### 2026-12-12 · 42030/31 sealed issues and 42034 paired grades

42030 balanced d58643732d8016a1e5e5361331d949697d78879730e66f514358534ec30176c8 and 42031 rank abad32186dcad3e249addec8657b21caec6a641473a24677e98181d3b63121b2, 13.96/14.36 process CPU-s, 2.81 GiB RSS both, 1.92/2.01 anon and 3.42 reserved each. [Paired grading](../../scripts/discovery/opponent_compare.py) 42034 14.72 CPU-s 2.56 GiB RSS/1.00 anon. compare.json 79b93b6362428cd3f2e2044c3860a479cf3b9efb4aceccc2d546e489db27e83a, balanced grade 064467738a2d636f0d552cacd2fc3c1d50087d9fad30985874816a172f7a3bda, rank 975463e4e51ee1371201a08f4edf7564e3a2e0533c94a4664bf361ec413873c6. All 15 address and response alignment checks pass. Marginal 95% paired family intervals per exposed role. All owners included, including missing. First two columns are changes from incumbent with .25 × (full − strong), computed with provisional external prices. Blind removes prices during the update calculation. Full uses .25 × (full − provisional external price).

| Panel | rank | balanced | balanced − rank [95%] | blind rank / balanced | full rank / balanced |
|---|---:|---:|---|---|---|
| history | +.000635 | −.000007 | −.000641 [−.004091,+.002481] | +.000663 / +.000006 | −.001563 / +.002589 |
| prospective | +.005283 | +.004199 | −.001084 [−.003817,+.001580] | +.005283 / +.004547 | +.007093 / +.007237 |
| W1 | +.000391 | +.000246 | −.000146 [−.001241,+.001081] | +.000391 / +.000277 | −.007573 / −.004987 |
| H1 | +.004420 | −.003133 | −.007553 [−.017943,+.000005] | +.001173 / −.003133 | −.004603 / −.014479 |
| NP500 | −.000432 | −.000606 | −.000175 [−.003330,+.002996] | −.000432 / −.000606 | −.018031 / −.014533 |

W1 N-free O≥4 (253) conditional −.000552 rank and −.000822 balanced. On correct-within-top-two same-formula pairs with mean Dice ≥.90 and exclusive ≤.01, balanced − rank blind binary NLL relative to other pairs is mixed. In the table order near counts 163/314/397/34/232 and Δ NLL −.00111/−.00212/−.00056/+.00676/−.00133. Other counts 225/767/264/52/181, Δ −.00670/−.00122/−.00278/+.00243/+.00109. A small conditional loss reduction need not change ranks. These exposed panels have overlap and selection effects, especially W1 and history sharing spectra. Five directional losses cannot be interpreted as independent trials.

No promotion. Sampling more high-overlap rivals made the training comparisons harder and improved internal full rank. It did not demonstrate better incremental v13 judgment. The existing exposures distinguish a useful prospective increment from an accurate production correction only weakly. A stronger intervention should target discriminating reaction evidence directly and measure its incremental likelihood at matched existing support.
