---
date: 2026-12-11
line: discovery
arm: transport-bounds
status: completed
result: "490 eligible timsTOF development owners. Acquisition-only cell weighting at ≤10× under host margins allows 19.86–62.60% masked, excluding the .15 scenario. Matched full−Direct signs reversed on both held libraries."
topics: eval-protocol, instrument-shift, shortcut-leakage, board-probes
code: scripts/discovery/transport_bounds.py
scratch: data/tmp/transport_bounds_20261211/
---

## 2026-12-11: transport-bounds (discovery)

### 2026-12-11 · Preregister the joint acquisition and population stress

The [acquisition audit](2026-12-11_board_acquisition-shift.md) verified 1,213/1,213 visible scans are training copies. Its host weighting followed by .85/.15 normalization violated the scan median constraint. Its uncapped empirical acquisition-cell envelope identified no direction among 231 historical pairs. [Direct mask recognition](2026-12-11_v34_slate-controls.md) and [leader pricing](2026-12-11_discovery_leader-channel.md) suggest the composition of validation proposals may encode masking. Direct answers and [the aggregate historical analysis](2026-12-11_board_paired-deltas.md) have already informed development. Test [joint constraints](../ideas/joint-acquisition-bounds.md) without fitting any predictive method or using public outcomes as calibration data.

Only the 845 archived development owners. Primary cohort excludes the six owners in the three exposed writer families as in 36895. Preserve the full cohort as an audit. Verify signed acquisition weights and owner order against the paired archive and recompute visible acquisition cells using the frozen raw source and mapping. The visible 400 are an input-only execution and support control. Never infer identities or outcomes for them. The [host description](2026-11-28_kaggle_board-protocol-cell-panel.md) constrains the aggregate full scoring population. The hidden public subset is unknown.

Use the pre-existing acquisition cells of exact scan count, mass band at 348 and 550 Da, positive and negative polarity present, and multiple measured precursors. No outcome, instrument library, route or candidate enters this definition. Compare both directions of held timsTOF-library transfer after source-side family exclusion. Predict target means by source means in each shared cell, retain unsupported mass as worst-case bounds, and report the effective number of weighted families. Include a finer diagnostic counting common cells with both mask states and estimate how much apparent mask separation by the generated fraction survives comparison within library and acquisition cell. Show a wider-support sensitivity collapsing counts above three to a single group and retaining mass alone. This is descriptive, with no learned weights or ranks.

The outcomes are validation mask incidence, generated fraction among all Direct proposals, and paired RR25 contrasts on the frozen archive. Read the [locked intervention](2026-12-11_v33_response-transfer.md) strict same-formula cross-source changes vs Direct for full, raw Forward, always preferring catalogue, and always preferring generated. Retain untouched owners as zeros and reproduce the aggregate read first. Use v13 shipped minus v8, v15.9 minus v13, v30 minus v28, v31_f010 minus v30 and v31_f035 minus v31_f010 as historical diagnostics with their archived conditions. No current pipeline rerun. No identification claims from inherited historical supervision or validation masking. Include historical responses only on development rows, no public-score optimizer.

Use timsTOF and supported host mass 157–1159 Da and 1–16 acquisitions. Constrain half at or below 348 Da, median count three and mean 3.75 as a scenario, with a no-mean sensitivity. Compare the frozen acquisition-only weights, class normalization afterward and joint minimum-relative-entropy balancing. The .15 masked share is a hypothetical composition for stress, never a known test margin or a model input. Compute linear extrema over empirical cell weights. First keep mask proportions within acquisition cells fixed. Then allow a factor three change in those odds and arbitrary odds within observed support. Keep outcomes fixed within acquisition and mask cells. Measure the smallest cap on the target to empirical joint-cell density ratio needed to attain the constraints. Report bounds with cap ten and no cap. Also report the minimum unsupported mass for feasibility under the fixed-odds tenfold cap and the effect of allowing up to .10 mass on unknown acquisition strata with arbitrary class, mass band and outcome. A missing acquisition can have 1, 3 or 16 scans, covering all required moment extrema. Include an uncertainty warning for sparse strata and changing retrieval support. These are assumption-conditional ranges, not confidence intervals.

Expect masking and generation diagnostics to shift across acquisition-matched libraries. Predict that recovering the original .15 while retaining the host scan constraints will require substantial concentration or an explicit shift of conditional masking. Expect no generalizable source-only rule and materially wider score uncertainty than .01. A transfer claim requires held-library agreement as well as sign stability.

CPU only via cpujob. Preflight one narrow signed roster, metadata and source check at 2 CPUs/2G/24s, floor .4 CPU-s and .1 GiB, expect 1–4 CPU-s and .4 GiB. Fixture tests on synthetic rows 2 CPUs/2G/24s, floor .8 CPU-s and .2 GiB, expect 2–6 CPU-s and .5 GiB. Full analysis via 2 CPUs/3G/52s, minimum ~2 CPU-s and .55 GiB from 36187 plus one grouped pass over the 3,499 duels. Expect 4–15 CPU-s (<.005 CPU-h), ~.95 GiB peak RSS. Only aggregate output. No GPU, private data, confirmation sets or retraining.

### 2026-12-11 · Joint constraints and matched replay

36953 verified the acquisition weights and the [Direct counts reference](../../data/tmp/v34_slate_controls_20261211/report.json) c564e246 in .72 CPU-s, .30 GiB RSS. 37001 passed eight [synthetic tests](../../tests/test_discovery_transport_bounds.py). 37008 ran [the reader](../../scripts/discovery/transport_bounds_read.py) in 2.25 CPU-s, .619 GiB RSS and .32 GB peak anonymous. 37017 checked the [aggregate report](../../data/tmp/transport_bounds_20261211/report.json), 73,008 bytes SHA-256 1b314f31207230706638605dfe29a95ec91e66240b64e10f7f5c7f2ef9d5aabb. The control has 845 owners, 496 on timsTOF. After the external writer-family exclusion, 839 remain, including 493 on timsTOF and 490 inside the host range. Five of 400 visible training-copy owners have no exact acquisition cell in the retained source after further purging shared families. The coarser cells cover all 400. Those counts say nothing about hidden chemistry or public membership.

The following are conditional **development contrasts** on each matched target support. A source prediction weights the opposite library by the exact target distribution of supported acquisition cells after dropping all its relatives.

| Target | Matched | Source family ESS | Masked prediction → actual | Generated fraction prediction → actual | Full − Direct prediction → actual | Forward − Direct prediction → actual |
|---|---:|---:|---:|---:|---:|---:|
| NP | 149/193 | 105.7 | .52262 → .52349 | .63649 → .52300 | −.00540 → +.01544 | −.00698 → +.01024 |
| Enveda-180 | 284/300 | 43.9 | .52073 → .48592 | .49894 → .63389 | +.05279 → −.01123 | +.03900 → −.01299 |

Even arbitrary generated fractions on the 16 unmatched Enveda-180 targets leave [.47233,.52567] versus .63520 observed, assuming exact transport of empirical source cells. The coarse cells cover 166 NP and 300 Enveda-180. The sign errors for full and raw Forward persist. The raw generated fraction alone ranks masked higher within NP at AUC .45029 unconditionally, .58584 within exact cell, .50329 in coarse cells. Enveda-180 gives .65245, .64274 and .65679. Pair counts within exact cells are just 332 and 1,790, respectively, with shared families removed. This scalar differs from the [six-count classifier](2026-12-11_v34_slate-controls.md).

| Weight scheme on the 490 | Masked | Mean scans | Fraction >3 | Fraction ≤348 Da | Family ESS | Full − Direct | Forward − Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Host only | .44960 | 3.750 | .5000 | .5000 | 118.7 | −.00607 | +.00734 |
| Then normalize by mask | .15000 | 3.824 | .5134 | .5157 | 90.3 | −.04461 | −.02062 |
| Joint entropy projection | .15000 | 3.750 | .5000 | .5000 | 100.7 | −.04497 | −.02220 |
| Joint, drop scan mean | .15000 | 2.668 | .2461 | .5000 | 182.7 | −.04059 | −.04127 |

The joint projection allows the relative weight of masked cases to change within acquisition cells and has no density cap. It preserves all the stipulated marginal constraints. Always choosing generated in the registered strict cross intervention loses .11506 under this projection, always choosing catalogue loses .01081. The full 845 control restricted to its 493 eligible owners gives −.04506 full and −.02228 raw.

| Within-cell mask odds tolerance | Minimum density cap for .15 | Mask range at ≤10× before imposing .15 | Full − Direct range at .15 and ≤10× |
|---|---:|---:|---:|
| Fixed | 12.25 | [.19865,.62599] | infeasible |
| Factor three either way | 6.17 | [.09692,.81980] | [−.10343,+.03158] |
| Unrestricted over observed states | 4.22 | [0,.99830] | [−.14251,+.07914] |

The density is relative to the empirical acquisition × class frequencies among 490 owners. With fixed odds and cap ten the .15 scenario requires at least .03402 unsupported mass. Allowing .10 gives a full − Direct range [−.15758,+.13743]. Without a cap and with fixed odds the corresponding range on observed support is [−.34375,+.12500]. Dropping the mean scan count while retaining the medians leaves a minimum cap of 10.56 at fixed odds. All calculations condition on the chosen cells and their empirical means. Unobserved states receive no mass except in the explicit missing-support sensitivity.

The joint historical changes were +.00410 v13−v8, +.01462 v15.9−v13, +.04478 v30−v28, +.01588 v31_f010−v30 and −.00766 v31_f035−v31_f010. At odds factor three and density cap ten the corresponding intervals were [−.01075,.01740], [−.06281,.05393], [.00267,.07303], [−.03957,.07198], [−.03277,.01320]. The one strictly positive interval disagrees with the archived [public contrast](../../src/casmi/eval/transfer.py) v30−v28 = −.025. This comparison uses historical scores only to falsify the interpretation after measurement. The host scenario concerns the entire scoring population, masks are simulated, v28/v30 replay is f00 and the legacy prior exposures are uncertain. The discrepancy cannot be attributed uniquely to any one of these channels. No bound here certifies promotion.

### 2026-12-11 · Post-read precision check registered separately

The similar matched NP mask rates despite very different proposal fractions motivate a check of conditional composition. On the same purged timsTOF library transfers, compare acquisition-cell matching against matching both acquisition cell and the observed validation mask, preserving only common support in each read. Also compare both on exactly the latter support. The extra match is a judge-only explanation check. It is inaccessible on unlabelled spectra. Use 4,096 common positive exponential weights per merged chemical family, recomputing target cell shares, source means and target means on every draw. Report central 95% sensitivity intervals for the prediction error on matched support. Expect the generated fraction gap to persist and rank-effect errors to be less precise. These weights retain all observed families with varying mass. They cannot express missing cells or families.

CPUjob 3G/2 CPUs/52s for the aggregate read. Floor ~2 CPU-s and .55 GiB for prior signed sources, projected cells and response means. Expect 3–10 CPU-s, ~.8 GiB RSS with blocks of 256 family weight draws. Separate synthetic fixtures 2G/2 CPUs/24s, .8 CPU-s and .2 GiB floor, expect 2–6 CPU-s and .5 GiB. Zero GPU or pipeline reruns.

### 2026-12-11 · Conditional error with common support

37053 passed nine fixtures. 37055 ran [family sensitivity](../../scripts/discovery/transport_bounds_precision.py) in 1.81 CPU-s with .622 GiB RSS and .35 GB anonymous. [precision.json](../../data/tmp/transport_bounds_20261211/precision.json) has 15,778 bytes, SHA-256 6db9a855d2a44206d66827a04f9fe35c959998a90a23df9022484a96a216b50f. Every primary error reproduced within 1e−12 before reweighting. The sign convention is source prediction minus target result.

| Held target | Support used | Generated fraction error [95%] | Full − Direct error [95%] |
|---|---|---:|---:|
| NP | Acquisition, 149 | +.11349 [.06953,.15343] | −.02084 [−.06637,.02307] |
| NP | Acquisition, 139 common | +.11622 [.06950,.15943] | −.01515 [−.05936,.03044] |
| NP | Acquisition and mask, 139 common | +.11144 [.06508,.15487] | −.01604 [−.05909,.02740] |
| Enveda-180 | Acquisition, 284 | −.13495 [−.17734,−.09247] | +.06402 [.00945,.13246] |
| Enveda-180 | Acquisition, 281 common | −.13539 [−.17807,−.09235] | +.06619 [.01121,.13520] |
| Enveda-180 | Acquisition and mask, 281 common | −.13950 [−.17836,−.09859] | +.05538 [.00989,.10207] |

Even matching the hidden validation class perfectly in every draw leaves a large route-fraction discrepancy in both directions. Acquisition and class composition alone do not explain the empirical proposal differences. The intervals describe family reweighting of observed support and retain all its sparse cells. They do not identify the cause or a public-score interval.

### 2026-12-11 · Reuse on tracked development pairs

Provide a diagnostic command consuming only two validated development receipts through the original cumulative reader. Report all three score fields, the same host and joint population stresses and training exposure bindings. Keep infeasible scenarios explicit. No live scores, new grades or protected owners for implementation. Synthetic integration fixtures only, 2G/2 CPUs/24s, minimum .8 CPU-s and .2 GiB, expected 2–6 CPU-s and .5 GiB. No GPU.

### 2026-12-11 · Operator path verification

37094 passed all ten fixtures in 1.48s, .14 GB peak anonymous. [The new comparison](../../scripts/discovery/transport_bounds_pair.py) calls the shared signed-receipt reader, which validates both releases and records the comparison in the cumulative ledger. Under cpujob run `python -m scripts.discovery.transport_bounds_pair CONTROL TRIAL` using the paths to development receipts. The command returns trial minus control for full, prior-cleared and physical scores with identical denominators, plus the control level for scale. The optional unknown-support envelope lets paired differences vary over [−1,+1] there, even if the two releases happen to tie throughout the observed archive. Null joint ranges mark infeasibility. None of these outputs is a release gate. The receipt path was verified on synthetic fixtures only. No new development outcomes were requested for this integration.
