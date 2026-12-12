---
date: 2026-12-12
line: discovery
arm: mass-grade
status: completed
result: "38468, TRAIN 18,038 supplied formula. Structure .576972, mass .568604 (−.00837 [−.01438,−.00235]), anchor .560656, joint .558600. Interaction +.00631 [−.00022,+.01285] simultaneous over six. After correcting <.65 rivals, all gaps are ≤.00165 with intervals spanning zero."
topics: inverse, eval-protocol, training-recipe, metric-key, dev-panels
code: scripts/discovery/mass_grade.py, tests/test_discovery_mass_grade.py
scratch: data/tmp/discovery_mass_grade_20261212/grade/
---

## 2026-12-12 · Train a factorial precision and supervision comparison

Records search found [38428](2026-12-12_discovery_challenge-live.md) with a .09106 mixed RR@25 loss on 845 historical queries after changing fragment precision in a frozen checkpoint. The original input here uses [piecewise bins](../../scripts/discovery/refit_spectra_features.py) with .02 Da spacing below 500 and .1 up to 1,200. Concentrating 32,768 bins at frequently observed fragment masses could separate signals that collide today. It can also merge rare masses, and leaves loss, context and peak pairing unchanged. I expect a smaller effect than that historical perturbation. [38364](2026-12-12_discovery_adaptive-grade.md) measured .576972 on this supplied-formula catalogue. [38420](2026-12-12_discovery_join-grade.md) showed that a local intervention can help close rivals while distant ones erase the gain.

**Predictions before scoring.** Relative to Structure, predict mass .586 (+.009), anchor .579 (+.002) and joint .591 (+.014), each ±.009 RR. Predict positive but unresolved interaction +.003 as restored Morgan-2 supervision makes use of the extra precision. Expect a gain ≥.004 on formulas absent during fitting under mass and a smaller effect than on familiar formulas. Predict joint will retain at least half of its gain after correcting every ≥.65 rival since precision should also distinguish more distant competitors. A loss concentrated in unfamiliar formulas would point to a generalization concern about allocating coordinates from fitting frequencies.

The [issuer](2026-12-12_discovery_mass-issue.md) supplies three separately trained models and 38360 supplies the Structure control. In order, change only the fragment grid, add only 64 × (1 − 2,048 / 9,216) to the mean Morgan-2 BCE coefficient, or change both. Each keeps the 64 × whole-target BCE term and has the original 1,024 learned coordinates, 65,536 observation coordinates, owner stream, competitors and catalogue. Reproduce 38364 Structure order, full and displaced counts, subgroup means, tie counts and reciprocal decisions. Hold all 18,038 TRAIN development queries with supplied formula and 446 misses scoring zero. Preserve independent dense-list verification of all 169 acquisition-matched pairs. No reserve, test or leaderboard inference.

**Primary family.** On per-owner RR@25 use the six contrasts mass, anchor and joint against Structure, joint against anchor and mass, and joint − mass − anchor + Structure. Apply the same 4,096 paired family bootstrap draws to all six, reporting two-sided 95% maximum absolute standardized intervals across them. The interaction measures deviation from additivity in achieved RR. Compute it only after judging all four lists separately. Apply the same six-contrast calculation separately to first credit, paid credit and RR after oracle correction on each side of .65 and .80. Other diagnostics use the three Structure contrasts per cell and metric. Keep 38364 support and width groups, 438 close and 169 matched component clusters, and transition accounting. Intervals quantify sampling uncertainty on this exposed panel. They exclude training variation and previous model selection.

**Compute.** Prior 38420 measured 6.70 process CPU-s and 1.23 GiB process RSS. An additional paired family draw matrix uses only per-owner credit, with no extra score sweep. CPU fixtures via cpujob, 2 CPUs, 3 GiB and 32s cap, 2–7 CPU-s (.002 CPU-h) and 1 GiB RSS vs 1.5 CPU-s and .45 GiB anonymous for imports. Full grade via cpujob 2 CPUs, 5 GiB and 47s cap, 6–15 CPU-s (.0042 CPU-h), 1.5 GiB RSS and .8 GiB anonymous vs 4.7 CPU-s and .50 GiB anonymous for receipt authentication, rank scans, compact controls and cluster resampling. No GPU. Retain compact orders, counts and the grade only.

## 2026-12-12 · 38435 independent arithmetic check

Six tests passed in 1.70 pytest seconds, 4s wall and .44 GiB sampled anonymous. Ruff passed. On synthetic unequal family sizes a second implementation explicitly repeated each owner according to its family's draw count. The six effect means, individual intervals and simultaneous bounds agreed for both opposing endpoints. Further fixtures reject mixed projection roles, a changed Morgan coefficient or a reordered treatment, check zero interaction for additive credit, preserve zero for missing answers after near and far corrections, and verify that the archived helpers' positional names cannot enter the published treatment labels.

[The judge](../../scripts/discovery/mass_grade.py) digest is `1087fefdbc5b4c9c10b4354849a2374919e8f31f2431f74c405ef836070a634a`. It reuses the signed [38364](../../data/tmp/discovery_adaptive_grade_20261212/grade/grade.json) Structure control, [38420 helper](../../scripts/discovery/join_grade.py) and the [per-alternative matched verifier](../../scripts/discovery/verify_pair_decisions.py). It cross-checks the first three global effect means and each paired draw interval against the existing calculation before reporting the six-effect bands.

```sh
scripts/host/cpujob --name mass-grade --mem 5G --threads 2 --time-limit 47s -- \
 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 \
 .venv/bin/python -u -m scripts.discovery.mass_grade --issue "$ISSUE_SHA" --fit "$FIT_SHA"
```

## 2026-12-12 · 38468 paired comparison

[38446 fit](2026-12-12_discovery_mass-fit.md) `3399248635034230cf3a4688f1b52051a8733cec0cf87874c637ecf24ad5bfaf`, [38460 issue](2026-12-12_discovery_mass-issue.md) `707dbef711f6dc76d2a09d47138849c1c9c1efb4a16f74aeac33d7858330893e`, [38468 grade](../../data/tmp/discovery_mass_grade_20261212/grade/grade.json) `9ca01b990b7b5efaf45397820129c2065dd7f7c831a7779ddf22721194264d1e`. Every Structure order, tie count and mean matched 38364. The 169-pair independent dense-list verification passed. Process 6.209 CPU-s, 1.273 GiB peak RSS, .535 GiB sampled anonymous and .759 GiB peak dedicated scope including charged file cache. Retained 7,215,200 order bytes, 1,154,432 count bytes and 202,262 receipt bytes.

| Checkpoint | RR@25 | First | Paid | Improved / harmed vs Structure |
|---|---:|---:|---:|---:|
| Structure | .576972 | .456204 | .868001 | |
| Mass | .568604 | .445809 | .862235 | 4104 / 4489 |
| Anchor | .560656 | .438907 | .859990 | 3361 / 4104 |
| Joint | .558600 | .439794 | .853642 | 4041 / 4817 |

| Paired effect | RR change and simultaneous 95% | First change | Paid change |
|---|---:|---:|---:|
| Mass − Structure | −.00837 [−.01438,−.00235] | −.01039 | −.00577 |
| Anchor − Structure | −.01632 [−.02118,−.01145] | −.01730 | −.00801 |
| Joint − Structure | −.01837 [−.02468,−.01206] | −.01641 | −.01436 |
| Joint − Anchor | −.00206 [−.00857,+.00446] | +.00089 | −.00635 |
| Joint − Mass | −.01000 [−.01458,−.00543] | −.00602 | −.00859 |
| Interaction | +.00631 [−.00022,+.01285] | +.01128 | −.00058 |

All three forecasts overshot. The joint shortfall was smaller than the sum of the two individual shortfalls. The uncorrected interaction interval [.00137,.01125] excludes zero but the registered six-effect interval includes it. First-credit interaction +.01128 [.00148,.02108] and paid-credit interaction −.00058 [−.00649,+.00533] locate that departure from additivity mostly at rank one. The additional Morgan-2 weight reduced list RR on either grid.

### Conditional behavior

| Receiver subset | Owners | Mass change | Anchor change | Joint change |
|---|---:|---:|---:|---:|
| Formula absent from fitting | 2931 | −.00041 | −.01559 | −.00803 |
| One fitting owner | 1500 | −.01139 | −.01790 | −.02532 |
| Multiple fitting owners | 13607 | −.00975 | −.01630 | −.01983 |
| Width <128 | 848 | +.00779 | −.01344 | −.01108 |
| Width 128–2047 | 6583 | −.00520 | −.01810 | −.01475 |
| Width 2048–9999 | 7726 | −.00935 | −.01503 | −.02026 |
| Width ≥10,000 | 2881 | −.01775 | −.01653 | −.02375 |
| Any ≥.65 rival | 6343 | −.00183 | −.01507 | −.01260 |
| Any ≥.80 rival | 1032 | +.00746 | −.00056 | +.00305 |

Mass was roughly neutral on previously unseen formulas [−.01416,+.01334] and below Structure on multiple-owner fitting formulas [−.01612,−.00338]. This contradicts the predicted concentration of benefit on more familiar formulas. Width estimates progress from +.00779 [−.01600,+.03159] to −.01775 [−.03113,−.00438]. These observational slices cannot identify the effect of width holding query difficulty fixed. Of the full −.00837 Mass change, −.00642 came from transitions between sole first and positive non-first credit (1,630 improved and 1,805 worsened), −.00042 from changes within positive non-first and −.00152 from crossing the paid boundary. All 446 absent targets remained zero.

### Rival interventions on the full denominator

| Oracle correction | Structure | Mass | Anchor | Joint |
|---|---:|---:|---:|---:|
| ≥.65 rivals | .604734 | .596675 | .587918 | .585506 |
| <.65 rivals | .894462 | .893995 | .892818 | .893963 |
| ≥.80 rivals | .580468 | .571861 | .563781 | .561563 |
| <.80 rivals | .962433 | .963146 | .963118 | .963512 |

Correct only competitors in the specified range above or tied with the target, holding every other score fixed. The three gaps after correcting ≥.65 rivals are −.00806 [−.01408,−.00203], −.01682 [−.02165,−.01199] and −.01923 [−.02557,−.01289]. After correcting <.65 rivals they shrink to −.00047 [−.00333,+.00240], −.00164 [−.00418,+.00089] and −.00050 [−.00338,+.00238]. RR loss involving only <.65 competitors grows by .00700, .01293 and .01570 across the three interventions. This locates the deficit against the broader catalogue.

On matched measured pairs the four models assigned 133/138/137/138 of 169 correctly, beat the peer in both directions 57/55/53/55 times and won both catalogue lists 27/27/22/21 times. In every remaining double peer win another candidate strictly exceeded at least one target. On 438 close pairs, both strict counts were 131/138/141/138 and full double firsts 50/50/50/47. Component intervals for paired differences in all these rates include zero.

Keep Structure for this catalogue. The [new grid](2026-12-12_discovery_mass-grid.md) spends 96% of fitting power on <.010 Da cells and [the unchanged 128-entry cap](2026-12-12_discovery_mass-spectra.md) binds on 84.50% of receiver owners, up from 78.95%. This comparison changes discretization, repeatability and which peaks survive together. It cannot identify how much signal a continuous peak encoder could recover. The separate [38459 historical menus](2026-12-12_discovery_mass-live.md) yielded small unresolved RR differences. Neither panel establishes leaderboard gains.

## 2026-12-12 · Independent checks on the grid mechanism

[38470](2026-12-12_discovery_mass-displacement.md) found 38.40% of previously retained peak occurrences lost their slot, representing 1.264% of retained power per owner. [38472](2026-12-12_discovery_mass-allocation.md) measured a rise from 3.24% to 12.50% in fine-channel power supported by ≤16 effective fitting owners. Splitting the score effects by displacement and by [rare-power change](2026-12-12_discovery_mass-allocation-grade.md) did not isolate a corresponding concentration of harm. These observations leave the mechanism open.
