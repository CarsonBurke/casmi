---
date: 2026-12-12
line: discovery
arm: peak-graph-competition
status: completed
result: "40858,40901,40905. 16.86M attention on E180 651 held retained within RR .90789→.91197 (+.00408 [−.00137,+.00999]). Prospective +.00373, historical +.00046. Later passes overfit."
topics: inverse, neural-ranker, architecture, e180, eval-protocol
code: scripts/discovery/peak_graph_marks.py, src/casmi/inverse/peak_graph_competition.py
scratch: data/tmp/discovery_peak_graph_competition_20261212/
---

## 2026-12-12 · What information is lost by summing peaks before comparing isomers?

Search for peak attention, 40469, in-sample and within-formula found [axial comparisons](2026-11-24_gemini_isoformer-stage1-axial-ab.md), [conditional scorer](2026-12-12_discovery_conditional-innovation.md), [FIT gap](2026-12-12_discovery_reader-fit-gap.md), [prior calibration](2026-12-12_discovery_regate-mechanism.md). I found no competition among these marked path likelihoods coupled to peak attention on the physical [FIT menus](2026-12-12_discovery_fit-routes.md). Follow [validation](../validation.md). [Idea](../ideas/peak-graph-competition.md).

Freeze 40469 scalar on all 70,902 FIT menus with OOF retrieval. Cache log(1 + total ion path intensity) before summing over peaks. Read the existing 96 anchor tuples, 48-site graph, baseline scalar score and up to 128 offers. Comparison after virtual restoration only. No scores or training records from supplemental deployment, no reserve, no menu order features or source tags. Train an additional listwise log-likelihood over the physically distinct options. The residual can estimate ion dependence, correct reliability when multiple peaks inform the same cleavage and use topology at unresolved sites. Frozen 40469 has seen FIT supervision so even a new split from FIT would still have contamination. Lock training duration and comparisons before exposing new results.

Primary 700 exposed Enveda-180 conditional within-formula tie-aware RR through 25 on 651 retained, target .925 vs .907889. Predict .919. Also paid RR, firsts, conditional NLL, all-denominator with misses zero, historical weighted RR .562 vs .545285, prospective raw .767 vs .757743, historical v13_C2_np, prospective NP and N-free O≥4 chemistry strata. Use unchanged 40515/16 products, signed identity and prices before grading, joint family resampling. Risk: low support for rare neighborhoods and quantity of signal already explained by 40469 allow overfit when all peak-to-graph interactions are learned.

Marks issuance. FIT 19–28 GPU-s (.010 CPU-h) vs 40783's 16s staging + 2.52s graph, plus 1.74 GB device emission, host 3.2 GiB RSS vs 2.99 prior, 23 GiB vs 20.16 device floor +1.63 GB stored. 5G host 26 GiB device 46s guard. Held full products only, 12–21 GPU-s (.008 CPU-h), 3.1 GiB RSS vs 2.2 control, 4 GiB device vs 2.55 prior and 40s guard. Real training profile and training costs registered separately before launch.

### 2026-12-12 · Score witness before any optimization

40815 issued [held marks](../../data/tmp/discovery_peak_graph_competition_20261212/held.json) with exact historical and prospective physical parity in deterministic mode. 2.99 GiB device, 3.23 GiB RSS and 13.79 CPU-s. 40814 FIT replay rejected .008827 largest scalar difference vs 40783 at .0001 threshold. Both FIT passes use nondeterministic indexed accumulation and BF16. To separate sparse roundoff from a shifted tape, require maximum <.03 nat and RMS <.00025 nat, report both, preserve the exact 40783 baseline and require no shift of isolated padding. Match 40783 workspace. Reissue only FIT with identical budget. No change to held values or model.

### 2026-12-12 · Invariants

One-file fixtures verify ties, missing owners, masks, exact frozen model anchor, posterior moments, joint permutations of scans and candidates and finite backward. Expect .002 CPU-h, .75 GiB RSS vs imports .001 CPU-h, .5 GiB. No GPU.

### 2026-12-12 · Capacity profile and selection policy

[40820](../../data/tmp/discovery_peak_graph_competition_20261212/fit.json) 34.84 CPU-s, RSS 3.07 GiB, reserved 22.43 GiB. Max .008827 nat, RMS .00000971 nat. 40830 three fixtures passed with .56 GiB anonymous. [38560](2026-12-12_discovery_rel-reader.md) found major transfer loss despite near-zero FIT NLL using a site-conditional scorer. Here each of eight shared attention blocks (width 384) can attend across intact peaks, 128 real rivals and their specific physical log-intensity differences. Center on posterior-weighted alternative support and let each local graph interpret the evidence. Initialize exactly at 40469. Supervised loss only on reached FIT, no gradient for missing. Hold one sixteenth of FIT families for residual NLL (multiplicative high bits). Shared 40469 has trained on these owners so the internal curve measures only additional capacity. Select minimum internal NLL, stop a deterioration exceeding .01 nats after five epochs without improvement, max 40 epochs. Fused CUDA graph AdamW at .00025 with half-pass ramp and cosine, batch 128.

Profile two 32-step windows on actual training path, including complete internal validation and all physical identities. Estimate 14–23 GPU-s and .007 CPU-h with 6 GiB RSS (2.2 GiB read-only sites and 1.74 GB mapped marks at different stages, .6 GiB imports, .43 GB ions). Floor 4.5s single hashing and upload plus 0.45s for 64 × 2.5 TFLOP core matmuls at nominal peak and per-epoch checks, 3.6 GiB RSS for one mapped stage and imports. Device 12–16 GiB vs 4.2 GiB resident and ~3 GiB live activations. 5G host 19GiB device 45s guard, no reserved lease.

### 2026-12-12 · Fit decision

[40853 real cost](../../data/tmp/discovery_peak_graph_competition_20261212/profile.json) 16,863,968 parameters, 61,952 train and 4,008 residual validation from 65,960 retained. 32 GPU graph steps .89837s, 5.02s stage, 9.93s total, 4.17 GiB RSS and 8.85 GiB reserved. Nominal ~90 TFLOP/s across the whole graph before attention, normalization and backward reductions. Forty full passes of 484 steps ~544 GPU-s plus validation (.4s/pass), initialization and logging. Floor from measured path 563 GPU-s plus validation and admission contention, estimated 569–715 GPU-s and .03 CPU-h (up to .2 including spin), ~4.3 GiB RSS, 9.1 GiB device. Host cap 4G (RSS includes read-only maps), device 11 GiB, 915s contention guard. Apply predeclared deterioration rule. No stretching of this network after it ceases to generalize. A distinct larger capacity comparison needs the curve and diagnosis.

### 2026-12-12 · Held issuance and diagnostics

Before issue, freeze three comparisons. Learned residual vs exact 40515/16 scalar is primary. Secondary fixed-weight interventions remove all intensity marks or the learned site vocabulary, one at a time. Both retain the entire scalar and all acquisition information. These test sensitivity including distribution shift. Expect full minus each intervention positive on conditional E180 NLL reduction, but unresolved given the sample. Grade conditional within-formula RR, first and log loss at fixed physical menus. Grade all 700, 1,438 and historical 845 via their original conventions. Family intervals 8,192 draws, simultaneous across the three contrasts separately per axis. Strata descriptive only. Unavailable true formulas excluded only from chemistry strata. Held products only ~13–21 GPU-s, .007 CPU-h vs ~9s 40815 signed assembly and <1s for 54 forward passes, 3.3 GiB RSS vs 2.2 GiB anon prior, 4GiB device vs ~2 activations. Grading .006 CPU-h vs ~.003 signed owners, 3.3 GiB RSS vs 1.4 GiB anon, two CPUs. Use 45s and 48s guards. No production override.

### 2026-12-12 · External review

Red team identified all-masked rows can make attention undefined. At issuance preserve exact control on rows lacking peaks or offers and count them, without changing the denominator. Price input cast to float32 as on FIT, scores added in float64. Training telemetry first and RR use a strict greater count that can overcredit ties. Selection uses NLL only and the grading code uses published tie definitions. 40815 held source f6a36c3d before tolerance update, FIT 5ad8b106 afterwards. Run expanded fixtures at same cost.

### 2026-12-12 · Capacity fits training errors, little evidence of transfer from pooled roots

[40858 training](../../data/tmp/discovery_peak_graph_competition_20261212/train.json) epoch two selected, epoch seven stopped. 165.14s, 169.32 CPU-s, 4.11 GiB RSS and 8.85 GiB reserved. Validation NLL fell .60838 to .60716 then rose .62899, .73044, .75820, 1.02762, 1.11997. Training NLL .62645 to .19770. 40873 four fixtures passed. [40901 issue](../../data/tmp/discovery_peak_graph_competition_20261212/issue.json) 0/845 and 26/1,438 no joint peak-and-candidate support, control preserved. 10.93 CPU-s, 3.12 GiB RSS, .94 device. [40905 signed grade](../../data/tmp/discovery_peak_graph_competition_20261212/grade.json) SHA 9442cb74522c9e09e9a49e6b32cbc419a0aba36d5330c900dd3742639c9a988b, 24.75 CPU-s 2.91 GiB RSS.

| Population | 40469 RR | 40858 RR | Δ 95% simultaneous |
|---|---:|---:|---|
| Enveda-180 retained conditional within 651 | .907889 | .911965 | +.00408 [−.00271,+.01086] |
| All Enveda-180 700 | .844337 | .848128 | descriptive |
| Prospective 1,438 | .757743 | .761470 | +.00373 [−.00187,+.00932] |
| Historical .85/.15, 845 | .545285 | .545742 | +.00046 [−.00649,+.00741] |
| Historical v13_C2_np 381 | .577503 | .575971 | descriptive |
| Prospective NP examples 38 | .753520 | .744511 | descriptive |
| Historical N-free O≥4 251 | .408547 | .407618 | descriptive |
| Prospective N-free O≥4 90 | .518757 | .527150 | descriptive |

Enveda-180 retained pointwise [−.00137,+.00999]. Firsts 553→559, paid 649→649, conditional structure NLL .456807→.456111. The .925 target is above this comparison's interval. Removing marked intensities at fixed weights reduces historical/prospective RR .00807 [.00166,.01447] and .00679 [.00163,.01194] simultaneous. Removing the learned site dictionary leaves .55026/.75879. These erasures retain the physical 40469 prior, and site count remains. They are sensitivity checks with changed input distributions. No release justified. Most of the remaining benefit from more training applies only to familiar chemistry, consistent with graph recognition or overfitting acquisition-specific assignments. A graph-only explanation cannot be distinguished by this study.

The preceding [training replay](2026-12-12_discovery_reader-fit-gap.md) established room to learn on FIT, conditional on a small physical reader. It did not establish that unconstrained peak and root attention can generalize. [Directed site response](2026-12-12_discovery_directed-peak-competition.md) separates peak-local evidence from graph-level preference.
