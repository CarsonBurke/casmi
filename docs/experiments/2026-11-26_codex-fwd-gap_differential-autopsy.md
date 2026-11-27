---
date: 2026-11-26
line: codex-fwd-gap
arm: differential-autopsy
status: completed
result: W1 v2 leads by 5.98 pp [3.43, 8.72] on 1,548 clean pairs and by 5.88 pp with the same acquisition-only gate. Renormalized shared peaks retain 3.16 pp. H1 rank improves despite one fewer fixed-rival win. No specific v4 architecture isolated.
topics: forward-model, architecture, spectrum-density, eval-protocol, shortcut-leakage
code: scripts/fwd_gap/analyze.py
scratch: data/tmp/codex_fwd_gap_20261126
---

## 2026-11-26 · Differential native forward-model autopsy

Use the signed, exact-drawing Forward-v3.1 native tape and historical Fwd-v2 native tape (both monoisotopic). Preserve 1,548 jointly audited W1 clean pairs, 475 NP500 diagnostic pairs and 58 selected H1 heavy or Na/Cl pairs. Include separately the other 541 signed W1 pairs, whose legacy exposure was not cleared, by exact endpoint join to the whole v3.1 score tape. Never substitute a legacy predicted readout or a catalogue score for forward likelihood. The primary W1 gap is v2 .70220 versus v3.1 .64244. The H1 .16695 vs .20295 comparison is whole K128 rank; its 58 enriched fixed pairs are a different estimand. Legacy NP500 direct truth exposure is already documented as 475/475. W1 historical exact truth/rival and acquisition clearance has a different scope from the signed v3.1 truth key/family/copy embargo. Preserve the unknown historical H1 acquisition scope instead of recoding it as clean.

Stratify exact paired outcomes by source pool and exposure role, predeclared mass bands <350 / 350–549 / 550+ Da, graph fallback, product TIC requiring at least two cuts under 5 ppm/.001, three-cut dependence, and nested fragment membership under one-cut intermediates. Nested graph support indicates a possible pathway without measuring its kinetics. Use signed packed inputs for adduct, domain, single or multiple scans, missing CE, multiple recorded entries in one scan, and CE changes across scans. Report interaction of pool with mass, CE and nested geometric support separately. Measure dynamic range and retained floor/base from linear observed intensities and analyze shared, exclusive and unsupported product contributions. Use existing exact per-peak inference only. Treat matching support as diagnostic and distinguish broad native and tight masks, duplicate slots and scope differences across panels. Family-paired 95% intervals report v2 minus v3.1 wins with half credit for ties; strata may overlap and remain exploratory.

The primary mechanism checks are cross-gate replays and exact contribution differences on W1 with all four endpoint densities and original noise gates. Swap the fixed learned gate tensors while retaining each emitter's signal and native background. This is a pointwise algebraic counterfactual under common signed geometry, not a trained model. Recompute original LL as a parity control. If the archive permits, also collapse v2 gates to one shared value for both candidates. Candidate-conditioned v3.1 already failed the independent shortcut veto, so any gain from borrowing the legacy candidate-specific gate alone is a diagnostic, not an eligible treatment. Shared support at recorded peaks is not equivalent to equal predicted mass.

Prediction. Rank-3's proposed cascade depends on a nonlocal interaction, so expect enrichment of the W1 gap in dense nested/deep observed-support cases if that mechanism is relevant. A gap persisting in audited W1 indicates a real difference under these fit recipes. Attribution to architecture requires a distinguishing physical contrast. Both native forward models share the graph and pair trunk sizes, and the v3.1 CE head is already a free FiLM conditioner. An isolated observation-law effect would favor a strictly acquisition-only revised likelihood, while a depth or CE association alone gives a hypothesis requiring a targeted control. Do not invoke fragment-count expansion as evidence for a cascade after the unweighted three-cut/RDA falsifier.

Run no GPU in this autopsy. The analytic minimum is one exact join of existing score coordinates and one streamed pass over the 1,548 common-peak W1 tapes and signed occurrence counts. Forecast 20–110 CPU-s, floor 15, with 1–3 GiB anonymous using two to four CPU slots and a 5.5 GiB cap including bounded temporary tables. Refine after synthetic indexing fixtures and descriptor-specific forecasts. Retain input digests, pair table, signed exact gates and a Markdown record. Any subsequent new checkpoint requires a separately registered zero-exposure intervention, fixed W1/NP500/H1 and permutation targets, and matched scoring.

[Native continuation](2026-11-26_forward-v3_continuation-ablation.md) · [Legacy equal-support study](2026-11-26_frag-physics_equal-support.md) · [Rank 3 directions](../../data/tmp/neon/DIRECTIONS.md) · [Multi-step falsifier](2026-11-26_codex-multistep-tic_frontier-residue.md)

### Sealed inputs and CPU admission

The checkpoint state diff has 135 shared tensor keys with identical shapes. The five legacy-only tensors are the 3,072-element library embedding and 131,585-element molecule gate. The 20 v3.1-only tensors comprise the 561,281-element peak gate. Neither checkpoint contains fragment-set attention or a rearrangement head. Both model configurations use free learned CE FiLM. The exact selected Fwd-v2 EMA at step 5,180 saw 16,077,195 scan draws (1,694,226 distinct scans) and 263,236 distinct graphs; v3.1 had 19,220,376 draws (1,601,698 scans) and 240,400 owners. The positive inventories, noise laws, optimizer and checkpoint selection all differ. The legacy library embedding was active in the signed pair re-emission. Grouped source effects can reflect conditioning or corpus composition.

The signed per-peak read reconstructs original native likelihood before swapping gates. Include constant candidate-independent noise probabilities .25 and .80 in both models, borrowed from the archived fixed-gate study and fixed before inspecting this read. The archived v3.1 replay has no per-edge allocations, so an exact cross-kernel intervention is unavailable. Negative controls include both-model equal-occupancy strata and the four-endpoint shared support on the same observed peaks. The retained floor and p90-versus-floor intensity view are observed-peak proxies, not measured instrument noise. Continuous proxy cutoffs use the lower and upper quartiles from the complete W1 clean roster.

The integrated job uses three CPU slots, 5.5 GiB cap and a 240 s time limit. New work forecasts 50–150 CPU-s (minimum about 22) and 1.2–3.1 GiB anonymous. Dense filters and normalized shared-peak sums touch only signed physical endpoints. Geometry uses compact cached fragment topology with discarded-boundary nested transitions excluded from the strict proxy. No new fit or GPU use.

## 2026-11-26 · Sealed differential read

| Fixed-pair scope | Pairs | Fwd-v2 | Forward-v3.1 | v2 lead, family 95% CI |
|---|---:|---:|---:|---:|
| W1 cleared under both available audits | 1,548 | 70.22% | 64.24% | 5.98 pp [3.43, 8.72] |
| W1 outside historical clearance | 541 | 65.62% | 63.31% | 2.31 pp [−2.31, 6.66] |
| NP500 historical truth fit | 475 | 80.63% | 65.79% | 14.84 pp [10.81, 19.32] |
| H1 enriched fixed rivals | 58 | 55.17% | 53.45% | 1.72 pp [−15.01, 17.86] |

W1 Pub supplies 49.5 of the 92.5 excess legacy wins (851 pairs, 65.45% → 59.64%). Natural products have the largest rate loss (143, 66.43% → 50.35%, legacy lead 95% CI [6.76, 25.87] pp). Enveda has 554 pairs and a smaller loss (78.52% → 74.91%). The 139 W1 pairs with a legacy-trained truth have a +8.99 pp legacy lead. The 390 with a legacy-trained rival contribute one net legacy win. These selected cohorts do not estimate a marginal exposure effect. Direct exposure is absent from the primary W1 comparison under the available audits, and equivalence of historical scaffold and conditioning coverage remains untested. Every NP500 pair has a legacy-trained truth. The clean v3.1 NP500 K128 scorer is .57800 standalone, .63407 → .64205 with archived E2E v7 RAG, with .09436 swapped MRR and median rho .20706. The archived W1 disjoint_1713 staged full_2q fusion is .58520 → .58100 at MRR@25 on its scoring slate.

| W1 stratification | Cells in displayed order | v2 lead in pp | n |
|---|---|---|---|
| Neutral mass | <350 / 350–549 / ≥550 Da | 3.85 / 8.32 / 8.78 | 831 / 529 / 188 |
| Recorded CE | Missing / single energy / between scans only / within-scan mixture | 8.30 / 1.67 / 4.01 / 6.17 | 494 / 150 / 312 / 592 |
| Scans | Single / multiple | 7.80 / 5.36 | 391 / 1,157 |
| Adduct subset | Any Na / any Cl / any minor adduct | 8.21 / −5.88 / 7.34 | 201 / 17 / 402 |
| Truth TIC requiring ≥2 cuts | None / <5% / ≥5% | 12.05 / 6.00 / 5.56 | 83 / 150 / 1,314 |
| Truth TIC requiring 3 cuts | None / <5% / ≥5% | 8.11 / 4.80 / 6.32 | 259 / 687 / 601 |
| Strict nested deep truth TIC | None / <5% / ≥5% | 6.17 / 5.62 / 6.07 | 227 / 463 / 857 |
| Observed dynamic range | Lower quartile / middle half / upper quartile | 3.22 / 7.83 / 4.92 | 388 / 773 / 386 |
| Retained intensity floor | Lower quartile / middle half / upper quartile | 4.64 / 8.47 / 2.20 | 388 / 773 / 386 |
| Four-endpoint shared product TIC | Lower quartile / middle half / upper quartile | 5.80 / 5.05 / 8.01 | 388 / 773 / 387 |

The W1 missing-CE cell is entirely Pub. NP loses 12.09–26.92 pp across all three recorded-CE states, including within-scan mixtures. Its nested-depth cells show 4.55, 21.95 and 16.25 pp gaps at none, <5% and ≥5%, respectively, while Pub shows 7.89, 6.70 and 4.43 pp. The lack of a consistent depth gradient limits the case for a cascade as a repair. Both native checkpoints lack fragment attention and already use learned CE FiLM. The absolute CE law or dose response is unidentifiable here, because source and missingness are entangled and the same spectrum can contain multiple recorded CE entries.

### Frozen emission and observation laws

| W1 contrast | Fwd-v2 | v3.1 | n | v2 lead, family 95% CI |
|---|---:|---:|---:|---:|
| Same v3.1 observation-only gate | 70.06% | 64.18% | 1,548 | 5.88 pp [3.42, 8.51] |
| Both fixed .25 mixture | 70.38% | 63.99% | 1,548 | 6.40 pp [3.86, 9.06] |
| Both fixed .80 mixture | 71.16% | 65.67% | 1,548 | 5.49 pp [3.20, 7.97] |
| Native likelihood on the same four-endpoint shared product peaks | 71.29% | 66.73% | 1,548 | 4.55 pp [1.95, 7.35] |
| Gate-free yield renormalized over those matched peaks | 63.14% | 59.98% | 1,518 | 3.16 pp [0.34, 6.05] |

Symmetrizing the v2 gate gives 70.45%. Putting the legacy gate on v3.1 lowers its replay score from 64.18% to 63.76%. On 262 strict legacy-only W1 wins, the shared-peak mean margin is +.088 for v2 and −.049 for v3.1. The legacy both-unmatched channel contributes +.017 to a +.100 native margin. Observed common peaks account for most of the discrimination on those cases. Conditional shared-peak separation is particularly weak for v3.1 on W1 NP (64.34% → 53.15%, n=143, lead CI [1.97, 20.98] pp). The corresponding source effects are smaller for Enveda and Pub and their intervals include zero. The conditional scores include emitter signal and match kernels, and distinguish relative observed density from total assigned probability. They do not isolate CE calibration, emitters, corpus, or training recipe from each other.

The v3.1 CPU replay has 13 sign changes and one net win fewer than the archived packed rank on W1. Peak reconstructions against their own acquisition outputs are within .000006 nats for v2 and .000002 for v3.1. Gate comparisons use matched CPU replay denominators. The v2 per-peak tape covers all 2,622 pairs. Exactly matched dual-model per-peak coverage is 1,548/1,548 W1 clean, 4/541 W1 outside clearance, 4/58 H1 and 0/475 NP500. We abstain from extending the W1 gate attribution to H1 or NP500.

### H1 rank transfer

All 58 fixed-pair bags lack recorded CE. At whole K128 MRR@25, v3.1 improves .16695 → .20295, net +5.54349 RR across 154 bags, with 47 improved and 33 regressed. The 58 fixed-rival bags supply +4.29492 RR (77.5%) and three additional top-1 rankings while the exact selected-rival win count is 32 → 31. On heavy bags, MRR .03581 → .09971 and two new top-1 ranks coexist with a fixed-rival count of 23 → 20 over 40 probes. Na improves .07693 → .12205 and 10 → 12/17 probes. Cl improves .02500 → .06000 and falls 4 → 3/9 probes. The heavy, Na and Cl RR gains all occur within the probed bags and can overlap. H1 improvement is a change in rank against the rest of the slate. The fixed-rival probe supplies no general hard-isomer improvement claim, and four matched emission tapes cannot establish the improvement mechanism on H1.

### Conditional fit decision

W1 separates the checkpoints at shared product densities even with a common noise law. The next discriminant is common tight support with identical mass-error kernels, which needs v3.1 pre-kernel edge allocations absent from the current tape. That would separate relative assigned intensity from mass-error convolution. A matched follow-up fit would cross scan versus owner weighting on one copy-closed positive inventory, holding acquisition inputs, schedule and gate fixed before trying another objective. The existing small-quartet intervention moved broad conditional W1 59.98% → 59.22% and native 64.24% → 63.34%. The present evidence identifies a shared-density deficit. It leaves its trainable cause unresolved, and neither the cascade, CE family, nor a readout-only gate has a supported intervention here. Step 2 stays untriggered. Any candidate would require the registered W1 68–70% range, NP500 .62, H1 .203 with heavy .10 and Na .12, perm ≤.100 and rho ≤.25 comparison.

CPU job 27339 caught an informational path field embedded in one digest representation. Compare the sealed byte size and SHA against the common roster. Job 27342 succeeded in 22.4 process CPU-s with 1.27 GB peak anonymous and used zero GPU. [Signed report](../../data/tmp/codex_fwd_gap_20261126/autopsy/report.json) · [Pair rows](../../data/tmp/codex_fwd_gap_20261126/autopsy/pairs.parquet) · [Prior conditional treatment](2026-11-26_codex-shared-yield_quartet-fit.md)
