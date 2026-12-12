---
date: 2026-12-12
line: discovery
arm: ion-hazard
status: completed
result: "39092–93 smooth chemistry supplied .713756 (+.010016 [.007114,.012918]), .755034 joint. 39138–39 products raw all 1,438 .696445 (+.02000 [.00748,.03252]), historical .462836 (+.01354 [−.00463,.03171])."
topics: architecture, inverse, training-recipe, dev-panels
code: scripts/discovery/ion_hazard_fit.py
scratch: data/tmp/discovery_ion_hazard_20261212/
---

## 2026-12-12 · Condition on the number of opportunities to detect an ion

Records search for opportunity, context-reader and ion-occurrence found [38954](2026-12-12_discovery_cleavage-audit.md) seven rivals with extra cuts responsible for .04992 gross np250 RR loss, [38973](2026-12-12_discovery_context-reader.md) evidence of overfitting learned root identities, [38852](2026-12-12_discovery_cleavage-reader.md) working paired rates and [the opportunity test](2026-12-12_discovery_cleavage-opportunity.md) planned for fixed scores. [Integrated rates](../ideas/integrated-fragment-hazard.md) allow a query with more measurements to penalize the probability of channels not firing more strongly.

Train separate likelihoods from initialization on all 70,902 FIT menus at the same transfer offsets. Unit background, rate per directed primary fragment, mark response conditional on the cut, and feedback from the measured posterior at its two sides. Conditional arm replaces the fixed scan-integrated exposure by a log partition times observed count. Reliability arm learns assignment-independent weights from each measured peak and treats the weighted conditional likelihood as a discriminative score. Environment arm adds a shared, continuous two-hop message at every endpoint. Test the two-hop inputs again at the original exposure. Learned mark factors are calibrated by the discrimination objective and bounded, so interpreting them as normalized emission densities is a hypothesis, not a guarantee. No per-owner classes, catalogue indicators or supervised coefficients are inputs. Same 4 epochs, owners and frozen offsets as [38826](2026-12-12_discovery_cleavage-reader.md). Compare each to 38849 paired, including public offsets on the same entries. Erase the environment for a controlled inference read.

Forecast on supplied 18,038 RR .705 conditional, .709 reliability, .726 environment, .721 original exposure with smooth context. Forecast mixed history .250 for environment, .528 joint, and +.023 np250 joint over paired. Predict lower false-positive increment among the high-cut losses at the risk of underrewarding true multi-cleavage structures. Primary contrast environment minus paired on all supplied 18,038, with fixed-split bootstrap and separate historical family. No promotion on these exposed menus.

CPU fixtures and planning ~.006 CPU-h, 1 GiB resident peak vs .002 CPU-h and .45 GiB code/import floor. Profile every physical optimizer with real batches, 19–27 GPU-s, 1.8 GiB anonymous / 5.5 mapped / 9 device vs ~10s and 1 GiB host / 5.3 device from signed input projection. Full fit expected 45–63s, lower bound 16s for 4 × 4 plain paired passes plus measured ~13s for verified loading. Expect 2.5 GiB anonymous and 9 device. Issuance all held roles 14–20s, 3 GiB host / 5 device vs ~6s reads, 1.4 host / 2.5 device. CPU grade .008 CPU-h, ≤4 GiB anonymous vs .002 and 1 import + metric floor, 4096 or more family replications.

### 2026-12-12 · Profile

39042 six physical fixtures passed, .36 GiB anonymous. [39070](2026-12-12_discovery_cleavage-environment.md) covers the entire historical bond population with exact BF16 parity. The quotient atom axis suppresses direction on merged endpoints, including 9.13% of historical bridge instances, retained as a limitation. 39075 binds inputs. 39076 loaded in 10.67s, 4.34 GiB mapped RSS, 1.47 anonymous, 7.05 device reserved. 48 warm updates take .0884, .0939, .0974, .0914s over the four arms, including all the atoms and events. The previous codebook route needs .213s at this size. Full cost forecast 17.1s for the optimization plus 20s for the signed publication path with 61s bound under competition, 4 GiB host and 9 device.

### 2026-12-12 · Physical and acquisition decisions

39078 published ce88b2c3 after 28.41s in the training worker, 33.84 CPU-s, 2.02 GiB anonymous. 39086 sealed receiver 5b1868a1 and historical 83f3c8ef with 2.46 GiB CUDA reserved, 1.41 anonymous and 2.68 mapped RSS. [39092–93](2026-12-12_discovery_event-grade.md) supplied RR .704038 count and .705541 reliability, .713756 continuous context, .711617 original exposure vs .703740 paired. Joint .755034 vs .745698 (+.009336 [.006511,.012161]). Erasing endpoint environment cost .02614. NLL 1.314→1.259. Matched coverage rival AUC +.00485 [.00128,.00842]. Historical .245987 vs .237614 (+.00837 [−.00535,.02209]), joint .521623 vs .510833 (+.01079 [−.00831,.02989]). Historical np250 joint +.04423 n=99, C1 +.04311, C2 +.00928, C3 +.00418. More cuts than median rival −.02584 vs +.02534 fewer. Additional context helps, exposure alone explains little. Novel oxygen chemistry and topology remain unresolved.

[39117, 39138–39](2026-12-12_discovery_observed-event.md) independently issued prices (a10406d0) and measured the actual raw composition and candidate decisions. All 1,438 .676445→.696445, historical 845 .449293→.462836. Raw count .68303, reliability .68431, original .68731, erased .66783. Same formula NLL 1.2049→1.0838. All four upstream sources improved. Use environment for the next comparison. This does not measure newly generated structures, unseen panels or public score.
