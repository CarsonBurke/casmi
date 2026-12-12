---
date: 2026-12-12
line: discovery
arm: adaptive-fit
status: completed
result: "38350 five single networks, 1,680 updates each. Structure .576972 on 18,038 TRAIN supplied-formula queries, +.015294 [.009834,.020755] simultaneous vs tower. Recurrence −.012970, replay −.00093."
topics: training-recipe, inverse, architecture, dev-panels, eval-protocol
code: scripts/discovery/adaptive_fit.py
scratch: data/tmp/discovery_adaptive_fit_20261212/
---

## 2026-12-12 · Preserve weak measurements, revisit actual mistakes and enlarge both representations

[38328](2026-12-12_discovery_challenge-grade.md) found a .02033 improvement to .561678 for the 1,024-wide spectrum bottleneck. [Weight reading](2026-12-12_discovery_tower.md) found 24.7% of explicit linear energy beyond dimension 256 while learned linear participation fell from 57.87 to 50.93. The combined objective was worse than widening alone. [38318](2026-12-12_discovery_risk.md) showed the pressure on a rare rival can be tiny under the sampled denominator. Its attempted correction raised gradient variance by over 110 times on the large paid stratum. [38314](2026-12-12_discovery_acquisition-loss.md) found 4,200 multiscan owners losing a recurring coordinate not in any measured peer. Training with complementary views failed to resolve this. Preserve more evidence at input time and increase the actual frequency of hard rivals from the trajectory of each fit.

Predeclare five independent fits. Use every training owner, same 24 epochs and 1,680 optimizer updates, same 32-way rotating negative stream as [38224](2026-12-11_discovery_rotation-fit.md). No other checkpoint or teacher contributes to any gradient, candidate distribution or prediction. Compare all five with the 38315 tower over the signed 18,038 repeated development receivers and every actual catalogue competitor with formula supplied. All 446 misses stay in the denominator. These experiments are adaptive on this population and say nothing directly about public score.

| Arm | Single-network change | RR@25 prediction | Matched independent double wins of 169 |
|---|---|---:|---:|
| recurrence | Preserve recurring fine ions and condition information in the spectrum | .567 | 51 |
| replay | Revisit observed high scoring hard rivals under the current model, preserve tail pressure | .569 | 48 |
| wide | Double spectral width again to 2,048 | .569 | 46 |
| structure | Fourfold increase in learned structure score dimensions to 1,024 | .566 | 51 |
| adaptive | Jointly train with all four changes | .582 | 55 |

I expect greater gains on broad lists than the hardest structural distinctions. Replaying the former leader could reduce tail bias but also overfit hard negatives. Interactions are not assumed additive. The measured control already sits at the present tradeoff between the local geometry and memorizing specific donors. Keep every result. See [recurrence](2026-12-12_discovery_recurrence-spectra.md), [replay](2026-12-12_discovery_rival-replay.md), [capacity](2026-12-12_discovery_capacity.md) for precise intervention definitions.

### Resource declarations before preflight

38315 spent 18.624s on the 87.84M parameter tower. New models contain roughly 88M–211M parameters. Expect warm replay between .77 and 2.15s/epoch, ~130–190 GPU-s for 5 full models with fits isolated. Analytic lower bound 93.1s at the measured prior width, plus the changed model and replay computation and authenticated I/O. Predict worker RSS 4.2 GiB if weights serialize together, ~3.8 GiB controller, 4.9 GiB anonymous, including 2.54 GiB unique weights and import minimum 1.2 GiB.

Fit-only physical projection passes through existing provenance checks. No alternate model is loaded. Fixtures and source plans via cpujob 2 CPUs 4 GiB 36s, forecast 2–10 CPU-s .0028 CPU-h and 1.4 GiB RSS vs 1.6s and .45 GiB. Profile the real capture and all buckets over two physical passes only for cost. No weights exported. Forecast 19–35 GPU-s and .010 CPU-h, 2.8 GiB peak RSS and 2.1 GiB anonymous, 19–24 GiB device vs 16.4s, 2.68 GiB RSS and 15 GiB allocated for the 38313 smaller models. Use mlq and gpuscope, 2 CPUs, 5 GiB host, 28 GiB device, 54s. Final admission after real measurements.

### 2026-12-12 · 38345/46/47 preflight

38345 checked the fit-only population, exact condition width, replay and expansion masks on both model sides. 38346 sealed plan `bef793b5e1bb52d8bc2a32499234d1dc7d4e0087fe6fe940cdcd22bac5bf1cf8` and source `391a4e801e73e27f64552f74b17c97d97956b0d21b3d9d753e423fc9eea4970e`. 38347 passed all four widths for every fit, 21.073s worker including 5.731s upload. Epoch replays .789/.844/1.134/1.055/1.565s. Memory 2.969 GiB process RSS, 2.031 GiB anonymous, 16.438 GiB device allocated and 21.859 GiB reserved. Peak projection after saving 2.534 GiB weights is ~5.1 GiB sampled anonymous, ~5.6 GiB worker RSS including file mappings. 129.29s required replay, projected 140–154s total with controller and serialization, ~.042 CPU-h. Submit 2 CPUs, 7 GiB host and 25 GiB device, 187s limit to account for I/O and observed warm variance. No truncated fits retained.

### 2026-12-12 · 38350 and 38358 before full issuance

Fit `6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9` took 140.097s including upload, 145.32 scope CPU-s, 4.226 GiB worker and 3.759 GiB controller RSS. Peak sampled anonymous 4.476 GiB, device 16.438 GiB allocated and 21.859 GiB reserved. All five fits made exactly 1,680 updates and both replay fits had exactly 24 visits for every training owner and zero visits charged to padding. Epoch totals 20.11/20.54/27.23/25.36/37.69s in registry order. Final sampled training NLL .02184/.02788/.02569/.02699/.01547. The denominator changed for replay and adaptive.

38358 exercised mixed query and candidate widths on the three 262,144-row regions in .592/.555/.518s. Full grade projection ~44s plus 7–12s authentication, publication and 1.76 GB output, about .016 CPU-h, 3.7 GiB RSS and 1.4 GiB sampled anonymous vs 3.67 / 1.23 GiB profile. Use 2 CPUs, 5 GiB host to support file writes, 13 GiB device, 73s limit. The judge reads no weights.

### 2026-12-12 · 38364 and 38377

The [paired grade](2026-12-12_discovery_adaptive-grade.md) improved with a larger learned candidate space, with little gain against the closest rivals. In the [historically selected 845](2026-12-12_discovery_challenge-live.md) Structure reached .182112 and the multi-change experiment .194283 versus .175893 for Tower. Earlier active Morgan-2 evidence scored .303626 on that test, and still won after conditioning on bit count and composition. The correct-formula ranking improvement does not establish a better complete identification system. Follow the observed failure on selected structures and the raw-scan evidence deficit separately.
