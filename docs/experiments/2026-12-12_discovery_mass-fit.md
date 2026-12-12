---
date: 2026-12-12
line: discovery
arm: mass-fit
status: completed
result: "38468 TRAIN 18,038 supplied formula. Structure .576972 vs mass .568604 (−.00837 [−.01438,−.00235]), anchor .560656 and joint .558600. 38459 no established benefit on historical 845."
topics: training-recipe, inverse, architecture, dev-panels
code: scripts/discovery/mass_fit.py
scratch: data/tmp/discovery_mass_fit_20261212/
---

## 2026-12-12 · Separate observation loss from supervision at constant capacity

Search for 38428 found [the controlled perturbation](2026-12-12_discovery_challenge-live.md) after the earlier inverse advantage on selected menus persisted even at constant formula and bit count. [38364 Structure](2026-12-12_discovery_adaptive-grade.md) scores .576972 on the 18,038-owner supplied-formula panel. On 845 historical search lists it scores only .182112. No transfer guarantee. The 4.5-fold dilution of the original Morgan-2 BCE coordinate weight when expanding to four channels and the coarse m/z intervention are separable. [38420](2026-12-12_discovery_join-grade.md) saw a pair objective improve constrained assignments while reducing full-list accuracy.

Use that Structure control, architecture, in-batch groups, same 1,680 updates and rotated 32 alternatives. Each standalone model initializes anew. Mass changes only the [FIT-learned m/z assignment](2026-12-12_discovery_mass-grid.md) before token selection. Anchor changes only the training objective, adding 64 × (1 − 2048/9216) × mean BCE on the first 2,048 Morgan-2 positions per live query. This restores 64/2048 direct per-coordinate weight while holding every other target and coefficient fixed. Joint applies both changes. No increase in model size, draws, optimizer steps or test information. The odds readout remains one component of the single energy. Verify full-list RR@25 and identity vs the control, same formula exposure and widths, plus the distinct exposed 845 distribution including active coordinate calibration.

**Forecast before access.** Mass .590, anchor .573, joint .588 on all 18,038. Selected-rival 845 mixed RR .207, .191, .216 respectively. Expect a positive mass difference on unseen formulas. The frozen perturbation is out of distribution, and improving bit BCE can reduce list accuracy. Reject any transfer claim without the second comparison. No release or reserve read.

**Budget.** Source seal and synthetic checks via cpujob 2 CPUs 4 GiB 35s each, 2–12 CPU-s (.0034 CPU-h) and 1.3 GiB RSS vs 1.6s and .45 GiB for import. Profile two complete training passes per treatment with no retained weights, 2 CPUs 5 GiB host 24 GiB device 42s via mlq priority 2 and gpuscope. Expect 13–22 GPU-s, .006 CPU-h, 2.8 GiB process RSS and 2.1 GiB anonymous vs 6.3s actual replay for all three plus authenticated upload and graph capture. Full budget from 38350 measured replay minimum 76.08s, projected 91–104 GPU-s and .03 CPU-h with input and publication. Forecast 3.8 GiB worker RSS, 3.3 GiB anonymous. Update from profile.

### 2026-12-12 · 38440–44

38440 authenticated plan `258becda3c87db7ce2a62f99f0c9e0d4b98e7f69afabd5fc20742d4041f97242` and sources `8d8674ea664b330e4686eff89cdf862e7ef3138c12509d112f93e42ef0b744f3`. 38441 cross-checked all physical axes and 99,640,320 parameters per network. 38443 passed three fixtures including agreement with the control's objective and gradients, and exact per-coordinate loss weights. 38444 took 15.093s, 2.505 GiB process RSS and 1.698 GiB peak sampled anonymous. Warm passes 1.05934/1.05932/1.05933s. Reserved 20.186 GiB, allocated 14.617 GiB. Full fit forecast 76.27s replay and 88–99s overall, .028 CPU-h, 3.7 GiB controller and 2.9 GiB worker RSS, 3 GiB peak anonymous. Admit via mlq priority 2 and gpuscope, 2 CPUs 5 GiB host 23 GiB device 117s with publication variance.

### 2026-12-12 · 38446 training

The authenticated [receipt](../../data/tmp/discovery_mass_fit_20261212/fit/fit.json) is `3399248635034230cf3a4688f1b52051a8733cec0cf87874c637ecf24ad5bfaf`. Same 1,680 updates in each release. Replay 26.467/25.404/25.416s. Total 84.183s including preparation, 88.146 scope CPU-s. Worker peak RSS 2.782 GiB, controller 3.743 GiB, 2.849 GiB sampled anonymous, device allocated 14.617 GiB and reserved 20.186 GiB. Final Morgan-2 fitting BCE .02460/.01683/.00838, sampled expansion .01673/.02208/.01359. The auxiliary interventions change the fitting losses and their interpretation. Select only by the held readouts.

### 2026-12-12 · 38459 and 38468

The [held catalogue](2026-12-12_discovery_mass-grade.md) contradicted all three forecasts. Effects vs Structure were −.00837, −.01632 and −.01837 with simultaneous 95% intervals [−.01438,−.00235], [−.02118,−.01145] and [−.02468,−.01206] across the six declared effects. The grid effect was −.00041 on unseen compositions and −.01775 for widths of at least 10,000. Perfect correction of all ≥.65 rivals leaves all three deficits. The [historical 845](2026-12-12_discovery_mass-live.md) showed .182112 control and .183995/.184289/.179996. None of the differences excluded zero. The joint objective's .00838 fitting Morgan-2 BCE compared with .13768 in that historical transfer. Earlier evidence of sensitivity to mass rounding measured degradation when an existing model's input changed at test time.

Preserve Structure. Under the new grid, 96.03% of FIT power receives cells narrower than 10 mDa, but the [observation audit](2026-12-12_discovery_ion-transfer.md) measures inconsistent addresses on 9.235% vs .847% of weighted ≤5 ppm repeat pairs. [Lost occurrences](2026-12-12_discovery_mass-displacement.md) and [rare addresses](2026-12-12_discovery_mass-allocation-grade.md) are additional concrete costs. The strata alone cannot identify which cost caused the ranking loss. Retain both precision and repeatability, and bind each ion to its own context before pooling.
