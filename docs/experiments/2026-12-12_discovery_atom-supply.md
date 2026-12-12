---
date: 2026-12-12
line: discovery
arm: atom-supply
status: completed
result: "41356/69/70 production diagnostic. Joint history .33143, prospective .57822, W1 .12253. Group-preserving .25 prospective +.01195 [.00385,.02005], W1 −.00466 [−.01172,.00240]."
topics: inverse, architecture, instrument-shift, training-recipe
code: scripts/discovery/atom_supply.py
scratch: data/tmp/discovery_atom_supply_20261212/
---

## 2026-12-12: atom-supply (discovery)

Records searches atom-deployment, nitrogen coverage and deployment menu gave [41331/35](2026-12-12_discovery_atom-deployment.md), [41322/29](2026-12-12_discovery_atom-measurement-deployment.md), [39308](2026-12-12_discovery_nitrogen-coverage.md) and [39810](2026-12-12_discovery_deployment-menu.md). FIT has 326 N-free of 70,902. Include all 3,112 permitted N-free from the separate training supplement. Of these 1,058 pruned or absent from the earlier catalogue list would otherwise lose positive supervision. Guard claims about this biased population, 78 have no scan even within .1 Da. No protected or held-training judgments.

Production-only. Train all 65,960 reached FIT and 70,662 B4 including 172 with no rival, contrast and reconstruct their measurements even in the latter case. 136,622 owners per pass, plus 82 random duplicates to fill the final batch, separate within-batch placement. Keep original FIT decoder marginal. Use corrected [41306](2026-12-12_discovery_atom-race.md) and strict [scan cropping](2026-12-12_discovery_atom-crop.md), full fixed 24 passes without validation. B4 retained uses actual retrieval rank, forced cases uniform to avoid pricing a nonexistent offer. This is not an identification of the effect of training supply alone. The intervention also exposes additional chemistry, sources and search policies and trains more updates. Predict historical .32, prospective .55, W1 .42 conditional on reached members. Predict .25 historical +.008, prospective +.011, W1 −.001. Same [menu contrasts](2026-12-12_discovery_atom-menu.md), descriptive only, no evaluation or promotion.

First profile 64 batches plus each actual high-water width, no checkpoint kept. Project 15–23s GPU .006 CPU-h, 3.6 GiB RSS and 2.4 GiB anon with reused phase allocations vs 1.8 GiB FIT, combined resident 2.1 GB graph, 1.2 GB peaks, 1.16 GB quadrature, .54 GB decoder targets plus menu, optimizer and graph workspaces. ~11s load and .5s replay floor given 41306. Request 6G host, 20 GiB device, 2 CPUs 45s. Fixtures 2G 2 CPUs 22s .002 CPU-h and .6 GiB RSS vs .45 imports.

### 2026-12-12 · 41352, 41354 full fit

Fixtures passed. Actual startup 6.99s, replay L24/32 6.96/7.93ms for 696/318 batches. 28/22/3/1 batches at 48/64/96/128. 2.92 GiB RSS, 2.08 anon, 13.01 device reserved. Estimated 24 × 8.1s replay plus startup and capture ~207 GPU-s .059 CPU-h vs ~57 dense + 7 loading. 4G host 17 GiB device 2 CPUs 268s allowing width and capture variability. Keep the final state without consulting internal answers. Same 709,093 position grade, deployment diagnostic only. Issuance 9 GPU-s .003 CPU-h at 2.5 GiB RSS and 1.6 anonymous vs 4s loading floor, host 4G device 5 GiB 22s. Grade as 41346 4G two CPUs 36s .006 CPU-h 2 GiB RSS vs .93 GiB anon.

### 2026-12-12 · 41356 production fit

[41356](../../data/tmp/discovery_atom_supply_20261212/fit.json) fixed 24 passes, 202.84s, 206.18 CPU-s, 3.01 GiB RSS 2.16 anon, 12.44 GiB reserved. [41369/70](../../data/tmp/discovery_atom_menu_20261212/supply/grade.json) history global→joint .27449→.33143, prospective .48403→.57822, W1 .09619→.12253. The three differences have simultaneous intervals [.03429,.07960], [.07631,.11206] and [.00812,.04457]. W1 conditional among 571 reached catalogue members .44406. Group-preserving .25 historical +.00216 [−.00761,.01192]. Stronger raw ordering than [41348](2026-12-12_discovery_atom-crop.md) with more chemistry and approximately twice the supervised updates. Cannot isolate training supply from menu construction and update count. No support for adding to v13.
