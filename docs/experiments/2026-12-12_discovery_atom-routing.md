---
date: 2026-12-12
line: discovery
arm: atom-routing
status: completed
result: "41746/61 holding channel positions fixed recovers .00378 W1 [−.00038,.00835] on 41712, still −.00182 to anchor. 41740 residual −.00101 W1, −.00066 H1, −.00199 NP500."
topics: inverse, neural-ranker, dev-panels, generation
code: scripts/discovery/atom_routing.py
scratch: data/tmp/discovery_atom_routing_20261212/
---

## 2026-12-12: atom-routing (discovery)

[41156](2026-12-12_discovery_v13-source-impact.md) preserving channel mass barely changed the Duplex loss. [41704](2026-12-12_discovery_reaction-shift.md) generated opportunities change K1 comparison and [41738](2026-12-12_discovery_atom-intervene.md) assignment improves withdrawn .526→.661 but v13 W1 loses .00561 overall. How much is origin competition? Sort at fixed origin positions and also update only generated or listed alternatives within those positions. Measure incumbent top15 donor origin, rescue/spoil and W1 weighted RR movement vs published .25 joint. Compare 41589, 41652, 41712 and 41740 after issue. Predict at least .003 W1 recovery over the mixed arm holding origin fixed, plus .004 NP500 and .004 H1. Estimate residual by origin of retained target and spoils by original winner. Holding origin positions constrains the available moves, not an additive causal decomposition. Exposed grade only.
5G host 2 CPUs 65s .007 CPU-h 2.8 GiB RSS vs ~10s 1 anon to check native axes and bootstrap; use shared solve for treatments. Fixtures single file 3G 2 CPUs 31s .003 CPU-h 1 GiB RSS vs .55 imports.

### 2026-12-12 · Issued measurements

41743 passed the interleaved tie and padding fixture. 41746 preliminary, 41761 all four. 2.33/2.94 CPU-s, 1.44/1.44 GiB RSS, .91/.93 anon. Below fixed-origin minus v13, then fixed-origin minus unrestricted with paired pointwise intervals.

- h1 triad +0.001268, -0.000392 [-0.006070,+0.005956]
- h1 weak +0.000000, -0.003218 [-0.011401,+0.002251]
- h1 intervene -0.007035, +0.012189 [+0.002126,+0.023792]
- h1 repriced -0.000655, +0.005924 [-0.000961,+0.014259]
- np500 triad +0.001027, +0.011382 [+0.005044,+0.018894]
- np500 weak +0.000964, -0.000518 [-0.001357,+0.000000]
- np500 intervene -0.006174, +0.003428 [-0.002009,+0.009417]
- np500 repriced -0.001992, +0.005059 [-0.000089,+0.011208]
- w1 triad -0.002165, +0.001223 [-0.002053,+0.005163]
- w1 weak -0.000016, -0.000391 [-0.001815,+0.001717]
- w1 intervene -0.001824, +0.003783 [-0.000378,+0.008346]
- w1 repriced -0.001013, +0.001707 [-0.001427,+0.005384]

W1 546 retained listed and 216 generated targets. Unrestricted 41712 rescues/spoils 2/10 listed and 4/6 generated. Holding fixed recovers 2/4 listed and 0/0 generated. For 41589 the generated targets contribute three rescues unrestrained but seven listed answers lose first. The small gain of the weak intervention on W1 vanishes with origin fixed. H1/NP500 mostly listed positive exposure overstates the value of maintaining existing origin positions if missing answers are more prevalent.
