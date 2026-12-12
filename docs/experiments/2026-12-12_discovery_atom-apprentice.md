---
date: 2026-12-12
line: discovery
arm: atom-apprentice
status: completed
result: "41825/50/51/53 mixed held .77755→.77504 ±.00235 SE. W1 +.00004 H1 +.00270 NP500 +.00121 and prospective +.00263 at .25."
topics: training-recipe, neural-ranker, inverse
code: scripts/discovery/atom_apprentice.py
scratch: data/tmp/discovery_atom_apprentice_20261212/
---

## 2026-12-12: atom-apprentice (discovery)

Search residual teacher returned no older direct study. [41773](2026-12-12_discovery_atom-mixedtriad.md) improved 23-way validation, lost on incumbent. [41812/13](2026-12-12_discovery_residual-teacher.md) produce predictions on each family using the opposite half of training, all physical matches on a fixed 128-position view. Re-train 41759 with the original 24 passes and validation NLL selection, changing only the external prior to that full K2 posterior. Even though teacher training families differ, exposure can propagate through upstream retrieval, prices and shared rival graphs. The apprentice observes independent peak draws during training but validation uses the teacher's same view. Expect smaller updates, strongest when the first reader cannot explain a peak with two cuts. Predict .857 intact .470 recovered and +.025 overall vs teacher, .25 deltas history +.003 prospective +.004 W1 +.001 H1 +.002 NP500 −.001. Unmeasured distribution shift from a single atom teacher to the v13 committee remains. Exposed-only grades.
Cost path 41754 exact plus 14 MB reading and validating signed teacher scores. Profile 96 updates and all widths. Host 6G device 23 GiB 2 CPUs 67s .007 CPU-h ~19 GPU-s ~3.3 GiB RSS vs 10s setup 2.2 anon 18.78 device and 1.1s training plus captures. Fit after profile.

41822 observed L24/32 10.46/12.64ms, 98 updates in 2.73s incl capture. 12.15s elapsed, 14.95 CPU-s, 2.91 GiB RSS 2.16 anon with 3.05 GiB file-backed at peak, reserved 18.78 GiB. Brief file reclaim during loading. 24 epochs estimated 352 GPU-s .099 CPU-h vs minimum ~289s training, 47s validation and 9s setup as 41759. 3.1 GiB RSS 6G host 22 GiB device 2 CPUs 475s. Held analysis 6G host 18 device 2 CPUs 70s ~16 GPU-s .005 CPU-h ~3.1 GiB RSS vs 9s setup and rerunning 4,411 at batch 32. Exposure 5G host 7 GiB device 2 CPUs 57s ~15 GPU-s .005 CPU-h 3 GiB RSS vs 41772 10.52 CPU-s 2.07 anon. Grade 5G 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41773 9.45 CPU-s 1.08 anon.

### 2026-12-12 · Issued measurements

Training joint NLL 1.161 at epoch 1→.634 epoch 14 while validation 1.118→1.294. Epoch five lowers held NLL against the teacher 1.12842→1.11639 despite weak ranking. All exposed point estimates positive at .25, full dose negative on all five, and at .25 W1 and NP500 NLL increase .01099/.01318. Only three net firsts restored across prospective, one on H1, zero W1 and NP500. No release.

Fit 346.64s epoch 5 selected NLL 1.116387. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, graph, global, joint, empty, rotated and before competition. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4411 0.77755 0.77864 0.77532 0.77504 0.77286 0.77313 0.77552 | -0.00251 ±0.00235 | 0.64747 0.05328
- intact 3537 0.81753 0.81801 0.81406 0.81561 0.81169 0.81319 0.81336 | -0.00193 ±0.00242 | 0.70766 0.03619
- retained 3531 0.81847 0.81895 0.81498 0.81659 0.81261 0.81418 0.81429 | -0.00188 ±0.00243 | 0.70886 0.03625
- recovered 456 0.43627 0.44042 0.44079 0.43107 0.43639 0.43475 0.44436 | -0.00519 ±0.00594 | 0.14035 0.19518
- control 418 0.81148 0.81444 0.81250 0.80698 0.81139 0.80321 0.81656 | -0.00449 ±0.00688 | 0.69139 0.04306
- natural 5 0.30190 0.29833 0.30190 0.27333 0.30190 0.26500 0.29556 | -0.02857 ±0.03483 | 0.00000 0.00000

Held 14.26 CPU-s 2.67 GiB RSS 1.94 anon 12.04 device reserved.


**apprentice** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.000767 [-0.002185, +0.004377] 2/1
- prospective +0.002630 [-0.000169, +0.005529] 6/9
- w1 +0.000039 [-0.002367, +0.001706] 1/1
- h1 +0.002702 [-0.002097, +0.010324] 0/1
- np500 +0.001212 [+0.000076, +0.002582] 0/0

fit 348.31 CPU-s 2.90 GiB RSS 2.12 anon 18.78 device reserved.
issue 14.89 CPU-s 2.83 GiB RSS 2.05 anon 2.25 device reserved.
grade 11.05 CPU-s 2.52 GiB RSS 0.99 anon.

