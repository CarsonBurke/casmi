---
date: 2026-12-12
line: discovery
arm: atom-uniform
status: completed
result: "41290, 41293, 41295. Uniform K8 internal .61329 vs .51068 selected. Joint over global +.03132 [.01149,.05114] history, +.04675 [.03141,.06210] prospective. W1 joint .25 −.00545 [−.01266,.00175]."
topics: inverse, architecture, neural-ranker
code: scripts/discovery/atom_transfer.py
scratch: data/tmp/discovery_atom_uniform_20261212/
---

## 2026-12-12: atom-uniform (discovery)

[41275](2026-12-12_discovery_atom-ion.md) prices actual answers against three mandatory teacher leaders and four additional tilted draws. Records find sampled softmax found [39872](2026-12-12_discovery_crossfit-mass.md), where mandatory leaders cost .00735 on a different inverse learner. For an unordered sample of eight including the answer, seven uniform distinct distractors give the identical likelihood of having drawn this subset conditional on each possible correct item. No inclusion correction needed for that conditional problem. The training menus themselves can still encode selection bias.

Keep architecture, criterion, epochs, validation and [grade](2026-12-12_discovery_atom-menu.md) fixed. Redraw independent continuous prices for each slot each epoch and equalize the draw groups. Random top three followed by the same Gumbel permutation on the remaining valid slots implements simple random sampling. Predict global and joint internal .54, historical joint .21, prospective .42 and W1 joint member-only .33. Predict at .25 group-preserved joint W1 −.002 vs v13, prospective +.005 vs baseline. Require positive historical and prospective effects before promotion and improved W1. Use same split and simultaneous bands. No reserve.

41275 profiles and actual support the same 11,616-step fit at ~105 GPU-s .030 CPU-h, 2.6 GiB RSS, 1.8 GiB anon and 8.2 GiB reserved plus 36 MB of refreshed prices. Lower bound 26s dense and ~5s input. 4G host, 11 GiB device, 2 CPUs, 135s including width mix and compile variance. Issue eight views as 41283, estimated 9 GPU-s .003 CPU-h 2.5 GiB RSS vs ~4s load, 1.6 GiB anon. 4G host 5 GiB device 2 CPUs 19s. Grade cpujob 2 CPUs 4G 32s .004 CPU-h 2 GiB RSS vs ~.7 anonymous + data read.

### 2026-12-12 · 41290, 41293, 41295

Selected epoch 24. FIT internal .08979/.57226/.61329, NLL 4.50676/2.03912/1.92140, against [41275](2026-12-12_discovery_atom-ion.md) selected e20 .07708/.51312/.51068. The measurements at e12 and e16 were .48198 and .56245 joint respectively. Training 104.44s, 105.55 CPU-s, 2.53 GiB RSS, 1.77 anon, 7.92 reserved. [Release](../../data/tmp/discovery_atom_menu_20261212/uniform/receipt.json) c48f502526af131f0dabb01700f2d87588fd3fdf38b800b9eea76cd35ceeacda. [Grade](../../data/tmp/discovery_atom_menu_20261212/uniform/grade.json) 18s .93 GiB anonymous.

Joint .21261/.44566/.05287 on history/prospective/W1, .32176 on member-only W1 conditional. Log loss improves over global on prospective 2.7768→2.7216 but worsens on history 4.5684→4.7939 and W1 6.0402→6.4751. At group-preserving .25, historical +.00034 [−.01144,.01212], prospective +.00659 [−.00045,.01363], W1 −.00545 [−.01266,.00175]. Global .25 alone adds +.00762 [.00181,.01342] prospective. Intervals simultaneous within panel. Stronger reader with no promotion. Better sampling narrows the rank gap even without changing the inputs. It changes both inclusion bias and difficulty, and affects the training trajectory. Separate these next.
